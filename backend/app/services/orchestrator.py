from __future__ import annotations

import asyncio
import json
import re
import secrets
import shutil
import tempfile
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Deque, Dict, Iterable, List, Optional, Set, Tuple

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ..config import get_settings
from ..db import get_session_factory
from ..models import (
    ColabAccount,
    Conversation,
    NotebookLastConfig,
    NotebookPreset,
    RuntimeInstance,
    SavedSecret,
    utcnow,
)
from ..schemas import (
    RuntimeEventItem,
    RuntimeExecResponse,
    RuntimeLaunchRequest,
    RuntimeMetricsResponse,
)
from ..security import decrypt_secret
from .cloudflare_service import cloudflare_service
from .colab_provider import get_colab_provider
from .notebook_engine import notebook_engine
from . import studio_profiles


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _slugify(value: str, max_len: int = 24) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "-", value.strip().lower()).strip("-_")
    return (cleaned or "rt")[:max_len]


GPU_VRAM_GB: Dict[str, int] = {
    "G4": 96,
    "H100": 80,
    "A100": 40,
    "L4": 24,
    "T4": 16,
    "CPU": 0,
}

GPU_DEFAULT_ORDER: List[str] = ["G4", "H100", "A100", "L4", "T4"]


def params_for_gpu(
    gpu_params: Dict[str, Dict[str, Any]],
    gpu_type: str,
    params: Dict[str, Any],
    pinned: Iterable[str] = (),
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Merge a notebook's per-GPU param values into ``params``.

    ``pinned`` names params the user set explicitly for this launch; those are kept. Returns the
    merged params and the values that were applied.
    """
    profile = gpu_params.get((gpu_type or "").strip().upper()) or {}
    keep = set(pinned)
    applied = {k: v for k, v in profile.items() if k not in keep and params.get(k) != v}
    return {**params, **applied}, applied


def resolve_gpu_candidates(
    primary_gpu: str,
    strategy: str = "strict",
    candidates: Optional[List[str]] = None,
    min_vram_gb: int = 0,
) -> List[str]:
    """Compute ordered GPU candidates respecting strict anti-downgrade or min_vram_gb floor."""
    primary = (primary_gpu or "H100").strip().upper()
    if strategy != "fallback":
        return [primary]

    pool: List[str] = []
    for item in [primary] + list(candidates or GPU_DEFAULT_ORDER):
        norm = str(item).strip().upper()
        if norm and norm not in pool:
            pool.append(norm)

    if min_vram_gb > 0:
        filtered = [g for g in pool if GPU_VRAM_GB.get(g, 0) >= min_vram_gb]
        if filtered:
            return filtered
    return pool


class RuntimeOrchestrator:
    """Manages Colab runtime lifecycles, live log streaming, interactive Drive mount, GPU queue, and idle shutdown."""

    def __init__(self) -> None:
        self._tasks: Dict[str, asyncio.Task[Any]] = {}
        self._logs: Dict[str, Deque[str]] = {}
        self._events: Dict[str, Deque[RuntimeEventItem]] = {}
        self._subscribers: Dict[str, Set[asyncio.Queue[Dict[str, Any]]]] = {}
        self._drive_futures: Dict[str, asyncio.Future[str]] = {}
        self._queue_cancel_events: Dict[str, asyncio.Event] = {}
        self._account_launch_locks: Dict[str, asyncio.Lock] = {}
        self._port_forward_procs: Dict[str, asyncio.subprocess.Process] = {}
        # Named-tunnel tokens are kept in memory only (never persisted) so actions can restart the tunnel.
        self._cf_tunnel_tokens: Dict[str, str] = {}
        self._status_events: Dict[str, asyncio.Event] = {}
        self._watchdog_task: Optional[asyncio.Task[Any]] = None

    # ---------- Log & Pub/Sub ----------

    def append_log(self, runtime_id: str, line: str) -> None:
        now = datetime.now(timezone.utc)
        ts = now.strftime("%H:%M:%S")
        formatted = f"[{ts}] {line}"
        buf = self._logs.setdefault(runtime_id, deque(maxlen=500))
        buf.append(formatted)
        self._publish(runtime_id, {"type": "log", "line": formatted})

        marker = "@@COLAB_WEB_EVENT:"
        if marker in line:
            raw_json = line.split(marker, 1)[1].strip()
            try:
                parsed = json.loads(raw_json)
                if isinstance(parsed, dict) and parsed.get("event"):
                    item = RuntimeEventItem(
                        timestamp=now.isoformat(),
                        event=str(parsed["event"]),
                        data=parsed.get("data") if isinstance(parsed.get("data"), dict) else {},
                    )
                    ev_buf = self._events.setdefault(runtime_id, deque(maxlen=100))
                    ev_buf.append(item)
                    self._publish(
                        runtime_id,
                        {"type": "event", "event": item.model_dump()},
                    )
            except Exception:
                pass

    def get_events(self, runtime_id: str) -> List[RuntimeEventItem]:
        return list(self._events.get(runtime_id, ()))

    def broadcast_status(
        self,
        runtime_id: str,
        status: str,
        drive_auth_url: str = "",
        error_message: str = "",
    ) -> None:
        self._publish(
            runtime_id,
            {
                "type": "status",
                "status": status,
                "drive_auth_url": drive_auth_url,
                "error_message": error_message,
            },
        )
        ev = self._status_events.get(runtime_id)
        if ev is not None:
            ev.set()
            self._status_events[runtime_id] = asyncio.Event()

    def _publish(self, runtime_id: str, event: Dict[str, Any]) -> None:
        queues = self._subscribers.get(runtime_id)
        if not queues:
            return
        for q in list(queues):
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                try:
                    q.get_nowait()
                    q.put_nowait(event)
                except Exception:
                    pass

    def get_logs(self, runtime_id: str) -> List[str]:
        return list(self._logs.get(runtime_id, ()))

    def subscribe(self, runtime_id: str) -> asyncio.Queue[Dict[str, Any]]:
        q: asyncio.Queue[Dict[str, Any]] = asyncio.Queue(maxsize=256)
        self._subscribers.setdefault(runtime_id, set()).add(q)
        return q

    def unsubscribe(self, runtime_id: str, q: asyncio.Queue[Dict[str, Any]]) -> None:
        queues = self._subscribers.get(runtime_id)
        if queues:
            queues.discard(q)
            if not queues:
                self._subscribers.pop(runtime_id, None)

    def _get_status_event(self, runtime_id: str) -> asyncio.Event:
        ev = self._status_events.get(runtime_id)
        if ev is None:
            ev = asyncio.Event()
            self._status_events[runtime_id] = ev
        return ev

    # ---------- Launch & Lifecycle ----------

    async def launch_runtime(
        self,
        db: AsyncSession,
        req: RuntimeLaunchRequest,
    ) -> RuntimeInstance:
        account = await db.get(ColabAccount, req.account_id)
        if account is None:
            raise ValueError(f"Colab account not found: {req.account_id}")

        nb_info = notebook_engine.get_notebook(req.notebook_id)

        preset: Optional[NotebookPreset] = None
        if req.preset_id:
            preset = await db.get(NotebookPreset, req.preset_id)
            if preset is None:
                raise ValueError(f"Notebook preset not found: {req.preset_id}")

        fields_set = getattr(req, "model_fields_set", set())

        gpu_type = (
            req.gpu_type
            or (preset.gpu_type if preset else None)
            or nb_info.default_gpu
            or "H100"
        )
        high_mem = (
            req.high_mem
            if "high_mem" in fields_set
            else (preset.high_mem if preset else req.high_mem)
        )
        mount_drive = (
            req.mount_drive
            if req.mount_drive is not None
            else (preset.mount_drive if preset else nb_info.requires_drive)
        )
        subdomain = (req.subdomain or (preset.subdomain if preset else "")).strip()
        idle_timeout_minutes = (
            req.idle_timeout_minutes
            if "idle_timeout_minutes" in fields_set
            else (
                preset.idle_timeout_minutes
                if preset
                else get_settings().default_idle_timeout_minutes
            )
        )

        merged_params: Dict[str, Any] = {}
        if preset and preset.params_json:
            try:
                parsed = json.loads(preset.params_json)
                if isinstance(parsed, dict):
                    merged_params.update(parsed)
            except json.JSONDecodeError:
                pass
        if req.params:
            merged_params.update(req.params)
        # Reserved for the effective plan written by the scheduler after assignment.
        merged_params.pop('_studio_workflows', None)
        merged_params.pop('_studio_vram_mb', None)
        merged_params.pop('_studio_model_bytes', None)

        merged_env_secrets: Dict[str, str] = {}
        # 1. Global auto-inject secrets from Vault (lowest precedence)
        auto_secrets_res = await db.execute(
            select(SavedSecret)
            .where(SavedSecret.auto_inject.is_(True))
            .order_by(SavedSecret.updated_at.asc())
        )
        for sec in auto_secrets_res.scalars().all():
            try:
                val = decrypt_secret(sec.encrypted_value)
                if val:
                    merged_env_secrets[sec.env_key] = val
            except Exception:
                pass

        # 2. Explicitly selected Vault secrets for this launch
        if req.secret_ids:
            selected_res = await db.execute(
                select(SavedSecret).where(SavedSecret.id.in_(req.secret_ids))
            )
            for sec in selected_res.scalars().all():
                try:
                    val = decrypt_secret(sec.encrypted_value)
                    if val:
                        merged_env_secrets[sec.env_key] = val
                except Exception:
                    pass

        # 3. Preset-scoped encrypted secrets
        if preset and preset.env_secrets_encrypted:
            try:
                decrypted = decrypt_secret(preset.env_secrets_encrypted)
                parsed_env = json.loads(decrypted)
                if isinstance(parsed_env, dict):
                    merged_env_secrets.update(
                        {str(k): str(v) for k, v in parsed_env.items()}
                    )
            except Exception:
                pass

        # 4. Per-launch explicit overrides (highest precedence)
        if req.env_secrets:
            merged_env_secrets.update(
                {str(k): str(v) for k, v in req.env_secrets.items()}
            )

        # Resolve unique session name
        if req.session_name and req.session_name.strip():
            candidate = _slugify(req.session_name, max_len=80)
        else:
            candidate = (
                f"cw-{_slugify(account.name, 16)}-"
                f"{_slugify(nb_info.service_type, 12)}-{secrets.token_hex(3)}"
            )
        existing = await db.execute(
            select(RuntimeInstance.id).where(RuntimeInstance.session_name == candidate)
        )
        if existing.scalar_one_or_none() is not None:
            candidate = f"{candidate[:64]}-{secrets.token_hex(3)}"

        service_api_key = f"sk-cw-{secrets.token_urlsafe(24)}"
        # Managed-parameter convention: a notebook exposing `API_KEY` / `PORT` #@param fields is the
        # source of truth for the upstream credentials & port, so the gateway must follow explicit overrides.
        nb_param_names = {p.name for p in nb_info.params}
        if "API_KEY" in nb_param_names:
            user_api_key = str(merged_params.get("API_KEY") or "").strip()
            if user_api_key:
                service_api_key = user_api_key
        remote_port = nb_info.default_port
        if "PORT" in nb_param_names and merged_params.get("PORT") not in (None, ""):
            try:
                port_override = int(merged_params["PORT"])
                if 1 <= port_override <= 65535:
                    remote_port = port_override
            except (TypeError, ValueError):
                pass
        cu_rate = notebook_engine.estimate_cu_rate(gpu_type)
        initial_cf_mode = req.cf_mode if req.cf_mode else "none"
        gpu_strategy = "fallback" if req.gpu_strategy == "fallback" else "strict"
        drive_account_id = (req.drive_account_id or "").strip()
        if drive_account_id:
            drive_acc = await db.get(ColabAccount, drive_account_id)
            if drive_acc is None:
                raise ValueError(f"Drive account not found: {drive_account_id}")

        nb_defaults = {pf.name: pf.default for pf in nb_info.params}
        gpu_candidates = resolve_gpu_candidates(
            primary_gpu=gpu_type,
            strategy=gpu_strategy,
            candidates=req.gpu_candidates,
            min_vram_gb=req.min_vram_gb,
        )

        if req.studio_workflows:
            # A Studio launch is disposable by default. It must not silently touch Drive,
            # remember station switches, or persist credentials in plain-text #@param values.
            if req.mount_drive is None and not preset:
                mount_drive = False
            if any(merged_params.get(k) for k in ('HF_TOKEN', 'NGROK_AUTHTOKEN')):
                raise ValueError('请通过密钥库或 env_secrets 注入令牌，不能作为普通工作流参数保存')
            valid_t4 = all(map(studio_profiles.t4_candidate, req.studio_workflows))
            gpu_candidates = [
                gpu for gpu in gpu_candidates
                if gpu in GPU_DEFAULT_ORDER and GPU_VRAM_GB[gpu] >= req.min_vram_gb and (gpu != 'T4' or valid_t4)
            ]
            if not gpu_candidates:
                raise ValueError('所选工作流无符合显存要求的候选 GPU；CPU 不支持，T4 仅适用于轻量工作流')
            has_ltx = any(w.startswith('ltx25-') for w in req.studio_workflows)
            if has_ltx and merged_params.get('LTX25_VARIANT'):
                if not str(merged_params['LTX25_VARIANT']).startswith(('distilled-int8', 'distilled-bf16')):
                    raise ValueError('所选 LTX 工作流要求 Distilled 权重，请取消 Dev 选项')
            # Keep the original configuration for explicit remember_config requests only.
            launch_params = studio_profiles.station_params(nb_info, req.studio_workflows, merged_params, mount_drive)
            if (not req.studio_install_plugins and not launch_params.get('ENABLE_ENV_SNAPSHOT', True)
                    and studio_profiles.extra_plugins(req.studio_workflows)):
                raise ValueError('新工作站缺少本工作流的第三方插件；请允许安装，或使用已预装插件的 Drive 快照')
            notebook_engine.validate_studio_station(nb_info, req.studio_workflows, mount_drive, req.studio_install_plugins)
        else:
            launch_params = merged_params

        # Atomic per-account lock prevents rapid double-click spawning duplicate provisioning VMs
        acc_lock = self._account_launch_locks.setdefault(account.id, asyncio.Lock())
        async with acc_lock:
            if req.studio_workflows:
                active = await db.scalar(select(RuntimeInstance.id).where(
                    RuntimeInstance.account_id == account.id,
                    RuntimeInstance.service_type == 'comfyui',
                    RuntimeInstance.status.not_in(('error', 'stopped')),
                ).limit(1))
                if active:
                    raise ValueError(f'已有 ComfyUI 实例 {active} 或正在排队，请在创作台选择它，不重复分配 GPU。')
            runtime = RuntimeInstance(
                session_name=candidate,
                account_id=account.id,
                notebook_id=nb_info.id,
                preset_id=preset.id if preset else None,
                conversation_id=req.conversation_id,
                gpu_type=gpu_type,
                high_mem=high_mem,
                mount_drive=mount_drive,
                drive_account_id=drive_account_id,
                gpu_strategy=gpu_strategy,
                min_vram_gb=req.min_vram_gb,
                status="queuing_gpu" if req.auto_retry_on_busy else "provisioning",
                service_type=nb_info.service_type,
                remote_port=remote_port,
                cf_mode=initial_cf_mode,
                service_api_key=service_api_key,
                params_json=json.dumps(launch_params, ensure_ascii=False),
                idle_timeout_minutes=idle_timeout_minutes,
                cu_rate_per_hour=cu_rate,
                last_activity_at=utcnow(),
            )
            db.add(runtime)
            await db.flush()

            if req.conversation_id:
                conv = await db.get(Conversation, req.conversation_id)
                if conv is not None:
                    conv.active_runtime_id = runtime.id
                    conv.updated_at = utcnow()

            if req.remember_config and (not req.studio_workflows or 'remember_config' in fields_set):
                last_cfg = await db.get(NotebookLastConfig, nb_info.id)
                remembered_cf_mode = req.cf_mode if req.cf_mode else "direct_tunnel"
                if last_cfg is None:
                    last_cfg = NotebookLastConfig(
                        notebook_id=nb_info.id,
                        account_id=account.id,
                        gpu_type=gpu_type,
                        high_mem=high_mem,
                        mount_drive=mount_drive,
                        subdomain=subdomain,
                        cf_mode=remembered_cf_mode,
                        idle_timeout_minutes=idle_timeout_minutes,
                        params_json=json.dumps(merged_params, ensure_ascii=False),
                        secret_ids_json=json.dumps(list(req.secret_ids or []), ensure_ascii=False),
                        updated_at=utcnow(),
                    )
                    db.add(last_cfg)
                else:
                    last_cfg.account_id = account.id
                    last_cfg.gpu_type = gpu_type
                    last_cfg.high_mem = high_mem
                    last_cfg.mount_drive = mount_drive
                    last_cfg.subdomain = subdomain
                    last_cfg.cf_mode = remembered_cf_mode
                    last_cfg.idle_timeout_minutes = idle_timeout_minutes
                    last_cfg.params_json = json.dumps(merged_params, ensure_ascii=False)
                    last_cfg.secret_ids_json = json.dumps(
                        list(req.secret_ids or []), ensure_ascii=False
                    )
                    last_cfg.updated_at = utcnow()

            await db.commit()
            await db.refresh(runtime)

        self._logs[runtime.id] = deque(maxlen=500)
        self._queue_cancel_events[runtime.id] = asyncio.Event()
        self.append_log(
            runtime.id,
            f"Queued runtime '{runtime.session_name}' on account '{account.name}' "
            f"(notebook={nb_info.id}, candidates={gpu_candidates}, strategy={gpu_strategy}, "
            f"min_vram={req.min_vram_gb}GB, mount_drive={mount_drive})",
        )
        self.broadcast_status(runtime.id, runtime.status)

        task = asyncio.create_task(
            self._run_lifecycle(
                runtime_id=runtime.id,
                subdomain=subdomain,
                requested_cf_mode=req.cf_mode,
                merged_params=launch_params,
                env_secrets=merged_env_secrets,
                # The WebUI submits every form field: only values changed from the notebook's
                # defaults count as the user's choice over a per-GPU profile.
                pinned_params=[
                    name
                    for name, value in merged_params.items()
                    if name not in nb_defaults or nb_defaults[name] != value
                ],
                gpu_candidates=gpu_candidates,
                studio_workflows=req.studio_workflows,
                studio_auto_precision=req.studio_auto_precision,
                studio_install_plugins=req.studio_install_plugins,
                auto_retry_on_busy=req.auto_retry_on_busy,
                retry_interval_seconds=req.retry_interval_seconds,
                max_queue_minutes=req.max_queue_minutes,
            ),
            name=f"colab-runtime-{runtime.id}",
        )
        self._tasks[runtime.id] = task
        return runtime

    async def cancel_gpu_queue(self, db: AsyncSession, runtime_id: str) -> RuntimeInstance:
        runtime = await db.get(RuntimeInstance, runtime_id, populate_existing=True)
        if runtime is None:
            raise KeyError(f"Runtime not found: {runtime_id}")
        cancel_ev = self._queue_cancel_events.get(runtime_id)
        if cancel_ev is not None:
            cancel_ev.set()
        if runtime.status in ("queuing_gpu", "provisioning"):
            if runtime.allocated_at:
                # Provisioning includes post-allocation setup/VRAM probing. Cancelling
                # the worker alone at that point would leave a billed VM behind.
                return await self.stop_runtime(db, runtime_id, reason='用户已取消 GPU 排队抢卡')
            task = self._tasks.pop(runtime_id, None)
            if task is not None and not task.done():
                task.cancel()
            runtime.status = "stopped"
            runtime.stopped_at = utcnow()
            runtime.error_message = "用户已取消 GPU 排队抢卡"
            await db.commit()
            await db.refresh(runtime)
            self.append_log(runtime_id, "[gpu-queue] Canceled by user.")
            self.broadcast_status(runtime_id, "stopped")
        return runtime

    async def _run_lifecycle(
        self,
        runtime_id: str,
        subdomain: str,
        requested_cf_mode: Optional[str],
        merged_params: Dict[str, Any],
        env_secrets: Dict[str, str],
        gpu_candidates: Optional[List[str]] = None,
        pinned_params: Optional[List[str]] = None,
        studio_workflows: Optional[List[str]] = None,
        studio_auto_precision: bool = True,
        studio_install_plugins: bool = False,
        auto_retry_on_busy: bool = False,
        retry_interval_seconds: int = 15,
        max_queue_minutes: int = 30,
    ) -> None:
        session_factory = get_session_factory()

        async def on_log(line: str) -> None:
            self.append_log(runtime_id, line)

        provisioned = False
        try:
            async with session_factory() as db:
                runtime = await db.get(RuntimeInstance, runtime_id)
                if runtime is None:
                    return
                account = await db.get(ColabAccount, runtime.account_id)
                if account is None:
                    raise RuntimeError("Bound Colab account no longer exists")
                session_name = runtime.session_name
                gpu_type = runtime.gpu_type
                high_mem = runtime.high_mem
                mount_drive = runtime.mount_drive
                notebook_id = runtime.notebook_id
                remote_port = runtime.remote_port
                service_api_key = runtime.service_api_key

            provider = get_colab_provider()
            candidates = gpu_candidates or [gpu_type]
            cancel_ev = self._queue_cancel_events.setdefault(runtime_id, asyncio.Event())

            # 1. Create Colab session (with anti-downgrade / fallback candidates & optional busy queue)
            assigned_gpu = gpu_type
            deadline = asyncio.get_running_loop().time() + max(1, max_queue_minutes) * 60
            attempt = 0
            while True:
                if cancel_ev.is_set():
                    return
                attempt += 1
                provisioned = False
                last_exc: Optional[Exception] = None
                for cand in candidates:
                    if cancel_ev.is_set():
                        return
                    try:
                        await on_log(
                            f"[gpu-scheduler] Attempt #{attempt}: requesting GPU {cand} "
                            f"(min_vram={GPU_VRAM_GB.get(cand, 0)}GB)..."
                        )
                        await provider.create_session(
                            account=account,
                            session_name=session_name,
                            gpu_type=cand,
                            high_mem=high_mem,
                            on_log=on_log,
                            # Colab has no waiting list to join: "queuing" is this loop asking again.
                            # Ask each candidate once per round so the rounds stay short.
                            fail_fast=auto_retry_on_busy,
                        )
                        assigned_gpu = cand
                        provisioned = True
                        break
                    except Exception as exc:
                        last_exc = exc
                        err_low = str(exc).lower()
                        # Immediately abort on fatal auth / quota errors — never burn retries
                        if any(
                            fatal in err_low
                            for fatal in (
                                "unauthorized",
                                "invalid_grant",
                                "quota",
                                "compute unit",
                                "forbidden",
                                "401",
                                "403",
                            )
                        ):
                            raise
                        await on_log(f"[gpu-scheduler] GPU {cand} unavailable: {exc}")

                if provisioned:
                    break

                if not auto_retry_on_busy or asyncio.get_running_loop().time() >= deadline:
                    raise last_exc or RuntimeError("No GPU candidate available")

                async with session_factory() as db:
                    rt = await db.get(RuntimeInstance, runtime_id)
                    if rt is None or rt.status in ("stopping", "stopped"):
                        return
                    rt.status = "queuing_gpu"
                    await db.commit()
                self.broadcast_status(runtime_id, "queuing_gpu")
                await on_log(
                    f"[gpu-scheduler] All candidates busy; retrying in {retry_interval_seconds}s..."
                )
                try:
                    await asyncio.wait_for(cancel_ev.wait(), timeout=float(retry_interval_seconds))
                    return
                except asyncio.TimeoutError:
                    pass

            # Only create_session success means a machine exists. Persist the milestone for
            # late/reconnecting watchers, even when the primary GPU won (no fallback).
            fallback = assigned_gpu != gpu_type
            gpu_type = assigned_gpu
            async with session_factory() as db:
                rt = await db.get(RuntimeInstance, runtime_id)
                if rt is None or rt.status in ("stopping", "stopped"):
                    return
                rt.gpu_type = assigned_gpu
                rt.cu_rate_per_hour = notebook_engine.estimate_cu_rate(assigned_gpu)
                rt.allocated_at = utcnow()
                rt.status = "provisioning"
                await db.commit()
            self.broadcast_status(runtime_id, "provisioning")
            if fallback:
                await on_log(
                    f"[gpu-scheduler] Assigned fallback GPU '{assigned_gpu}' (rate={notebook_engine.estimate_cu_rate(assigned_gpu)} CU/h)."
                )
            try:
                gpu_profile = notebook_engine.get_notebook(notebook_id).gpu_params
            except KeyError:
                gpu_profile = {}
            pinned = set(pinned_params or [])
            merged_params, applied = params_for_gpu(gpu_profile, assigned_gpu, merged_params, pinned)
            if studio_workflows:
                vram_mb = None
                variant = merged_params.get('LTX25_VARIANT', '') if 'LTX25_VARIANT' in pinned else ''
                if (assigned_gpu == 'A100' and studio_auto_precision and not variant
                        and any(slug.startswith('ltx25-') for slug in studio_workflows)):
                    try:
                        metrics = await asyncio.wait_for(provider.probe_gpu_metrics(
                            account=account, session_name=session_name, runtime_id=runtime_id, gpu_type=assigned_gpu,
                        ), 30)
                        vram_mb = metrics.vram_total_mb
                    except Exception:
                        await on_log('[gpu-scheduler] No VRAM reading; using conservative A100 defaults.')
                if studio_auto_precision:
                    studio_workflows = list(dict.fromkeys(
                        studio_profiles.precision_slug(w, assigned_gpu, vram_mb, variant) for w in studio_workflows
                    ))
                if assigned_gpu == 'T4' and 'VRAM_MODE' not in pinned:
                    merged_params['VRAM_MODE'] = applied['VRAM_MODE'] = '--lowvram (低显存兼容模式)'
                for slug in studio_workflows:
                    if slug.startswith('ltx25-'):
                        profile = gpu_profile.get('G4' if slug.endswith('-bf16') else 'L4', {})
                        if 'LTX25_VARIANT' in profile:
                            merged_params['LTX25_VARIANT'] = applied['LTX25_VARIANT'] = profile['LTX25_VARIANT']
                        break
                merged_params['_studio_workflows'] = studio_workflows
                if vram_mb:
                    merged_params['_studio_vram_mb'] = vram_mb
                await on_log('[studio] Model plan: ' + ', '.join(studio_workflows))
            if applied:
                await on_log(
                    f"[gpu-scheduler] Using the {assigned_gpu} profile: "
                    + ", ".join(f"{k}={v}" for k, v in applied.items())
                )

            # 2. Optional interactive Google Drive mount (supports separate drive_account_id!)
            if mount_drive:
                drive_account = account
                async with session_factory() as db:
                    rt_ref = await db.get(RuntimeInstance, runtime_id)
                    if rt_ref and rt_ref.drive_account_id:
                        alt = await db.get(ColabAccount, rt_ref.drive_account_id)
                        if alt is not None:
                            drive_account = alt
                            await on_log(
                                f"[drive] Using dedicated Google Drive storage account '{drive_account.name}' "
                                f"(decoupled from compute account '{account.name}')."
                            )
                loop = asyncio.get_running_loop()
                drive_future: asyncio.Future[str] = loop.create_future()
                self._drive_futures[runtime_id] = drive_future

                async def on_auth_url(url: str) -> None:
                    async with session_factory() as db:
                        rt = await db.get(RuntimeInstance, runtime_id)
                        if rt is not None and rt.status not in ("stopping", "stopped"):
                            rt.status = "waiting_drive_auth"
                            rt.drive_auth_url = url
                            rt.last_activity_at = utcnow()
                            await db.commit()
                    self.broadcast_status(
                        runtime_id, "waiting_drive_auth", drive_auth_url=url
                    )

                async def wait_for_code() -> str:
                    timeout = max(60, get_settings().runtime_boot_timeout_seconds)
                    return await asyncio.wait_for(drive_future, timeout=timeout)

                try:
                    await provider.mount_drive(
                        account=drive_account,
                        session_name=session_name,
                        on_log=on_log,
                        on_auth_url=on_auth_url,
                        wait_for_code=wait_for_code,
                    )
                finally:
                    self._drive_futures.pop(runtime_id, None)

            # 3. Transition to launching_notebook
            async with session_factory() as db:
                rt = await db.get(RuntimeInstance, runtime_id)
                if rt is None or rt.status in ("stopping", "stopped"):
                    return
                rt.status = "launching_notebook"
                # Later actions (e.g. restart_comfyui) must reuse the assigned card's profile.
                rt.params_json = json.dumps(merged_params, ensure_ascii=False)
                rt.drive_auth_url = ""
                rt.last_activity_at = utcnow()
                await db.commit()
            self.broadcast_status(runtime_id, "launching_notebook")

            # 4. Optional Cloudflare Tunnel ingress provisioning
            cf_tunnel_token = ""
            cf_mode = "none"
            public_url = ""
            cf_hostname = ""
            cf_tunnel_id = ""
            cf_dns_record_id = ""

            if subdomain and requested_cf_mode != "none":
                async with session_factory() as db:
                    try:
                        effective_mode = requested_cf_mode or ""
                        if not effective_mode:
                            cf_cfg = await cloudflare_service.get_or_init_config(db)
                            effective_mode = cf_cfg.default_mode or "direct_tunnel"
                        service_url = f"http://127.0.0.1:{remote_port}"
                        cf_res = await cloudflare_service.provision_runtime_ingress(
                            db=db,
                            runtime_id=runtime_id,
                            subdomain=subdomain,
                            service_url=service_url,
                            mode=effective_mode,
                        )
                        if cf_res:
                            cf_hostname = cf_res.get("hostname", "")
                            public_url = cf_res.get("public_url", "")
                            cf_tunnel_id = cf_res.get("tunnel_id", "")
                            cf_dns_record_id = cf_res.get("dns_record_id", "")
                            cf_mode = cf_res.get("mode", effective_mode)
                            cf_tunnel_token = cf_res.get("tunnel_token", "")
                            self.append_log(
                                runtime_id,
                                f"Provisioned Cloudflare ingress: {public_url} (mode={cf_mode})",
                            )
                    except Exception as cf_exc:
                        self.append_log(
                            runtime_id,
                            f"[WARN] Cloudflare ingress provisioning skipped/failed: {cf_exc}",
                        )

            # 5. Build patched notebook copy (never modifies original .ipynb)
            env_inject: Dict[str, str] = dict(env_secrets)
            env_inject["API_KEY"] = service_api_key
            env_inject["COLAB_WEB_MANAGED"] = "1"
            env_inject["COLAB_WEB_SESSION"] = session_name
            env_inject["COLAB_WEB_PORT"] = str(remote_port)
            if cf_tunnel_token:
                self._cf_tunnel_tokens[runtime_id] = cf_tunnel_token
                env_inject["CLOUDFLARED_TUNNEL_TOKEN"] = cf_tunnel_token
                # Alias read by notebooks that start their own named tunnel (e.g. vLLM station). The
                # provisioned tunnel wins over a vault secret of the same name: hostname and token
                # must belong to the same tunnel.
                env_inject["CF_TUNNEL_TOKEN"] = cf_tunnel_token
            if cf_hostname:
                env_inject["COLAB_WEB_PUBLIC_HOSTNAME"] = cf_hostname

            effective_params = self._apply_managed_params(
                notebook_id=notebook_id,
                params=merged_params,
                service_api_key=service_api_key,
                cf_hostname=cf_hostname if cf_tunnel_token else "",
                has_own_tunnel_token=bool(str(env_inject.get("CF_TUNNEL_TOKEN") or "").strip()),
            )

            tmp_dir = get_settings().data_dir / "tmp"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            # The CLI writes an _output.ipynb alongside its input, including the injected secrets.
            # Isolate both copies and remove them together, even if execution fails or is cancelled.
            with tempfile.TemporaryDirectory(dir=tmp_dir, prefix="launch-") as workdir:
                patched_path = Path(workdir) / f"patched_{runtime_id}.ipynb"
                notebook_engine.build_patched_notebook(
                    notebook_id=notebook_id,
                    params=effective_params,
                    env_inject=env_inject,
                    output_path=patched_path,
                    selected_cells=None,
                    skip_drive_mount=True,
                    studio_workflows=studio_workflows,
                    studio_install_plugins=studio_install_plugins,
                    studio_mount_drive=mount_drive,
                )

                # 6. Execute patched notebook
                await provider.exec_notebook(
                    account=account,
                    session_name=session_name,
                    notebook_path=patched_path,
                    on_log=on_log,
                    cf_tunnel_token=cf_tunnel_token,
                    cf_mode=cf_mode,
                )

            # 7. Open local port-forward tunnel
            local_port: Optional[int] = None
            local_upstream_url = ""
            try:
                local_port, pf_proc = await provider.start_port_forward(
                    account=account,
                    session_name=session_name,
                    remote_port=remote_port,
                    on_log=on_log,
                )
                if pf_proc is not None:
                    self._port_forward_procs[runtime_id] = pf_proc
                if local_port:
                    local_upstream_url = f"http://127.0.0.1:{local_port}"
            except Exception as pf_exc:
                if public_url:
                    self.append_log(
                        runtime_id,
                        f"[WARN] Local SSH port forward unavailable ({pf_exc}); using public tunnel URL.",
                    )
                else:
                    raise

            # 8. Mark runtime running
            now = utcnow()
            async with session_factory() as db:
                rt = await db.get(RuntimeInstance, runtime_id)
                if rt is None or rt.status in ("stopping", "stopped"):
                    return
                rt.status = "running"
                if studio_workflows:
                    for event in reversed(self._events.get(runtime_id, ())):
                        if event.event == 'studio_models_ready':
                            size = event.data.get('model_bytes')
                            if type(size) is int and 0 < size < 2**50:
                                merged_params['_studio_model_bytes'] = size
                                rt.params_json = json.dumps(merged_params, ensure_ascii=False)
                            break
                rt.local_proxy_port = local_port
                rt.local_upstream_url = local_upstream_url
                if public_url:
                    rt.public_url = public_url
                if cf_hostname:
                    rt.cf_hostname = cf_hostname
                if cf_tunnel_id:
                    rt.cf_tunnel_id = cf_tunnel_id
                if cf_dns_record_id:
                    rt.cf_dns_record_id = cf_dns_record_id
                rt.cf_mode = cf_mode
                rt.drive_auth_url = ""
                rt.error_message = ""
                rt.started_at = now
                rt.last_activity_at = now
                await db.commit()

            self.append_log(
                runtime_id,
                f"Runtime '{session_name}' is RUNNING (upstream={local_upstream_url or public_url or 'mock'}).",
            )
            self.broadcast_status(runtime_id, "running")

        except asyncio.CancelledError:
            self.append_log(runtime_id, "Runtime lifecycle task cancelled.")
            raise
        except Exception as exc:
            err_text = str(exc)
            self.append_log(runtime_id, f"[ERROR] {err_text}")
            if studio_workflows and provisioned:
                # A failed gated download or a plugin installation failure occurs
                # after allocation, before the running-only idle watchdog can help.
                proc = self._port_forward_procs.pop(runtime_id, None)
                if proc is not None:
                    await self._terminate_process(proc)
                self._cf_tunnel_tokens.pop(runtime_id, None)
                try:
                    await provider.stop_session(account, session_name, on_log)
                except Exception as stop_error:
                    err_text += '；自动释放 GPU 失败，请在 Colab 检查会话'
                    await on_log(f'[WARN] Studio startup cleanup failed: {stop_error}')
            try:
                async with session_factory() as db:
                    rt = await db.get(RuntimeInstance, runtime_id)
                    if rt is not None and rt.status not in ("stopping", "stopped"):
                        rt.status = "error"
                        rt.error_message = err_text
                        rt.drive_auth_url = ""
                        await db.commit()
            except Exception:
                pass
            self.broadcast_status(runtime_id, "error", error_message=err_text)
        finally:
            current = asyncio.current_task()
            if self._tasks.get(runtime_id) is current:
                self._tasks.pop(runtime_id, None)
            self._drive_futures.pop(runtime_id, None)

    @staticmethod
    def _apply_managed_params(
        notebook_id: str,
        params: Dict[str, Any],
        service_api_key: str,
        cf_hostname: str = "",
        has_own_tunnel_token: bool = False,
    ) -> Dict[str, Any]:
        """Fill well-known #@param fields the control plane owns, without touching stored user params.

        The WebUI submits every form field (defaults included), so "the user set it" cannot be told
        apart from "the notebook's default" by presence alone; these fields are decided here.

        - ``API_KEY``: unless the user pinned a non-empty one, the notebook must protect its service
          with the same key the gateway forwards (otherwise every proxied request gets a 401 upstream).
        - ``CLOUDFLARE_HOSTNAME``: notebooks that start their own named tunnel ask for the tunnel token
          via ``getpass`` when a hostname is set. It follows the ingress provisioned for this runtime;
          without one it is blanked unless a ``CF_TUNNEL_TOKEN`` secret is available to answer for it,
          so an unattended launch never stalls on a prompt.
        """
        effective = dict(params or {})
        try:
            nb_info = notebook_engine.get_notebook(notebook_id)
        except KeyError:
            return effective
        names = {p.name for p in nb_info.params}
        if "API_KEY" in names and not str(effective.get("API_KEY") or "").strip():
            effective["API_KEY"] = service_api_key
        if "CLOUDFLARE_HOSTNAME" in names:
            if cf_hostname:
                effective["CLOUDFLARE_HOSTNAME"] = cf_hostname
            elif not has_own_tunnel_token:
                effective["CLOUDFLARE_HOSTNAME"] = ""
        return effective

    # ---------- Interactive Drive Auth ----------

    async def submit_drive_code(
        self,
        db: AsyncSession,
        runtime_id: str,
        code: str,
    ) -> RuntimeInstance:
        runtime = await db.get(RuntimeInstance, runtime_id)
        if runtime is None:
            raise KeyError(f"Runtime not found: {runtime_id}")

        fut = self._drive_futures.get(runtime_id)
        if fut is None or fut.done():
            raise ValueError(
                f"Runtime '{runtime_id}' is not currently waiting for a Google Drive code (status={runtime.status})"
            )

        fut.set_result(code.strip())
        runtime.drive_auth_url = ""
        runtime.status = "launching_notebook"
        runtime.last_activity_at = utcnow()
        await db.commit()
        await db.refresh(runtime)
        self.append_log(runtime_id, "Drive authorization code submitted by user.")
        self.broadcast_status(runtime_id, "launching_notebook")
        return runtime

    # ---------- Stop & Cleanup ----------

    async def stop_runtime(
        self,
        db: AsyncSession,
        runtime_id: str,
        reason: str = "Stopped by user",
    ) -> RuntimeInstance:
        runtime = await db.get(RuntimeInstance, runtime_id)
        if runtime is None:
            raise KeyError(f"Runtime not found: {runtime_id}")

        if runtime.status == "stopped":
            return runtime

        account = await db.get(ColabAccount, runtime.account_id)

        runtime.status = "stopping"
        runtime.drive_auth_url = ""
        await db.commit()
        self.broadcast_status(runtime_id, "stopping")
        self.append_log(runtime_id, f"Stopping runtime '{runtime.session_name}' ({reason})...")

        # Cancel pending Drive future & background lifecycle task
        fut = self._drive_futures.pop(runtime_id, None)
        if fut is not None and not fut.done():
            fut.cancel()

        task = self._tasks.pop(runtime_id, None)
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

        # Terminate SSH port-forward process if active
        self._cf_tunnel_tokens.pop(runtime_id, None)
        proc = self._port_forward_procs.pop(runtime_id, None)
        if proc is not None:
            await self._terminate_process(proc)

        # Stop remote Colab session
        if account is not None:
            provider = get_colab_provider()

            async def on_log(line: str) -> None:
                self.append_log(runtime_id, line)

            try:
                await provider.stop_session(account, runtime.session_name, on_log)
            except Exception as exc:
                self.append_log(runtime_id, f"[WARN] Provider stop_session error: {exc}")

        # Cleanup Cloudflare ingress if any
        try:
            await cloudflare_service.cleanup_runtime_ingress(db, runtime_id)
        except Exception as exc:
            self.append_log(runtime_id, f"[WARN] Cloudflare ingress cleanup error: {exc}")

        # Re-load runtime and account from DB to ensure fresh started_at & CU totals
        runtime = await db.get(RuntimeInstance, runtime_id)
        if runtime is None:
            raise KeyError(f"Runtime not found: {runtime_id}")
        await db.refresh(runtime)
        account = await db.get(ColabAccount, runtime.account_id)
        if account is not None:
            await db.refresh(account)

        now = utcnow()
        cu_consumed = runtime.estimated_cu_consumed or 0.0
        start_ref = runtime.started_at or runtime.created_at
        if start_ref is not None:
            elapsed_seconds = max(
                0.0, (_ensure_utc(now) - _ensure_utc(start_ref)).total_seconds()
            )
            if runtime.started_at is not None:
                # Ensure at least 1 second of metered runtime for sessions that actually ran
                elapsed_seconds = max(elapsed_seconds, 1.0)
            elapsed_hours = elapsed_seconds / 3600.0
            new_cu = round(elapsed_hours * float(runtime.cu_rate_per_hour or 0.0), 6)
            delta_cu = max(0.0, new_cu - cu_consumed)
            cu_consumed = max(cu_consumed, new_cu)
            if account is not None and delta_cu > 0:
                account.estimated_cu_used = round(
                    float(account.estimated_cu_used or 0.0) + delta_cu, 6
                )

        runtime.status = "stopped"
        runtime.stopped_at = now
        runtime.drive_auth_url = ""
        runtime.estimated_cu_consumed = cu_consumed
        await db.commit()
        await db.refresh(runtime)

        self.append_log(
            runtime_id,
            f"Runtime '{runtime.session_name}' stopped. Estimated CU consumed: {cu_consumed:.4f}",
        )
        self.broadcast_status(runtime_id, "stopped")
        return runtime

    async def _terminate_process(self, proc: asyncio.subprocess.Process) -> None:
        if proc.returncode is None:
            try:
                proc.terminate()
                await asyncio.wait_for(proc.wait(), timeout=3.0)
            except asyncio.TimeoutError:
                try:
                    proc.kill()
                    await proc.wait()
                except ProcessLookupError:
                    pass
            except ProcessLookupError:
                pass
        tmp_dir = getattr(proc, "_colab_adc_tmp_dir", None)
        if isinstance(tmp_dir, Path):
            shutil.rmtree(tmp_dir, ignore_errors=True)

    # ---------- Activity, Wait, & Metrics ----------

    async def touch_activity(self, db: AsyncSession, runtime_id: str) -> None:
        runtime = await db.get(RuntimeInstance, runtime_id)
        if runtime is not None:
            runtime.last_activity_at = utcnow()
            await db.commit()

    async def watch_milestones(self, runtime_id: str):
        """Yield only allocation/actionable state, never notebook-generated logs or secrets."""
        sent_allocation = False
        while True:
            # Take the event BEFORE reading state: a commit during the read cannot be missed.
            changed = self._get_status_event(runtime_id)
            async with get_session_factory()() as db:
                rt = await db.get(RuntimeInstance, runtime_id)
            if rt is None:
                yield {"event": "deleted", "runtime_id": runtime_id}
                return
            info = {"runtime_id": rt.id, "gpu_type": rt.gpu_type, "status": rt.status}
            if rt.status in ("stopping", "stopped", "error"):
                yield {"event": rt.status, **info}
                return
            if not sent_allocation and (rt.allocated_at or rt.status in ("waiting_drive_auth", "launching_notebook", "running")):
                sent_allocation = True
                yield {"event": "allocated", **info}
            if rt.status in ("waiting_drive_auth", "running"):
                yield {"event": rt.status, **info}
                return
            try:
                await asyncio.wait_for(changed.wait(), 20)
            except asyncio.TimeoutError:
                yield None  # SSE keepalive; also recheck durable state after a missed signal

    async def wait_until_running(
        self,
        runtime_id: str,
        timeout_seconds: float = 30.0,
    ) -> RuntimeInstance:
        session_factory = get_session_factory()
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_seconds

        while True:
            async with session_factory() as db:
                rt = await db.get(RuntimeInstance, runtime_id)
                if rt is None:
                    raise KeyError(f"Runtime not found: {runtime_id}")
                if rt.status == "running":
                    return rt
                if rt.status == "waiting_drive_auth":
                    raise RuntimeError(
                        "Runtime is waiting for interactive Google Drive authorization"
                    )
                if rt.status == "error":
                    raise RuntimeError(
                        f"Runtime failed to start: {rt.error_message or 'unknown error'}"
                    )
                if rt.status in ("stopping", "stopped"):
                    raise RuntimeError(f"Runtime stopped before becoming ready (status={rt.status})")

            remaining = deadline - loop.time()
            if remaining <= 0:
                raise TimeoutError(
                    f"Timed out waiting {timeout_seconds:.1f}s for runtime '{runtime_id}' to reach running state"
                )
            ev = self._get_status_event(runtime_id)
            try:
                await asyncio.wait_for(ev.wait(), timeout=min(remaining, 0.2))
            except asyncio.TimeoutError:
                pass

    async def probe_metrics(
        self,
        db: AsyncSession,
        runtime_id: str,
    ) -> RuntimeMetricsResponse:
        runtime = await db.get(RuntimeInstance, runtime_id)
        if runtime is None:
            raise KeyError(f"Runtime not found: {runtime_id}")
        account = await db.get(ColabAccount, runtime.account_id)
        if account is None:
            raise KeyError(f"Account not found for runtime: {runtime_id}")
        provider = get_colab_provider()
        return await provider.probe_gpu_metrics(
            account=account,
            session_name=runtime.session_name,
            runtime_id=runtime.id,
            gpu_type=runtime.gpu_type,
        )

    # ---------- AI / Agent Remote Execution (Ad-hoc Code, Actions, Cells) ----------

    async def _load_running_runtime_and_account(
        self, db: AsyncSession, runtime_id: str
    ) -> tuple[RuntimeInstance, ColabAccount]:
        runtime = await db.get(RuntimeInstance, runtime_id)
        if runtime is None:
            raise KeyError(f"Runtime not found: {runtime_id}")
        if runtime.status != "running":
            raise ValueError(
                f"Runtime '{runtime.session_name}' is not running (status={runtime.status})"
            )
        account = await db.get(ColabAccount, runtime.account_id)
        if account is None:
            raise KeyError(f"Account not found for runtime: {runtime_id}")
        return runtime, account

    async def _collect_auto_inject_secrets(self, db: AsyncSession) -> Dict[str, str]:
        env_map: Dict[str, str] = {}
        res = await db.execute(
            select(SavedSecret)
            .where(SavedSecret.auto_inject.is_(True))
            .order_by(SavedSecret.updated_at.asc())
        )
        for sec in res.scalars().all():
            try:
                val = decrypt_secret(sec.encrypted_value)
                if val:
                    env_map[sec.env_key] = val
            except Exception:
                pass
        return env_map

    async def exec_code_on_runtime(
        self,
        db: AsyncSession,
        runtime_id: str,
        code: str,
    ) -> RuntimeExecResponse:
        runtime, account = await self._load_running_runtime_and_account(db, runtime_id)
        provider = get_colab_provider()
        before_ev_count = len(self._events.get(runtime_id, ()))

        async def _log(line: str) -> None:
            self.append_log(runtime_id, line)

        rc, output = await provider.exec_code(
            account=account,
            session_name=runtime.session_name,
            code=code,
            on_log=_log,
        )
        await self.touch_activity(db, runtime_id)
        all_events = self.get_events(runtime_id)
        new_events = all_events[before_ev_count:] if before_ev_count <= len(all_events) else all_events
        return RuntimeExecResponse(
            runtime_id=runtime_id,
            ok=(rc == 0),
            exit_code=rc,
            output=output,
            events=new_events,
        )

    async def exec_cells_on_runtime(
        self,
        db: AsyncSession,
        runtime_id: str,
        cells: List[int],
        params: Optional[Dict[str, Any]] = None,
        env_secrets: Optional[Dict[str, str]] = None,
        action_name: Optional[str] = None,
    ) -> RuntimeExecResponse:
        runtime, account = await self._load_running_runtime_and_account(db, runtime_id)
        provider = get_colab_provider()
        nb_info = notebook_engine.get_notebook(runtime.notebook_id)

        merged_params: Dict[str, Any] = {}
        try:
            stored = json.loads(runtime.params_json or "{}")
            if isinstance(stored, dict):
                merged_params.update(stored)
        except json.JSONDecodeError:
            pass
        if params:
            merged_params.update(params)

        env_inject = await self._collect_auto_inject_secrets(db)
        env_inject.update(
            {
                "COLAB_WEB_RUNTIME_ID": runtime.id,
                "COLAB_WEB_SESSION_NAME": runtime.session_name,
                "COLAB_WEB_ACCOUNT_NAME": account.name,
                "COLAB_WEB_PORT": str(runtime.remote_port),
                "API_KEY": runtime.service_api_key,
            }
        )
        if action_name:
            env_inject["COLAB_WEB_ACTION"] = action_name
        # Re-running a launch cell (e.g. hot model switch) must keep the same service key and tunnel.
        cached_cf_token = self._cf_tunnel_tokens.get(runtime.id, "")
        if cached_cf_token:
            env_inject["CLOUDFLARED_TUNNEL_TOKEN"] = cached_cf_token
            env_inject["CF_TUNNEL_TOKEN"] = cached_cf_token
        if runtime.cf_hostname:
            env_inject["COLAB_WEB_PUBLIC_HOSTNAME"] = runtime.cf_hostname
        if env_secrets:
            env_inject.update({str(k): str(v) for k, v in env_secrets.items()})
        merged_params = self._apply_managed_params(
            notebook_id=nb_info.id,
            params=merged_params,
            service_api_key=runtime.service_api_key,
            cf_hostname=runtime.cf_hostname if cached_cf_token else "",
            has_own_tunnel_token=bool(str(env_inject.get("CF_TUNNEL_TOKEN") or "").strip()),
        )

        tmp_dir = get_settings().data_dir / "tmp" / f"exec-{runtime.id}-{secrets.token_hex(4)}"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        patched_path = tmp_dir / f"{nb_info.id}_action.ipynb"

        collected_lines: List[str] = []
        before_ev_count = len(self._events.get(runtime_id, ()))

        async def _log(line: str) -> None:
            collected_lines.append(line)
            self.append_log(runtime_id, line)

        try:
            notebook_engine.build_patched_notebook(
                notebook_id=nb_info.id,
                params=merged_params,
                env_inject=env_inject,
                output_path=patched_path,
                selected_cells=cells,
                skip_drive_mount=True,
            )
            label = f"action '{action_name}'" if action_name else f"cells {cells}"
            await _log(f"[agent-exec] Running {label} on '{runtime.session_name}'...")
            await provider.exec_notebook(
                account=account,
                session_name=runtime.session_name,
                notebook_path=patched_path,
                on_log=_log,
            )
            await self.touch_activity(db, runtime_id)
            all_events = self.get_events(runtime_id)
            new_events = (
                all_events[before_ev_count:] if before_ev_count <= len(all_events) else all_events
            )
            return RuntimeExecResponse(
                runtime_id=runtime_id,
                ok=True,
                exit_code=0,
                action=action_name,
                cells=cells,
                output="\n".join(collected_lines),
                events=new_events,
            )
        except Exception as exc:
            await _log(f"[agent-exec] Error executing {action_name or cells}: {exc}")
            return RuntimeExecResponse(
                runtime_id=runtime_id,
                ok=False,
                exit_code=1,
                action=action_name,
                cells=cells,
                output="\n".join(collected_lines),
                events=self.get_events(runtime_id)[before_ev_count:],
            )
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    async def exec_action_on_runtime(
        self,
        db: AsyncSession,
        runtime_id: str,
        action_name: str,
        params: Optional[Dict[str, Any]] = None,
        env_secrets: Optional[Dict[str, str]] = None,
    ) -> RuntimeExecResponse:
        runtime, _ = await self._load_running_runtime_and_account(db, runtime_id)
        nb_info = notebook_engine.get_notebook(runtime.notebook_id)
        target = next((a for a in nb_info.actions if a.name == action_name), None)
        if target is None:
            available = [a.name for a in nb_info.actions]
            raise ValueError(
                f"Unknown action '{action_name}' for notebook '{nb_info.id}'. Available: {available}"
            )
        effective_params = dict(target.default_params)
        if params:
            effective_params.update(params)
        return await self.exec_cells_on_runtime(
            db=db,
            runtime_id=runtime_id,
            cells=target.cells,
            params=effective_params,
            env_secrets=env_secrets,
            action_name=target.name,
        )

    # ---------- Idle Watchdog ----------

    def start_watchdog(self) -> None:
        if self._watchdog_task is None or self._watchdog_task.done():
            self._watchdog_task = asyncio.create_task(
                self._watchdog_loop(), name="colab-idle-watchdog"
            )

    async def stop_watchdog(self) -> None:
        if self._watchdog_task is not None and not self._watchdog_task.done():
            self._watchdog_task.cancel()
            await asyncio.gather(self._watchdog_task, return_exceptions=True)
        self._watchdog_task = None

        # Clean up any background tasks, pending futures, and SSH port-forward processes
        for fut in list(self._drive_futures.values()):
            if not fut.done():
                fut.cancel()
        self._drive_futures.clear()

        tasks = list(self._tasks.values())
        self._tasks.clear()
        for t in tasks:
            if not t.done():
                t.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

        procs = list(self._port_forward_procs.values())
        self._port_forward_procs.clear()
        for proc in procs:
            await self._terminate_process(proc)

        self._subscribers.clear()
        self._status_events.clear()

    async def _watchdog_loop(self) -> None:
        try:
            while True:
                interval = max(5, int(get_settings().watchdog_interval_seconds))
                await asyncio.sleep(interval)
                await self.check_idle_runtimes()
        except asyncio.CancelledError:
            raise

    async def check_idle_runtimes(self) -> int:
        """Check all running instances and stop those that exceeded their idle timeout."""
        session_factory = get_session_factory()
        stopped_count = 0
        now = utcnow()
        try:
            async with session_factory() as db:
                result = await db.execute(
                    select(RuntimeInstance).where(
                        RuntimeInstance.status == "running",
                        RuntimeInstance.idle_timeout_minutes > 0,
                    )
                )
                candidates = list(result.scalars().all())
                for rt in candidates:
                    idle_seconds = (
                        _ensure_utc(now) - _ensure_utc(rt.last_activity_at)
                    ).total_seconds()
                    if idle_seconds >= rt.idle_timeout_minutes * 60:
                        await self.stop_runtime(
                            db,
                            rt.id,
                            reason=f"Idle timeout ({rt.idle_timeout_minutes}m) reached",
                        )
                        stopped_count += 1
        except Exception:
            pass
        return stopped_count


orchestrator = RuntimeOrchestrator()
