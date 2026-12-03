from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any, Dict, List

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ..config import get_settings
from ..db import get_db
from ..deps import get_current_admin
from ..models import (
    AdminUser,
    CloudflareConfig,
    ColabAccount,
    Conversation,
    NotebookLastConfig,
    NotebookPreset,
    SavedSecret,
    utcnow,
)
from ..schemas import (
    BackupExportRequest,
    BackupExportResponse,
    BackupImportRequest,
    BackupImportResponse,
    EnvSnippetRequest,
    EnvSnippetResponse,
    NotebookLastConfigResponse,
    SavedSecretCreateRequest,
    SavedSecretResponse,
    SavedSecretRevealResponse,
    SavedSecretUpdateRequest,
)
from ..security import (
    decrypt_bundle_with_passphrase,
    decrypt_secret,
    encrypt_bundle_with_passphrase,
    encrypt_secret,
    mask_secret,
)
from ..services.cloudflare_service import cloudflare_service

router = APIRouter(prefix="/api/settings", tags=["settings"])

ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
VALID_CATEGORIES = {"huggingface", "tunnel", "llm_api", "custom"}


def _normalize_env_key(raw: str) -> str:
    cleaned = raw.strip().upper()
    if not ENV_KEY_RE.match(cleaned):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="环境变量名只能包含字母、数字和下划线，且不能以数字开头（例如 HF_TOKEN）",
        )
    return cleaned


def _to_secret_response(sec: SavedSecret) -> SavedSecretResponse:
    try:
        plain = decrypt_secret(sec.encrypted_value)
        preview = mask_secret(plain)
    except Exception:
        preview = "••••••••"
    return SavedSecretResponse(
        id=sec.id,
        name=sec.name,
        env_key=sec.env_key,
        category=sec.category,
        value_preview=preview,
        auto_inject=sec.auto_inject,
        description=sec.description,
        created_at=sec.created_at,
        updated_at=sec.updated_at,
    )


def _to_last_config_response(cfg: NotebookLastConfig) -> NotebookLastConfigResponse:
    try:
        params = json.loads(cfg.params_json or "{}")
        if not isinstance(params, dict):
            params = {}
    except json.JSONDecodeError:
        params = {}
    try:
        secret_ids = json.loads(cfg.secret_ids_json or "[]")
        if not isinstance(secret_ids, list):
            secret_ids = []
    except json.JSONDecodeError:
        secret_ids = []
    return NotebookLastConfigResponse(
        notebook_id=cfg.notebook_id,
        account_id=cfg.account_id,
        gpu_type=cfg.gpu_type,
        high_mem=cfg.high_mem,
        mount_drive=cfg.mount_drive,
        subdomain=cfg.subdomain,
        cf_mode=cfg.cf_mode,
        idle_timeout_minutes=cfg.idle_timeout_minutes,
        params=params,
        secret_ids=[str(x) for x in secret_ids],
        updated_at=cfg.updated_at,
    )


# ---------- Global Reusable Secrets Vault ----------


@router.get("/secrets", response_model=List[SavedSecretResponse])
async def list_saved_secrets(
    _admin: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> List[SavedSecretResponse]:
    res = await db.execute(select(SavedSecret).order_by(SavedSecret.updated_at.desc()))
    return [_to_secret_response(sec) for sec in res.scalars().all()]


@router.post("/secrets", response_model=SavedSecretResponse, status_code=status.HTTP_201_CREATED)
async def create_saved_secret(
    req: SavedSecretCreateRequest,
    _admin: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> SavedSecretResponse:
    name = req.name.strip()
    env_key = _normalize_env_key(req.env_key)
    category = req.category.strip().lower() if req.category else "custom"
    if category not in VALID_CATEGORIES:
        category = "custom"

    existing = await db.execute(select(SavedSecret).where(SavedSecret.name == name))
    if existing.scalar_one_or_none() is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"已存在同名密钥「{name}」",
        )

    sec = SavedSecret(
        name=name,
        env_key=env_key,
        category=category,
        encrypted_value=encrypt_secret(req.value.strip()),
        auto_inject=req.auto_inject,
        description=req.description.strip(),
    )
    db.add(sec)
    await db.commit()
    await db.refresh(sec)
    return _to_secret_response(sec)


@router.patch("/secrets/{secret_id}", response_model=SavedSecretResponse)
async def update_saved_secret(
    secret_id: str,
    req: SavedSecretUpdateRequest,
    _admin: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> SavedSecretResponse:
    sec = await db.get(SavedSecret, secret_id)
    if sec is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Secret not found: {secret_id}",
        )

    if req.name is not None:
        new_name = req.name.strip()
        if new_name != sec.name:
            dup = await db.execute(select(SavedSecret).where(SavedSecret.name == new_name))
            if dup.scalar_one_or_none() is not None:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=f"已存在同名密钥「{new_name}」",
                )
            sec.name = new_name

    if req.env_key is not None:
        sec.env_key = _normalize_env_key(req.env_key)
    if req.category is not None:
        cat = req.category.strip().lower()
        sec.category = cat if cat in VALID_CATEGORIES else "custom"
    if req.value is not None and req.value.strip():
        sec.encrypted_value = encrypt_secret(req.value.strip())
    if req.auto_inject is not None:
        sec.auto_inject = req.auto_inject
    if req.description is not None:
        sec.description = req.description.strip()

    sec.updated_at = utcnow()
    await db.commit()
    await db.refresh(sec)
    return _to_secret_response(sec)


@router.post("/secrets/{secret_id}/reveal", response_model=SavedSecretRevealResponse)
async def reveal_saved_secret(
    secret_id: str,
    _admin: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> SavedSecretRevealResponse:
    sec = await db.get(SavedSecret, secret_id)
    if sec is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Secret not found: {secret_id}",
        )
    try:
        plain = decrypt_secret(sec.encrypted_value)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc
    return SavedSecretRevealResponse(
        id=sec.id,
        name=sec.name,
        env_key=sec.env_key,
        plain_value=plain,
    )


@router.delete("/secrets/{secret_id}")
async def delete_saved_secret(
    secret_id: str,
    _admin: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    sec = await db.get(SavedSecret, secret_id)
    if sec is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Secret not found: {secret_id}",
        )
    await db.delete(sec)
    await db.commit()
    return {"deleted": True, "id": secret_id}


# ---------- Remembered Last Notebook Launch Configs ----------


@router.get("/notebook-configs", response_model=Dict[str, NotebookLastConfigResponse])
async def list_notebook_last_configs(
    _admin: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, NotebookLastConfigResponse]:
    res = await db.execute(select(NotebookLastConfig))
    return {cfg.notebook_id: _to_last_config_response(cfg) for cfg in res.scalars().all()}


@router.delete("/notebook-configs/{notebook_id}")
async def delete_notebook_last_config(
    notebook_id: str,
    _admin: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    cfg = await db.get(NotebookLastConfig, notebook_id)
    if cfg is not None:
        await db.delete(cfg)
        await db.commit()
    return {"deleted": True, "notebook_id": notebook_id}


# ---------- Portable Passphrase-Encrypted Backup Export / Import ----------


@router.post("/backup/export", response_model=BackupExportResponse)
async def export_encrypted_backup(
    req: BackupExportRequest,
    _admin: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> BackupExportResponse:
    payload: Dict[str, Any] = {
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "app": "colab-web",
        "schema_version": 1,
    }
    summary: Dict[str, int] = {
        "accounts": 0,
        "cloudflare": 0,
        "secrets": 0,
        "presets": 0,
        "conversations": 0,
    }

    account_id_to_name: Dict[str, str] = {}
    acc_res = await db.execute(select(ColabAccount).order_by(ColabAccount.created_at.asc()))
    all_accounts = list(acc_res.scalars().all())
    for acc in all_accounts:
        account_id_to_name[acc.id] = acc.name

    if req.include_accounts:
        exported_accounts = []
        for acc in all_accounts:
            creds_raw = decrypt_secret(acc.encrypted_credentials) if acc.encrypted_credentials else ""
            exported_accounts.append(
                {
                    "name": acc.name,
                    "email": acc.email,
                    "tier": acc.tier,
                    "auth_mode": acc.auth_mode,
                    "monthly_cu_budget": acc.monthly_cu_budget,
                    "notes": acc.notes,
                    "credentials_raw": creds_raw,
                }
            )
        payload["accounts"] = exported_accounts
        summary["accounts"] = len(exported_accounts)

    if req.include_cloudflare:
        cf = await cloudflare_service.get_or_init_config(db)
        cf_token = decrypt_secret(cf.encrypted_api_token) if cf.encrypted_api_token else ""
        payload["cloudflare"] = {
            "enabled": cf.enabled,
            "api_token": cf_token,
            "account_id": cf.account_id,
            "zone_id": cf.zone_id,
            "base_domain": cf.base_domain,
            "default_mode": cf.default_mode,
            "control_plane_subdomain": cf.control_plane_subdomain,
        }
        summary["cloudflare"] = 1 if (cf_token or cf.base_domain or cf.account_id) else 0

    if req.include_secrets:
        sec_res = await db.execute(select(SavedSecret).order_by(SavedSecret.created_at.asc()))
        exported_secrets = []
        for sec in sec_res.scalars().all():
            exported_secrets.append(
                {
                    "name": sec.name,
                    "env_key": sec.env_key,
                    "category": sec.category,
                    "value": decrypt_secret(sec.encrypted_value),
                    "auto_inject": sec.auto_inject,
                    "description": sec.description,
                }
            )
        payload["secrets"] = exported_secrets
        summary["secrets"] = len(exported_secrets)

    if req.include_presets:
        preset_res = await db.execute(select(NotebookPreset).order_by(NotebookPreset.created_at.asc()))
        exported_presets = []
        for p in preset_res.scalars().all():
            env_secrets: Dict[str, str] = {}
            if p.env_secrets_encrypted:
                try:
                    env_secrets = json.loads(decrypt_secret(p.env_secrets_encrypted))
                except Exception:
                    env_secrets = {}
            try:
                params = json.loads(p.params_json or "{}")
            except json.JSONDecodeError:
                params = {}
            exported_presets.append(
                {
                    "name": p.name,
                    "notebook_id": p.notebook_id,
                    "gpu_type": p.gpu_type,
                    "high_mem": p.high_mem,
                    "mount_drive": p.mount_drive,
                    "subdomain": p.subdomain,
                    "idle_timeout_minutes": p.idle_timeout_minutes,
                    "params": params,
                    "env_secrets": env_secrets,
                    "description": p.description,
                }
            )
        payload["presets"] = exported_presets
        summary["presets"] = len(exported_presets)

    if req.include_conversations:
        conv_res = await db.execute(select(Conversation).order_by(Conversation.created_at.asc()))
        exported_convs = []
        for c in conv_res.scalars().all():
            try:
                params = json.loads(c.params_json or "{}")
            except json.JSONDecodeError:
                params = {}
            exported_convs.append(
                {
                    "title": c.title,
                    "account_name": account_id_to_name.get(c.account_id, ""),
                    "notebook_id": c.notebook_id,
                    "gpu_type": c.gpu_type,
                    "mount_drive": c.mount_drive,
                    "subdomain": c.subdomain,
                    "model_name": c.model_name,
                    "system_prompt": c.system_prompt,
                    "params": params,
                    "auto_wake": c.auto_wake,
                }
            )
        payload["conversations"] = exported_convs
        summary["conversations"] = len(exported_convs)

    try:
        bundle = encrypt_bundle_with_passphrase(
            json.dumps(payload, ensure_ascii=False), req.passphrase
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc

    ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M")
    return BackupExportResponse(
        filename=f"colab-web-backup-{ts}.json",
        summary=summary,
        bundle=bundle,
    )


@router.post("/backup/import", response_model=BackupImportResponse)
async def import_encrypted_backup(
    req: BackupImportRequest,
    _admin: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> BackupImportResponse:
    strategy = req.conflict_strategy if req.conflict_strategy in ("merge", "overwrite") else "merge"
    try:
        raw_json = decrypt_bundle_with_passphrase(req.bundle, req.passphrase)
        payload = json.loads(raw_json)
        if not isinstance(payload, dict):
            raise ValueError("Invalid decrypted payload")
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc

    imported = {"accounts": 0, "cloudflare": 0, "secrets": 0, "presets": 0, "conversations": 0}
    updated = {"accounts": 0, "cloudflare": 0, "secrets": 0, "presets": 0, "conversations": 0}
    skipped = {"accounts": 0, "cloudflare": 0, "secrets": 0, "presets": 0, "conversations": 0}
    warnings: List[str] = []

    # 1. Accounts
    for item in payload.get("accounts") or []:
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        existing = (
            await db.execute(select(ColabAccount).where(ColabAccount.name == name))
        ).scalar_one_or_none()
        creds_raw = str(item.get("credentials_raw") or "")
        enc_creds = encrypt_secret(creds_raw) if creds_raw else ""
        if existing is None:
            db.add(
                ColabAccount(
                    name=name,
                    email=str(item.get("email") or ""),
                    tier=str(item.get("tier") or "pro_plus"),
                    status="active" if enc_creds else "pending",
                    auth_mode=str(item.get("auth_mode") or "adc"),
                    encrypted_credentials=enc_creds,
                    monthly_cu_budget=float(item.get("monthly_cu_budget", 600.0)),
                    notes=str(item.get("notes") or ""),
                    last_verified_at=utcnow() if enc_creds else None,
                )
            )
            imported["accounts"] += 1
        elif strategy == "overwrite":
            existing.email = str(item.get("email") or existing.email)
            existing.tier = str(item.get("tier") or existing.tier)
            existing.auth_mode = str(item.get("auth_mode") or existing.auth_mode)
            existing.monthly_cu_budget = float(
                item.get("monthly_cu_budget", existing.monthly_cu_budget)
            )
            existing.notes = str(item.get("notes") or existing.notes)
            if enc_creds:
                existing.encrypted_credentials = enc_creds
                existing.status = "active"
                existing.last_verified_at = utcnow()
            existing.updated_at = utcnow()
            updated["accounts"] += 1
        else:
            skipped["accounts"] += 1
    await db.flush()

    # 2. Cloudflare config
    cf_item = payload.get("cloudflare")
    if isinstance(cf_item, dict) and (
        cf_item.get("api_token") or cf_item.get("base_domain") or cf_item.get("account_id")
    ):
        cf = await cloudflare_service.get_or_init_config(db)
        has_existing = bool(cf.encrypted_api_token or cf.base_domain)
        if not has_existing or strategy == "overwrite":
            cf.enabled = bool(cf_item.get("enabled", True))
            if cf_item.get("api_token"):
                cf.encrypted_api_token = encrypt_secret(str(cf_item["api_token"]))
            cf.account_id = str(cf_item.get("account_id") or cf.account_id)
            cf.zone_id = str(cf_item.get("zone_id") or cf.zone_id)
            cf.base_domain = str(cf_item.get("base_domain") or cf.base_domain)
            cf.default_mode = str(cf_item.get("default_mode") or cf.default_mode)
            cf.control_plane_subdomain = str(
                cf_item.get("control_plane_subdomain") or cf.control_plane_subdomain
            )
            cf.updated_at = utcnow()
            if has_existing:
                updated["cloudflare"] += 1
            else:
                imported["cloudflare"] += 1
        else:
            skipped["cloudflare"] += 1

    # 3. Saved Secrets
    for item in payload.get("secrets") or []:
        name = str(item.get("name") or "").strip()
        raw_env = str(item.get("env_key") or "").strip().upper()
        raw_val = str(item.get("value") or "").strip()
        if not name or not raw_env or not raw_val or not ENV_KEY_RE.match(raw_env):
            warnings.append(f"跳过无效密钥项: {name or raw_env}")
            continue
        existing = (
            await db.execute(select(SavedSecret).where(SavedSecret.name == name))
        ).scalar_one_or_none()
        cat = str(item.get("category") or "custom").lower()
        if cat not in VALID_CATEGORIES:
            cat = "custom"
        if existing is None:
            db.add(
                SavedSecret(
                    name=name,
                    env_key=raw_env,
                    category=cat,
                    encrypted_value=encrypt_secret(raw_val),
                    auto_inject=bool(item.get("auto_inject", True)),
                    description=str(item.get("description") or ""),
                )
            )
            imported["secrets"] += 1
        elif strategy == "overwrite":
            existing.env_key = raw_env
            existing.category = cat
            existing.encrypted_value = encrypt_secret(raw_val)
            existing.auto_inject = bool(item.get("auto_inject", True))
            existing.description = str(item.get("description") or "")
            existing.updated_at = utcnow()
            updated["secrets"] += 1
        else:
            skipped["secrets"] += 1

    # 4. Notebook Presets
    for item in payload.get("presets") or []:
        name = str(item.get("name") or "").strip()
        notebook_id = str(item.get("notebook_id") or "").strip()
        if not name or not notebook_id:
            continue
        existing = (
            await db.execute(select(NotebookPreset).where(NotebookPreset.name == name))
        ).scalar_one_or_none()
        env_secrets = item.get("env_secrets") or {}
        enc_env = (
            encrypt_secret(json.dumps(env_secrets, ensure_ascii=False))
            if isinstance(env_secrets, dict) and env_secrets
            else ""
        )
        params_json = json.dumps(item.get("params") or {}, ensure_ascii=False)
        if existing is None:
            db.add(
                NotebookPreset(
                    name=name,
                    notebook_id=notebook_id,
                    gpu_type=str(item.get("gpu_type") or "H100"),
                    high_mem=bool(item.get("high_mem", True)),
                    mount_drive=bool(item.get("mount_drive", False)),
                    subdomain=str(item.get("subdomain") or ""),
                    idle_timeout_minutes=int(item.get("idle_timeout_minutes", 25)),
                    params_json=params_json,
                    env_secrets_encrypted=enc_env,
                    description=str(item.get("description") or ""),
                )
            )
            imported["presets"] += 1
        elif strategy == "overwrite":
            existing.notebook_id = notebook_id
            existing.gpu_type = str(item.get("gpu_type") or existing.gpu_type)
            existing.high_mem = bool(item.get("high_mem", existing.high_mem))
            existing.mount_drive = bool(item.get("mount_drive", existing.mount_drive))
            existing.subdomain = str(item.get("subdomain") or "")
            existing.idle_timeout_minutes = int(item.get("idle_timeout_minutes", 25))
            existing.params_json = params_json
            if enc_env:
                existing.env_secrets_encrypted = enc_env
            existing.description = str(item.get("description") or "")
            existing.updated_at = utcnow()
            updated["presets"] += 1
        else:
            skipped["presets"] += 1

    # 5. Conversations (resolved by account_name)
    acc_name_map = {
        a.name: a.id
        for a in (await db.execute(select(ColabAccount))).scalars().all()
    }
    for item in payload.get("conversations") or []:
        title = str(item.get("title") or "").strip()
        acc_name = str(item.get("account_name") or "").strip()
        account_id = acc_name_map.get(acc_name)
        if not title or not account_id:
            if title and not account_id:
                warnings.append(f"对话「{title}」绑定的账户「{acc_name}」不存在，已跳过")
            continue
        existing = (
            await db.execute(select(Conversation).where(Conversation.title == title))
        ).scalar_one_or_none()
        params_json = json.dumps(item.get("params") or {}, ensure_ascii=False)
        if existing is None:
            db.add(
                Conversation(
                    title=title,
                    account_id=account_id,
                    notebook_id=str(item.get("notebook_id") or ""),
                    gpu_type=str(item.get("gpu_type") or "H100"),
                    mount_drive=bool(item.get("mount_drive", False)),
                    subdomain=str(item.get("subdomain") or ""),
                    model_name=str(item.get("model_name") or "default"),
                    system_prompt=str(item.get("system_prompt") or ""),
                    params_json=params_json,
                    auto_wake=bool(item.get("auto_wake", True)),
                )
            )
            imported["conversations"] += 1
        elif strategy == "overwrite":
            existing.account_id = account_id
            existing.notebook_id = str(item.get("notebook_id") or existing.notebook_id)
            existing.gpu_type = str(item.get("gpu_type") or existing.gpu_type)
            existing.mount_drive = bool(item.get("mount_drive", existing.mount_drive))
            existing.subdomain = str(item.get("subdomain") or "")
            existing.model_name = str(item.get("model_name") or "default")
            existing.system_prompt = str(item.get("system_prompt") or "")
            existing.params_json = params_json
            existing.auto_wake = bool(item.get("auto_wake", True))
            existing.updated_at = utcnow()
            updated["conversations"] += 1
        else:
            skipped["conversations"] += 1

    await db.commit()
    return BackupImportResponse(
        imported=imported,
        updated=updated,
        skipped=skipped,
        warnings=warnings,
    )


@router.post("/export-env", response_model=EnvSnippetResponse)
async def export_env_snippet(
    req: EnvSnippetRequest,
    _admin: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> EnvSnippetResponse:
    settings = get_settings()
    cf = await cloudflare_service.get_or_init_config(db)
    cf_token_plain = decrypt_secret(cf.encrypted_api_token) if cf.encrypted_api_token else ""

    lines = [
        "# Generated by Colab Web — 可直接复用至下次 Docker 部署的 .env",
        f"COLAB_PROVIDER={settings.colab_provider}",
        f"DEFAULT_IDLE_TIMEOUT_MINUTES={settings.default_idle_timeout_minutes}",
        "",
        "# Cloudflare Tunnel & DNS",
        f"CF_API_TOKEN={cf_token_plain if req.include_secrets else mask_secret(cf_token_plain)}",
        f"CF_ACCOUNT_ID={cf.account_id}",
        f"CF_ZONE_ID={cf.zone_id}",
        f"CF_BASE_DOMAIN={cf.base_domain}",
        f"CF_DEFAULT_MODE={cf.default_mode}",
    ]

    sec_res = await db.execute(select(SavedSecret).order_by(SavedSecret.env_key.asc()))
    secrets_list = list(sec_res.scalars().all())
    if secrets_list:
        lines.append("")
        lines.append("# Global Vault Secrets (供脚本或其他容器复用参考)")
        for sec in secrets_list:
            val = decrypt_secret(sec.encrypted_value)
            rendered = val if req.include_secrets else mask_secret(val)
            lines.append(f"# {sec.name}")
            lines.append(f"{sec.env_key}={rendered}")

    return EnvSnippetResponse(content="\n".join(lines) + "\n", masked=not req.include_secrets)
