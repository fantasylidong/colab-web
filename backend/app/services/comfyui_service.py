from __future__ import annotations

import asyncio
import copy
import json
import secrets
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote, urlencode

import httpx
from sqlalchemy.ext.asyncio import AsyncSession

from ..config import get_settings
from ..models import RuntimeInstance
from ..schemas import (
    ComfyJobResultResponse,
    ComfyOutputArtifact,
    ComfyQueueStatusResponse,
    ComfyQueueWorkflowRequest,
    ComfyQueueWorkflowResponse,
    ComfyWorkflowInfo,
)
from .comfy_graph import (
    WorkflowConversionError,
    convert_ui_workflow,
    is_ui_workflow,
    patch_prompt_graph,
)
from .orchestrator import orchestrator

MOCK_COMFY_WORKFLOWS: List[Dict[str, str]] = [
    {"name": "01_Wan2.2_14B_T2V_PRO6000.json", "path": "workflows/01_Wan2.2_14B_T2V_PRO6000.json"},
    {"name": "04_LTX2.5_T2V_AudioVideo.json", "path": "workflows/04_LTX2.5_T2V_AudioVideo.json"},
    {"name": "06_Hunyuan1.5_720p_T2V_PRO6000.json", "path": "workflows/06_Hunyuan1.5_720p_T2V_PRO6000.json"},
    {"name": "08_MiniMaxH3_T2V_AudioVideo.json", "path": "workflows/08_MiniMaxH3_T2V_AudioVideo.json"},
    {"name": "11_MiniMaxH3_R2V_Reference.json", "path": "workflows/11_MiniMaxH3_R2V_Reference.json"},
    {"name": "12_MiniMaxH3_OpenRegenerate2K_IC.json", "path": "workflows/12_MiniMaxH3_OpenRegenerate2K_IC.json"},
]

DEFAULT_MOCK_WORKFLOW_GRAPH: Dict[str, Any] = {
    "1": {
        "class_type": "CLIPTextEncode",
        "_meta": {"title": "Positive Prompt"},
        "inputs": {"text": "cinematic neon cyberpunk street in heavy rain, 4k"},
    },
    "2": {
        "class_type": "CLIPTextEncode",
        "_meta": {"title": "Negative Prompt"},
        "inputs": {"text": "blurry, lowres, watermark, deformed"},
    },
    "3": {
        "class_type": "EmptyHunyuanLatentVideo",
        "_meta": {"title": "Video Latent"},
        "inputs": {"width": 1280, "height": 720, "length": 121, "batch_size": 1},
    },
    "4": {
        "class_type": "KSampler",
        "_meta": {"title": "KSampler"},
        "inputs": {"seed": 42, "steps": 24, "cfg": 6.0},
    },
}


# Kept under its historical name: callers patch API graphs by semantic role (see comfy_graph).
patch_comfyui_workflow = patch_prompt_graph

_OBJECT_INFO_TTL_SECONDS = 600.0


def _describe_prompt_error(resp: httpx.Response) -> str:
    """Summarise a rejected /prompt: ComfyUI reports which node failed validation and why."""
    try:
        data = resp.json()
    except ValueError:
        return f"ComfyUI 拒绝了工作流（HTTP {resp.status_code}）：{resp.text[:300]}"
    error = data.get("error") if isinstance(data, dict) else None
    message = str((error or {}).get("message") or "") if isinstance(error, dict) else str(error or "")
    details: List[str] = []
    node_errors = data.get("node_errors") if isinstance(data, dict) else None
    if isinstance(node_errors, dict):
        for node_id, info in list(node_errors.items())[:6]:
            if not isinstance(info, dict):
                continue
            reasons = [
                f"{err.get('message', '')} {err.get('details', '')}".strip()
                for err in info.get("errors") or []
                if isinstance(err, dict)
            ]
            details.append(f"节点 {node_id}（{info.get('class_type', '?')}）：{'；'.join(reasons)[:240]}")
    summary = message or f"HTTP {resp.status_code}"
    return "ComfyUI 拒绝了工作流：" + summary + (" | " + " | ".join(details) if details else "")


class ComfyUIService:
    """Bridge for listing ComfyUI workflows, queueing patched prompts, and fetching outputs."""

    def __init__(self, http_client: Optional[httpx.AsyncClient] = None) -> None:
        self._http_client = http_client
        # In-memory mock job registry keyed by (runtime_id, prompt_id)
        self._mock_jobs: Dict[str, Dict[str, Any]] = {}
        # Node definitions (/object_info) per runtime: several MB, so cached briefly.
        self._object_info_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}

    def set_http_client(self, client: Optional[httpx.AsyncClient]) -> None:
        self._http_client = client

    def _is_mock_mode(self) -> bool:
        return (
            self._http_client is None
            and get_settings().colab_provider.strip().lower() == "mock"
        )

    def _resolve_base_url(self, runtime: RuntimeInstance) -> str:
        base = (runtime.local_upstream_url or runtime.public_url or "").strip().rstrip("/")
        if not base:
            raise ValueError(
                f"Runtime '{runtime.session_name}' has no reachable ComfyUI endpoint URL"
            )
        return base

    async def _load_comfy_runtime(
        self, db: AsyncSession, runtime_id: str
    ) -> RuntimeInstance:
        rt = await db.get(RuntimeInstance, runtime_id)
        if rt is None:
            raise KeyError(f"Runtime not found: {runtime_id}")
        if rt.status != "running":
            raise ValueError(
                f"Runtime '{rt.session_name}' is not running (status={rt.status})"
            )
        return rt

    async def _request_json(
        self,
        method: str,
        url: str,
        *,
        json_body: Optional[Dict[str, Any]] = None,
        timeout: float = 30.0,
    ) -> Any:
        if self._http_client is not None:
            resp = await self._http_client.request(
                method, url, json=json_body, timeout=timeout
            )
            resp.raise_for_status()
            return resp.json() if resp.content else {}
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.request(method, url, json=json_body)
            resp.raise_for_status()
            return resp.json() if resp.content else {}

    async def list_workflows(
        self, db: AsyncSession, runtime_id: str
    ) -> List[ComfyWorkflowInfo]:
        rt = await self._load_comfy_runtime(db, runtime_id)
        await orchestrator.touch_activity(db, runtime_id)

        if self._is_mock_mode():
            return [
                ComfyWorkflowInfo(name=w["name"], path=w["path"], source="mock")
                for w in MOCK_COMFY_WORKFLOWS
            ]

        base = self._resolve_base_url(rt)
        workflows: List[ComfyWorkflowInfo] = []
        try:
            data = await self._request_json(
                "GET", f"{base}/api/userdata?dir=workflows&recurse=true"
            )
            if isinstance(data, list):
                for entry in data:
                    if isinstance(entry, str) and entry.endswith(".json"):
                        workflows.append(
                            ComfyWorkflowInfo(
                                name=entry.split("/")[-1],
                                path=f"workflows/{entry}",
                                source="comfyui_userdata",
                            )
                        )
                    elif isinstance(entry, dict):
                        name = str(entry.get("name") or entry.get("path") or "")
                        if name.endswith(".json"):
                            workflows.append(
                                ComfyWorkflowInfo(
                                    name=name.split("/")[-1],
                                    path=str(entry.get("path") or f"workflows/{name}"),
                                    source="comfyui_userdata",
                                )
                            )
        except Exception:
            pass
        return workflows

    async def get_queue_status(
        self, db: AsyncSession, runtime_id: str
    ) -> ComfyQueueStatusResponse:
        rt = await self._load_comfy_runtime(db, runtime_id)
        await orchestrator.touch_activity(db, runtime_id)

        if self._is_mock_mode():
            return ComfyQueueStatusResponse(
                runtime_id=rt.id,
                queue_running=0,
                queue_pending=0,
                gpu_name="NVIDIA RTX PRO 6000 Blackwell 96GB"
                if rt.gpu_type.upper() == "G4"
                else f"NVIDIA {rt.gpu_type}",
                vram_free_mb=81920,
                vram_total_mb=98304,
                raw_stats={"mode": "mock", "session": rt.session_name},
            )

        base = self._resolve_base_url(rt)
        queue_data = await self._request_json("GET", f"{base}/queue")
        stats_data: Dict[str, Any] = {}
        try:
            raw_stats = await self._request_json("GET", f"{base}/system_stats")
            if isinstance(raw_stats, dict):
                stats_data = raw_stats
        except Exception:
            pass

        running = queue_data.get("queue_running", []) if isinstance(queue_data, dict) else []
        pending = queue_data.get("queue_pending", []) if isinstance(queue_data, dict) else []

        gpu_name = ""
        vram_free_mb: Optional[int] = None
        vram_total_mb: Optional[int] = None
        devices = stats_data.get("devices") if isinstance(stats_data, dict) else None
        if isinstance(devices, list) and devices:
            dev = devices[0]
            if isinstance(dev, dict):
                gpu_name = str(dev.get("name") or "")
                if dev.get("vram_free") is not None:
                    vram_free_mb = int(dev["vram_free"]) // (1024 * 1024)
                if dev.get("vram_total"):
                    vram_total_mb = int(dev["vram_total"]) // (1024 * 1024)

        return ComfyQueueStatusResponse(
            runtime_id=rt.id,
            queue_running=len(running),
            queue_pending=len(pending),
            gpu_name=gpu_name,
            vram_free_mb=vram_free_mb,
            vram_total_mb=vram_total_mb,
            raw_stats=stats_data,
        )

    # ---------- Workflow files, node definitions and UI -> API conversion ----------

    async def get_object_info(self, rt: RuntimeInstance, refresh: bool = False) -> Dict[str, Any]:
        """Node definitions of this ComfyUI (which inputs each node type takes, in which order)."""
        now = time.monotonic()
        cached = self._object_info_cache.get(rt.id)
        if cached and not refresh and now - cached[0] < _OBJECT_INFO_TTL_SECONDS:
            return cached[1]
        data = await self._request_json("GET", f"{self._resolve_base_url(rt)}/object_info", timeout=60.0)
        if not isinstance(data, dict) or not data:
            raise RuntimeError("ComfyUI /object_info returned no node definitions")
        self._object_info_cache[rt.id] = (now, data)
        return data

    async def load_workflow_file(self, rt: RuntimeInstance, workflow_name: str) -> Dict[str, Any]:
        """Read a workflow JSON saved in ComfyUI's ``user/default/workflows`` directory."""
        relative = workflow_name.lstrip("/")
        if relative.startswith("workflows/"):
            relative = relative[len("workflows/") :]
        # The userdata route takes the file path as ONE path segment, so slashes must be encoded.
        encoded = quote(f"workflows/{relative}", safe="")
        data = await self._request_json("GET", f"{self._resolve_base_url(rt)}/api/userdata/{encoded}")
        if not isinstance(data, dict):
            raise ValueError(f"Loaded workflow '{workflow_name}' is not a valid JSON object")
        return data

    async def find_workflow_file(self, rt: RuntimeInstance, candidates: List[str]) -> Optional[str]:
        """First candidate file name that exists among this ComfyUI's saved workflows."""
        try:
            data = await self._request_json(
                "GET", f"{self._resolve_base_url(rt)}/api/userdata?dir=workflows&recurse=true"
            )
        except httpx.HTTPError:
            return None
        available: Dict[str, str] = {}
        for entry in data if isinstance(data, list) else []:
            path = entry if isinstance(entry, str) else str((entry or {}).get("path") or (entry or {}).get("name") or "")
            if path.endswith(".json"):
                relative = path[len("workflows/") :] if path.startswith("workflows/") else path
                available.setdefault(relative.split("/")[-1].lower(), relative)
        for candidate in candidates:
            hit = available.get(candidate.lower())
            if hit:
                return hit
        return None

    async def find_workflow(
        self, rt: RuntimeInstance, candidates: List[str]
    ) -> Optional[Tuple[Dict[str, Any], str]]:
        """Locate a workflow by candidate file names in every place a ComfyUI machine keeps them.

        Order: the user's saved workflows (which a station notebook may have adapted to the installed
        model files), then the official templates bundled with ComfyUI, then the example workflows
        shipped by installed custom-node packs. Returns ``(workflow_json, where_it_came_from)``.
        """
        if not candidates:
            return None
        base = self._resolve_base_url(rt)

        saved = await self.find_workflow_file(rt, candidates)
        if saved is not None:
            return await self.load_workflow_file(rt, saved), f"ComfyUI 已保存的工作流「{saved}」"

        stems = [c[: -len(".json")] if c.lower().endswith(".json") else c for c in candidates]
        for stem in stems:
            try:
                data = await self._request_json("GET", f"{base}/templates/{quote(stem, safe='')}.json")
            except (httpx.HTTPError, ValueError):
                continue
            if isinstance(data, dict) and data:
                return data, f"ComfyUI 自带的官方模板「{stem}」"

        try:
            packs = await self._request_json("GET", f"{base}/workflow_templates")
        except (httpx.HTTPError, ValueError):
            packs = {}
        wanted = {stem.lower(): stem for stem in stems}
        for pack, names in packs.items() if isinstance(packs, dict) else []:
            for name in names if isinstance(names, list) else []:
                if str(name).lower() not in wanted:
                    continue
                url = f"{base}/api/workflow_templates/{quote(str(pack), safe='')}/{quote(str(name), safe='')}.json"
                try:
                    data = await self._request_json("GET", url)
                except (httpx.HTTPError, ValueError):
                    continue
                if isinstance(data, dict) and data:
                    return data, f"节点包「{pack}」自带的示例工作流「{name}」"
        return None

    async def to_prompt_graph(
        self, rt: RuntimeInstance, graph: Dict[str, Any]
    ) -> Tuple[Dict[str, Any], List[str]]:
        """Return an executable API graph; editor-format workflows are converted with /object_info."""
        if not is_ui_workflow(graph):
            return graph, []
        object_info = await self.get_object_info(rt)
        try:
            result = convert_ui_workflow(graph, object_info)
        except WorkflowConversionError:
            # A node pack may have been installed since the definitions were cached: retry once fresh.
            result = convert_ui_workflow(graph, await self.get_object_info(rt, refresh=True))
        return result.prompt, result.warnings

    async def submit_prompt(self, rt: RuntimeInstance, graph: Dict[str, Any]) -> Dict[str, Any]:
        """POST /prompt, turning ComfyUI's validation errors into a readable message."""
        url = f"{self._resolve_base_url(rt)}/prompt"
        body = {"prompt": graph, "client_id": "colab-web-agent"}
        if self._http_client is not None:
            resp = await self._http_client.request("POST", url, json=body, timeout=60.0)
        else:
            async with httpx.AsyncClient(timeout=60.0) as client:
                resp = await client.request("POST", url, json=body)
        if resp.status_code >= 400:
            raise RuntimeError(_describe_prompt_error(resp))
        data = resp.json() if resp.content else {}
        if not isinstance(data, dict) or not data.get("prompt_id"):
            raise RuntimeError(f"ComfyUI /prompt did not return prompt_id: {data}")
        return data

    async def upload_input_file(self, rt: RuntimeInstance, filename: str, content: bytes) -> str:
        """Upload a reference image/video into ComfyUI's input folder; returns the name loaders use."""
        url = f"{self._resolve_base_url(rt)}/upload/image"
        files = {"image": (filename, content, "application/octet-stream")}
        form = {"type": "input", "overwrite": "true"}
        if self._http_client is not None:
            resp = await self._http_client.request("POST", url, files=files, data=form, timeout=120.0)
        else:
            async with httpx.AsyncClient(timeout=120.0) as client:
                resp = await client.request("POST", url, files=files, data=form)
        resp.raise_for_status()
        data = resp.json() if resp.content else {}
        name = str(data.get("name") or filename)
        subfolder = str(data.get("subfolder") or "")
        return f"{subfolder}/{name}" if subfolder else name

    async def download(self, url: str) -> bytes:
        if self._http_client is not None:
            resp = await self._http_client.request("GET", url, timeout=120.0)
        else:
            async with httpx.AsyncClient(timeout=120.0, follow_redirects=True) as client:
                resp = await client.request("GET", url)
        resp.raise_for_status()
        return resp.content

    async def save_forwarded_video(self, url: str, dest: Path) -> int:
        """Stream a private SSH-forwarded /view response to disk, never following redirects."""
        client = nullcontext(self._http_client) if self._http_client else httpx.AsyncClient(trust_env=False)
        async with client as http:
            async with http.stream("GET", url, follow_redirects=False, timeout=120) as resp:
                resp.raise_for_status()
                output = dest.open("xb")
                try:
                    with output:
                        async for chunk in resp.aiter_bytes(256 * 1024):
                            await asyncio.to_thread(output.write, chunk)
                        if not output.tell():
                            raise ValueError("ComfyUI returned an empty video")
                        return output.tell()
                except (Exception, asyncio.CancelledError):
                    dest.unlink(missing_ok=True)
                    raise

    async def queue_workflow(
        self,
        db: AsyncSession,
        runtime_id: str,
        req: ComfyQueueWorkflowRequest,
    ) -> ComfyQueueWorkflowResponse:
        rt = await self._load_comfy_runtime(db, runtime_id)
        await orchestrator.touch_activity(db, runtime_id)

        workflow_name = (req.workflow_name or "").strip()
        graph: Optional[Dict[str, Any]] = req.workflow_json

        if self._is_mock_mode():
            base_graph = graph if isinstance(graph, dict) else copy.deepcopy(DEFAULT_MOCK_WORKFLOW_GRAPH)
            patched, changes = patch_comfyui_workflow(
                base_graph,
                positive_prompt=req.positive_prompt,
                negative_prompt=req.negative_prompt,
                seed=req.seed,
                steps=req.steps,
                width=req.width,
                height=req.height,
                frames=req.frames,
                node_overrides=req.node_overrides,
            )
            prompt_id = f"mock-prompt-{secrets.token_hex(6)}"
            effective_name = workflow_name or MOCK_COMFY_WORKFLOWS[3]["name"]
            out_file = f"{effective_name.replace('.json', '')}_{prompt_id[-6:]}.mp4"
            base = (rt.public_url or rt.local_upstream_url or "http://127.0.0.1:8188").rstrip("/")
            self._mock_jobs[f"{rt.id}:{prompt_id}"] = {
                "prompt_id": prompt_id,
                "workflow_name": effective_name,
                "patched_graph": patched,
                "status": "completed",
                "outputs": [
                    ComfyOutputArtifact(
                        node_id="9",
                        kind="video",
                        filename=out_file,
                        subfolder="",
                        media_type="output",
                        view_url=f"{base}/view?{urlencode({'filename': out_file, 'subfolder': '', 'type': 'output'})}",
                    )
                ],
                "messages": [
                    f"[mock] Executed workflow {effective_name} on {rt.session_name} ({rt.gpu_type})"
                ],
            }
            orchestrator.append_log(
                rt.id,
                f"[comfyui-mock] Queued workflow '{effective_name}' -> prompt_id={prompt_id} (patched: {changes})",
            )
            return ComfyQueueWorkflowResponse(
                runtime_id=rt.id,
                prompt_id=prompt_id,
                queue_number=1,
                workflow_name=effective_name,
                patched_fields=changes,
                status="queued",
            )

        if graph is None:
            if not workflow_name:
                raise ValueError("Must provide either workflow_json or workflow_name")
            graph = await self.load_workflow_file(rt, workflow_name)

        # Workflows saved from the editor are converted to the executable API format on the fly.
        try:
            graph, conversion_notes = await self.to_prompt_graph(rt, graph)
        except WorkflowConversionError as exc:
            raise ValueError(str(exc)) from exc
        for note in conversion_notes:
            orchestrator.append_log(rt.id, f"[comfyui] {note}")

        patched, changes = patch_comfyui_workflow(
            graph,
            positive_prompt=req.positive_prompt,
            negative_prompt=req.negative_prompt,
            seed=req.seed,
            steps=req.steps,
            width=req.width,
            height=req.height,
            frames=req.frames,
            node_overrides=req.node_overrides,
        )

        resp_data = await self.submit_prompt(rt, patched)
        prompt_id = str(resp_data.get("prompt_id") or "")

        orchestrator.append_log(
            rt.id,
            f"[comfyui] Submitted prompt_id={prompt_id} (workflow={workflow_name or 'inline'}, patched={len(changes)})",
        )
        return ComfyQueueWorkflowResponse(
            runtime_id=rt.id,
            prompt_id=prompt_id,
            queue_number=resp_data.get("number"),
            workflow_name=workflow_name or "inline",
            patched_fields=changes,
            status="queued",
        )

    async def get_job_result(
        self,
        db: AsyncSession,
        runtime_id: str,
        prompt_id: str,
        wait_seconds: float = 0.0,
    ) -> ComfyJobResultResponse:
        rt = await self._load_comfy_runtime(db, runtime_id)
        await orchestrator.touch_activity(db, runtime_id)

        if self._is_mock_mode():
            job = self._mock_jobs.get(f"{rt.id}:{prompt_id}")
            if job is None:
                return ComfyJobResultResponse(
                    runtime_id=rt.id, prompt_id=prompt_id, status="not_found"
                )
            return ComfyJobResultResponse(
                runtime_id=rt.id,
                prompt_id=prompt_id,
                status=job["status"],
                outputs=list(job["outputs"]),
                messages=list(job["messages"]),
            )

        base = self._resolve_base_url(rt)
        public_base = (rt.public_url or base).rstrip("/")
        deadline = asyncio.get_running_loop().time() + max(0.0, min(wait_seconds, 120.0))

        while True:
            hist = await self._request_json("GET", f"{base}/history/{prompt_id}")
            entry = hist.get(prompt_id) if isinstance(hist, dict) else None
            if isinstance(entry, dict):
                status_obj = entry.get("status") or {}
                status_str = str(status_obj.get("status_str") or "")
                completed = bool(status_obj.get("completed", False))
                outputs: List[ComfyOutputArtifact] = []
                raw_outputs = entry.get("outputs") or {}
                if isinstance(raw_outputs, dict):
                    for node_id, node_out in raw_outputs.items():
                        if not isinstance(node_out, dict):
                            continue
                        for key, kind in (
                            ("videos", "video"),
                            ("gifs", "gif"),
                            ("images", "image"),
                            ("audio", "audio"),
                            ("3d", "model"),
                            ("mesh", "model"),
                            ("files", "file"),
                        ):
                            items = node_out.get(key)
                            if not isinstance(items, list):
                                continue
                            for item in items:
                                if not isinstance(item, dict) or not item.get("filename"):
                                    continue
                                # LoadVideo echoes its input under `images`. It is neither an
                                # artifact to archive nor evidence that the job has finished.
                                if item.get("type") == "input":
                                    continue
                                fname = str(item["filename"])
                                # SaveVideo can return its MP4 under `images` (VHS uses `gifs`).
                                # The gallery uses kind to choose the player and reference slots.
                                media_kind = kind
                                if fname.lower().endswith((".mp4", ".webm", ".mov", ".mkv")):
                                    media_kind = "video"
                                elif fname.lower().endswith((".wav", ".mp3", ".ogg", ".flac", ".m4a", ".opus", ".aac")):
                                    media_kind = "audio"
                                elif fname.lower().endswith(".glb"):
                                    media_kind = "model"
                                subfolder = str(item.get("subfolder") or "")
                                mtype = str(item.get("type") or "output")
                                qs = urlencode(
                                    {"filename": fname, "subfolder": subfolder, "type": mtype}
                                )
                                outputs.append(
                                    ComfyOutputArtifact(
                                        node_id=str(node_id),
                                        kind=media_kind,
                                        filename=fname,
                                        subfolder=subfolder,
                                        media_type=mtype,
                                        view_url=f"{public_base}/view?{qs}",
                                    )
                                )
                final_status = (
                    "error"
                    if status_str == "error"
                    else ("completed" if (completed or outputs) else "running")
                )
                return ComfyJobResultResponse(
                    runtime_id=rt.id,
                    prompt_id=prompt_id,
                    status=final_status,
                    outputs=outputs,
                    messages=list(status_obj.get("messages") or []),
                )

            if asyncio.get_running_loop().time() >= deadline:
                return ComfyJobResultResponse(
                    runtime_id=rt.id, prompt_id=prompt_id, status="queued"
                )
            await asyncio.sleep(1.0)

    async def interrupt(self, db: AsyncSession, runtime_id: str) -> Dict[str, Any]:
        rt = await self._load_comfy_runtime(db, runtime_id)
        await orchestrator.touch_activity(db, runtime_id)

        if self._is_mock_mode():
            orchestrator.append_log(rt.id, f"[comfyui-mock] Sent /interrupt to '{rt.session_name}'")
            return {"ok": True, "runtime_id": rt.id, "mode": "mock"}

        base = self._resolve_base_url(rt)
        await self._request_json("POST", f"{base}/interrupt")
        orchestrator.append_log(rt.id, f"[comfyui] Sent /interrupt to '{rt.session_name}'")
        return {"ok": True, "runtime_id": rt.id}


comfyui_service = ComfyUIService()
