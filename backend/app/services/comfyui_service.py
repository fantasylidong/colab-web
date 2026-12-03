from __future__ import annotations

import asyncio
import copy
import json
import secrets
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlencode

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


def patch_comfyui_workflow(
    graph: Dict[str, Any],
    *,
    positive_prompt: Optional[str] = None,
    negative_prompt: Optional[str] = None,
    seed: Optional[int] = None,
    steps: Optional[int] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
    frames: Optional[int] = None,
    node_overrides: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], List[str]]:
    """Patch a ComfyUI API-format prompt graph by semantic roles and/or explicit dot-path overrides."""
    patched = copy.deepcopy(graph)
    changes: List[str] = []

    def _node_title(node: Dict[str, Any]) -> str:
        meta = node.get("_meta")
        if isinstance(meta, dict):
            return str(meta.get("title") or "").lower()
        return ""

    # 1. Semantic patching
    pos_done = False
    neg_done = False
    text_candidates: List[Tuple[str, Dict[str, Any], str]] = []

    for node_id, node in patched.items():
        if not isinstance(node, dict):
            continue
        cls = str(node.get("class_type") or "")
        cls_low = cls.lower()
        inputs = node.get("inputs")
        if not isinstance(inputs, dict):
            continue
        title = _node_title(node)

        # Collect text prompt nodes
        if ("cliptextencode" in cls_low or "prompt" in cls_low or "textencode" in cls_low) and (
            "text" in inputs or "prompt" in inputs
        ):
            key = "text" if "text" in inputs else "prompt"
            text_candidates.append((node_id, node, key))
            if negative_prompt is not None and not neg_done and (
                "neg" in title or "negative" in title or "反向" in title
            ):
                inputs[key] = negative_prompt
                changes.append(f"{node_id}.inputs.{key} (negative_prompt)")
                neg_done = True
            elif positive_prompt is not None and not pos_done and (
                "pos" in title or "positive" in title or "正向" in title
            ):
                inputs[key] = positive_prompt
                changes.append(f"{node_id}.inputs.{key} (positive_prompt)")
                pos_done = True

        # Sampler seed & steps
        if "sampler" in cls_low or "ksampler" in cls_low:
            if seed is not None:
                if "noise_seed" in inputs:
                    inputs["noise_seed"] = int(seed)
                    changes.append(f"{node_id}.inputs.noise_seed")
                elif "seed" in inputs:
                    inputs["seed"] = int(seed)
                    changes.append(f"{node_id}.inputs.seed")
            if steps is not None and "steps" in inputs:
                inputs["steps"] = int(steps)
                changes.append(f"{node_id}.inputs.steps")

        # Resolution & frame count
        if width is not None and "width" in inputs and isinstance(inputs["width"], (int, float)):
            inputs["width"] = int(width)
            changes.append(f"{node_id}.inputs.width")
        if height is not None and "height" in inputs and isinstance(inputs["height"], (int, float)):
            inputs["height"] = int(height)
            changes.append(f"{node_id}.inputs.height")
        if frames is not None:
            for fk in ("length", "num_frames", "frames", "video_frames"):
                if fk in inputs and isinstance(inputs[fk], (int, float)):
                    inputs[fk] = int(frames)
                    changes.append(f"{node_id}.inputs.{fk}")
                    break

    # Fallback if text nodes had no positive/negative titles
    if positive_prompt is not None and not pos_done and text_candidates:
        nid, node, key = text_candidates[0]
        node["inputs"][key] = positive_prompt
        changes.append(f"{nid}.inputs.{key} (positive_prompt)")
    if negative_prompt is not None and not neg_done and len(text_candidates) >= 2:
        nid, node, key = text_candidates[1]
        node["inputs"][key] = negative_prompt
        changes.append(f"{nid}.inputs.{key} (negative_prompt)")

    # 2. Explicit dot-path overrides: e.g. {"6.inputs.text": "hello", "4.inputs.cfg": 7.5}
    for path_key, val in (node_overrides or {}).items():
        parts = [p for p in str(path_key).split(".") if p]
        if len(parts) < 2:
            continue
        node_id = parts[0]
        if node_id not in patched or not isinstance(patched[node_id], dict):
            continue
        cursor: Any = patched[node_id]
        # Allow shorthand "<node_id>.<input_name>" as well as "<node_id>.inputs.<input_name>"
        if len(parts) == 2 and parts[1] != "inputs" and isinstance(cursor.get("inputs"), dict):
            cursor["inputs"][parts[1]] = val
            changes.append(f"{node_id}.inputs.{parts[1]}")
            continue
        for seg in parts[1:-1]:
            if not isinstance(cursor, dict):
                cursor = None
                break
            cursor = cursor.setdefault(seg, {})
        if isinstance(cursor, dict):
            cursor[parts[-1]] = val
            changes.append(str(path_key))

    return patched, changes


class ComfyUIService:
    """Bridge for listing ComfyUI workflows, queueing patched prompts, and fetching outputs."""

    def __init__(self, http_client: Optional[httpx.AsyncClient] = None) -> None:
        self._http_client = http_client
        # In-memory mock job registry keyed by (runtime_id, prompt_id)
        self._mock_jobs: Dict[str, Dict[str, Any]] = {}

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
                if dev.get("vram_free"):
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

        base = self._resolve_base_url(rt)
        if graph is None:
            if not workflow_name:
                raise ValueError("Must provide either workflow_json or workflow_name")
            encoded = workflow_name.lstrip("/")
            if not encoded.startswith("workflows/"):
                encoded = f"workflows/{encoded}"
            wf_data = await self._request_json(
                "GET", f"{base}/api/userdata/{encoded}"
            )
            if not isinstance(wf_data, dict):
                raise ValueError(f"Loaded workflow '{workflow_name}' is not a valid JSON object")
            if "nodes" in wf_data and isinstance(wf_data["nodes"], list):
                raise ValueError(
                    "Workflow is in ComfyUI LiteGraph UI format ('nodes' array). "
                    "Please pass API-format prompt JSON via workflow_json or export API format."
                )
            graph = wf_data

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

        resp_data = await self._request_json(
            "POST",
            f"{base}/prompt",
            json_body={"prompt": patched, "client_id": "colab-web-agent"},
        )
        prompt_id = str(resp_data.get("prompt_id") or "")
        if not prompt_id:
            raise RuntimeError(f"ComfyUI /prompt did not return prompt_id: {resp_data}")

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
                        ):
                            items = node_out.get(key)
                            if not isinstance(items, list):
                                continue
                            for item in items:
                                if not isinstance(item, dict) or not item.get("filename"):
                                    continue
                                fname = str(item["filename"])
                                subfolder = str(item.get("subfolder") or "")
                                mtype = str(item.get("type") or "output")
                                qs = urlencode(
                                    {"filename": fname, "subfolder": subfolder, "type": mtype}
                                )
                                outputs.append(
                                    ComfyOutputArtifact(
                                        node_id=str(node_id),
                                        kind=kind,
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
