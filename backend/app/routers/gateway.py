from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import httpx
from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, Response, status
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ..config import get_settings
from ..db import get_db
from ..models import ColabAccount, GalleryAsset, RuntimeInstance, StudioTask, StudioWorkflow, utcnow
from ..schemas import StudioTaskCreateRequest
from ..services.colab_provider import MockColabProvider
from ..services.gateway_protocols import (
    estimate_tokens,
    mock_embeddings,
    mock_png,
    mock_rerank,
    mock_wav,
)
from ..services.gateway_service import (
    GatewayAuthContext,
    UpstreamResponseError,
    gateway_service,
)
from ..services.notebook_engine import notebook_engine
from ..services.orchestrator import orchestrator
from ..services.studio_service import studio_service

router = APIRouter(prefix="/gateway", tags=["gateway"])

_HOP_BY_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
}

_DEFAULT_IMAGE_WORKFLOW = "moss-image-sft"
_DEFAULT_VIDEO_WORKFLOW = "wan22-t2v-14b"
_ASSET_URL_TTL_SECONDS = 3600


# --------------------------------------------------------------------------------------
# Shared helpers
# --------------------------------------------------------------------------------------


def _trace_headers(
    account_id: str,
    account_name: str,
    session_name: str,
    auto_woke: bool,
) -> Dict[str, str]:
    return {
        "X-Colab-Account": account_name,
        "X-Colab-Account-Id": account_id,
        "X-Colab-Runtime": session_name,
        "X-Colab-Auto-Woke": "true" if auto_woke else "false",
    }


def _account_headers(ctx: GatewayAuthContext) -> Dict[str, str]:
    return {"X-Colab-Account": ctx.account.name, "X-Colab-Account-Id": ctx.account.id}


async def _auth(
    db: AsyncSession,
    authorization: Optional[str],
    x_api_key: Optional[str],
    x_colab_account: Optional[str] = None,
) -> GatewayAuthContext:
    return await gateway_service.resolve_gateway_auth(
        db=db,
        authorization=authorization,
        x_api_key=x_api_key,
        x_colab_account=x_colab_account,
    )


async def _json_body(request: Request) -> Dict[str, Any]:
    try:
        payload = await request.json()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Request body must be valid JSON",
        ) from exc
    if not isinstance(payload, dict):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Request body must be a JSON object",
        )
    return payload


def _upstream_error_response(exc: UpstreamResponseError, headers: Dict[str, str]) -> Response:
    """Relay the runtime's own error envelope untouched so SDKs can parse it natively."""
    return Response(
        content=exc.body,
        status_code=exc.status_code,
        media_type=exc.content_type or "application/json",
        headers=headers,
    )


def _notebook_meta(ctx: GatewayAuthContext) -> Tuple[str, List[str]]:
    """(service_type, capabilities) of the notebook bound to the caller's conversation."""
    if ctx.conversation is None:
        return "", []
    try:
        nb = notebook_engine.get_notebook(ctx.conversation.notebook_id)
    except KeyError:
        return "", []
    return nb.service_type, list(nb.capabilities)


def _uses_studio(ctx: GatewayAuthContext) -> bool:
    """Image/video generation goes through the ComfyUI Studio queue unless the bound notebook is a
    different server that implements the OpenAI media routes itself."""
    service_type, _ = _notebook_meta(ctx)
    return service_type in ("", "comfyui")


def _public_base_url(request: Request) -> str:
    proto = request.headers.get("x-forwarded-proto") or request.url.scheme
    host = request.headers.get("x-forwarded-host") or request.headers.get("host") or request.url.netloc
    return f"{proto.split(',')[0].strip()}://{host.split(',')[0].strip()}"


def _asset_signature(asset_id: str, expires: int) -> str:
    key = get_settings().resolved_master_key.encode("utf-8")
    msg = f"gateway-asset:{asset_id}:{expires}".encode("utf-8")
    return hmac.new(key, msg, hashlib.sha256).hexdigest()[:40]


def _signed_asset_url(request: Request, asset_id: str) -> str:
    """Time-limited download link so API clients can fetch results without sending credentials."""
    expires = int(time.time()) + _ASSET_URL_TTL_SECONDS
    sig = _asset_signature(asset_id, expires)
    return f"{_public_base_url(request)}/gateway/v1/files/{asset_id}/content?expires={expires}&sig={sig}"


def _parse_size(raw: Any, default: Tuple[int, int]) -> Tuple[int, int]:
    text = str(raw or "").lower().strip()
    if "x" in text:
        left, _, right = text.partition("x")
        try:
            width, height = int(left), int(right)
            if 64 <= width <= 8192 and 64 <= height <= 8192:
                return width, height
        except ValueError:
            pass
    return default


def _opt_number(value: Any, cast: Any) -> Any:
    if value is None or value == "":
        return None
    try:
        return cast(value)
    except (TypeError, ValueError):
        return None


# --------------------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------------------


@router.get("/v1/models")
async def gateway_list_models(
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="x-api-key"),
    x_colab_account: Optional[str] = Header(default=None, alias="X-Colab-Account"),
    db: AsyncSession = Depends(get_db),
) -> JSONResponse:
    ctx = await _auth(db, authorization, x_api_key, x_colab_account)
    service_type, capabilities = _notebook_meta(ctx)

    model_ids: List[str] = []
    if ctx.conversation is not None:
        if ctx.conversation.model_name:
            model_ids.append(ctx.conversation.model_name)
        # Models actually served by the bound runtime (never wakes a stopped machine just to list).
        if ctx.conversation.active_runtime_id:
            runtime = await db.get(RuntimeInstance, ctx.conversation.active_runtime_id)
            if runtime is not None and runtime.status == "running":
                for mid in await gateway_service.list_upstream_models(runtime):
                    if mid not in model_ids:
                        model_ids.append(mid)
        if ctx.conversation.notebook_id and ctx.conversation.notebook_id not in model_ids:
            model_ids.append(ctx.conversation.notebook_id)
    if not model_ids:
        model_ids.append("default")

    created_ts = int(time.time())
    account_meta = gateway_service.account_meta(ctx.account)
    data = [
        {
            "id": mid,
            "object": "model",
            "created": created_ts,
            "owned_by": f"colab-account:{ctx.account.name}",
            "x_colab_account": account_meta,
            "x_colab_conversation_id": ctx.conversation.id if ctx.conversation else None,
            "x_colab_service_type": service_type,
            "x_colab_capabilities": capabilities,
        }
        for mid in model_ids
    ]

    return JSONResponse(
        content={
            "object": "list",
            "data": data,
            "x_colab_account": account_meta,
            "x_colab_capabilities": capabilities,
        },
        headers=_account_headers(ctx),
    )


# --------------------------------------------------------------------------------------
# Chat: OpenAI Chat Completions + Anthropic Messages (both support stream=true)
# --------------------------------------------------------------------------------------


@router.post("/v1/chat/completions")
async def gateway_chat_completions(
    request: Request,
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="x-api-key"),
    x_colab_account: Optional[str] = Header(default=None, alias="X-Colab-Account"),
    db: AsyncSession = Depends(get_db),
) -> Response:
    ctx = await _auth(db, authorization, x_api_key, x_colab_account)
    payload = await _json_body(request)

    runtime, auto_woke = await gateway_service.ensure_account_runtime(db, ctx)
    headers = _trace_headers(ctx.account.id, ctx.account.name, runtime.session_name, auto_woke)
    try:
        return await gateway_service.chat_completion_response(
            db=db,
            conversation=ctx.conversation,
            runtime=runtime,
            payload=payload,
            trace_headers=headers,
        )
    except UpstreamResponseError as exc:
        return _upstream_error_response(exc, headers)


@router.post("/v1/messages")
async def gateway_anthropic_messages(
    request: Request,
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="x-api-key"),
    x_colab_account: Optional[str] = Header(default=None, alias="X-Colab-Account"),
    db: AsyncSession = Depends(get_db),
) -> Response:
    ctx = await _auth(db, authorization, x_api_key, x_colab_account)
    payload = await _json_body(request)

    runtime, auto_woke = await gateway_service.ensure_account_runtime(db, ctx)
    headers = _trace_headers(ctx.account.id, ctx.account.name, runtime.session_name, auto_woke)
    try:
        return await gateway_service.anthropic_messages_response(
            db=db,
            conversation=ctx.conversation,
            runtime=runtime,
            payload=payload,
            trace_headers=headers,
        )
    except UpstreamResponseError as exc:
        return _upstream_error_response(exc, headers)


@router.post("/v1/messages/count_tokens")
async def gateway_anthropic_count_tokens(
    request: Request,
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="x-api-key"),
    x_colab_account: Optional[str] = Header(default=None, alias="X-Colab-Account"),
    db: AsyncSession = Depends(get_db),
) -> JSONResponse:
    """Token counting never wakes a stopped GPU: it asks a running upstream or estimates locally."""
    ctx = await _auth(db, authorization, x_api_key, x_colab_account)
    payload = await _json_body(request)

    runtime: Optional[RuntimeInstance] = None
    if ctx.conversation is not None and ctx.conversation.active_runtime_id:
        candidate = await db.get(RuntimeInstance, ctx.conversation.active_runtime_id)
        if candidate is not None and candidate.status == "running":
            runtime = candidate
    result = await gateway_service.count_message_tokens(db, ctx.conversation, runtime, payload)
    return JSONResponse(content=result, headers=_account_headers(ctx))


# --------------------------------------------------------------------------------------
# Multimodal OpenAI-compatible pass-through: embeddings / rerank / audio / responses / ...
# --------------------------------------------------------------------------------------

# kind -> upstream paths tried in order (servers disagree on whether rerank/score live under /v1).
_PASSTHROUGH_PATHS: Dict[str, Sequence[str]] = {
    "completions": ("/v1/completions",),
    "responses": ("/v1/responses",),
    "embeddings": ("/v1/embeddings",),
    "rerank": ("/v1/rerank", "/rerank"),
    "score": ("/v1/score", "/score"),
    "moderations": ("/v1/moderations",),
    "audio/speech": ("/v1/audio/speech",),
    "audio/transcriptions": ("/v1/audio/transcriptions",),
    "audio/translations": ("/v1/audio/translations",),
    "images/generations": ("/v1/images/generations",),
    "images/edits": ("/v1/images/edits",),
    "images/variations": ("/v1/images/variations",),
    "videos": ("/v1/videos",),
}


def _mock_identity(account: ColabAccount, runtime: RuntimeInstance, model: str, text: str) -> str:
    return MockColabProvider.mock_chat_completion(
        account_name=account.name,
        account_email=account.email,
        runtime_session=runtime.session_name,
        model=model,
        messages=[{"role": "user", "content": text}],
        gpu_type=runtime.gpu_type,
    )


async def _mock_passthrough(
    kind: str,
    request: Request,
    ctx: GatewayAuthContext,
    runtime: RuntimeInstance,
    headers: Dict[str, str],
) -> Response:
    """Deterministic stand-ins so every multimodal route is demoable/testable without a GPU."""
    content_type = request.headers.get("content-type", "")
    payload: Dict[str, Any] = {}
    form_fields: Dict[str, Any] = {}
    upload_name, upload_size = "", 0
    if "application/json" in content_type:
        payload = await _json_body(request)
    elif "multipart/form-data" in content_type or "application/x-www-form-urlencoded" in content_type:
        form = await request.form()
        for key, value in form.multi_items():
            if hasattr(value, "filename"):
                data = await value.read()
                upload_name, upload_size = value.filename or key, len(data)
            else:
                form_fields[key] = value
        payload = dict(form_fields)

    label = (ctx.conversation.model_name if ctx.conversation else "") or ""
    model = str(payload.get("model") or label or "default")
    meta = {
        "x_colab_account": gateway_service.account_meta(ctx.account),
        "x_colab_runtime": gateway_service.runtime_meta(runtime),
    }

    if kind == "embeddings":
        return JSONResponse(content={**mock_embeddings(payload, model), **meta}, headers=headers)

    if kind == "rerank":
        return JSONResponse(content={**mock_rerank(payload, model), **meta}, headers=headers)

    if kind == "audio/speech":
        text = str(payload.get("input") or "")
        if not text:
            raise HTTPException(status_code=400, detail="Field 'input' is required")
        return Response(
            content=mock_wav(text),
            media_type="audio/wav",
            headers={**headers, "Content-Disposition": 'attachment; filename="speech.wav"'},
        )

    if kind in ("audio/transcriptions", "audio/translations"):
        if not upload_name:
            raise HTTPException(status_code=400, detail="Multipart field 'file' is required")
        text = _mock_identity(
            ctx.account, runtime, model, f"transcript of {upload_name} ({upload_size} bytes)"
        )
        if str(payload.get("response_format") or "json").lower() == "text":
            return Response(content=text, media_type="text/plain; charset=utf-8", headers=headers)
        return JSONResponse(content={"text": text, **meta}, headers=headers)

    if kind == "completions":
        prompt = payload.get("prompt")
        text = _mock_identity(ctx.account, runtime, model, str(prompt if prompt is not None else ""))
        prompt_tokens, completion_tokens = estimate_tokens(prompt), estimate_tokens(text)
        return JSONResponse(
            content={
                "id": f"cmpl-{uuid.uuid4().hex[:20]}",
                "object": "text_completion",
                "created": int(time.time()),
                "model": model,
                "choices": [{"index": 0, "text": text, "finish_reason": "stop", "logprobs": None}],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
                **meta,
            },
            headers=headers,
        )

    if kind == "responses":
        raw_input = payload.get("input")
        user_text = raw_input if isinstance(raw_input, str) else json.dumps(raw_input, ensure_ascii=False)
        text = _mock_identity(ctx.account, runtime, model, user_text or "")
        input_tokens, output_tokens = estimate_tokens(raw_input), estimate_tokens(text)
        return JSONResponse(
            content={
                "id": f"resp_{uuid.uuid4().hex[:24]}",
                "object": "response",
                "created_at": int(time.time()),
                "status": "completed",
                "model": model,
                "output": [
                    {
                        "type": "message",
                        "id": f"msg_{uuid.uuid4().hex[:24]}",
                        "status": "completed",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": text, "annotations": []}],
                    }
                ],
                "output_text": text,
                "usage": {
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "total_tokens": input_tokens + output_tokens,
                },
                **meta,
            },
            headers=headers,
        )

    if kind in ("images/generations", "images/edits", "images/variations"):
        return JSONResponse(
            content={
                "created": int(time.time()),
                "data": [
                    {
                        "b64_json": base64.b64encode(mock_png()).decode("ascii"),
                        "revised_prompt": str(payload.get("prompt") or ""),
                    }
                ],
                **meta,
            },
            headers=headers,
        )

    return JSONResponse(
        content={"mock_proxy": True, "route": kind, "model": model, **meta}, headers=headers
    )


async def _run_passthrough(
    kind: str,
    request: Request,
    ctx: GatewayAuthContext,
    db: AsyncSession,
    method: str = "POST",
) -> Response:
    runtime, auto_woke = await gateway_service.ensure_account_runtime(db, ctx)
    headers = _trace_headers(ctx.account.id, ctx.account.name, runtime.session_name, auto_woke)

    if gateway_service.is_mock() or not gateway_service.resolve_upstream_url(runtime):
        await orchestrator.touch_activity(db, runtime.id)
        return await _mock_passthrough(kind, request, ctx, runtime, headers)

    body = await request.body()
    try:
        return await gateway_service.passthrough(
            db,
            ctx.conversation,
            runtime,
            method=method,
            candidate_paths=_PASSTHROUGH_PATHS[kind],
            body=body,
            content_type=request.headers.get("content-type", ""),
            query=request.url.query,
            trace_headers=headers,
        )
    except UpstreamResponseError as exc:
        return _upstream_error_response(exc, headers)


def _register_passthrough(kind: str, summary: str) -> None:
    async def endpoint(
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_api_key: Optional[str] = Header(default=None, alias="x-api-key"),
        x_colab_account: Optional[str] = Header(default=None, alias="X-Colab-Account"),
        db: AsyncSession = Depends(get_db),
    ) -> Response:
        ctx = await _auth(db, authorization, x_api_key, x_colab_account)
        return await _run_passthrough(kind, request, ctx, db)

    endpoint.__name__ = "gateway_" + kind.replace("/", "_")
    router.add_api_route(
        f"/v1/{kind}", endpoint, methods=["POST"], summary=summary, response_model=None
    )


for _kind, _summary in (
    ("completions", "OpenAI legacy text completions (FIM / code infill)"),
    ("responses", "OpenAI Responses API"),
    ("embeddings", "Text / multimodal embeddings"),
    ("rerank", "Jina/Cohere-style document reranking"),
    ("score", "Cross-encoder similarity scoring"),
    ("moderations", "Content moderation / classification"),
    ("audio/speech", "Text-to-speech (returns audio bytes, optionally streamed)"),
    ("audio/transcriptions", "Speech-to-text (multipart upload)"),
    ("audio/translations", "Speech translation to English (multipart upload)"),
    ("images/edits", "Image editing / inpainting (multipart upload)"),
    ("images/variations", "Image variations (multipart upload)"),
):
    _register_passthrough(_kind, _summary)


# --------------------------------------------------------------------------------------
# Image generation: ComfyUI Studio queue, or native pass-through for other image servers
# --------------------------------------------------------------------------------------


async def _best_effort_wake(db: AsyncSession, ctx: GatewayAuthContext) -> Optional[RuntimeInstance]:
    """Try to have the conversation's ComfyUI machine running; never fail the request because of it
    (a queued snapshot task is still a valid outcome, e.g. while Drive authorization is pending)."""
    if ctx.conversation is None:
        return None
    try:
        runtime, _ = await gateway_service.ensure_conversation_runtime(db, ctx.conversation)
        return runtime
    except (HTTPException, KeyError, ValueError):
        return None


async def _asset_payload(
    request: Request,
    db: AsyncSession,
    asset: GalleryAsset,
    want_b64: bool,
) -> Dict[str, Any]:
    item: Dict[str, Any] = {
        "url": asset.remote_url or _signed_asset_url(request, asset.id),
        "asset_id": asset.id,
        "mime_type": asset.mime_type,
    }
    if want_b64:
        b64 = studio_service.read_asset_b64(asset)
        if not b64 and asset.remote_url:
            runtime = await db.get(RuntimeInstance, asset.runtime_id) if asset.runtime_id else None
            raw = await gateway_service.fetch_remote_bytes(asset.remote_url, runtime)
            b64 = base64.b64encode(raw).decode("ascii")
        item["b64_json"] = b64
    return item


@router.post("/v1/images/generations")
async def gateway_images_generations(
    request: Request,
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="x-api-key"),
    x_colab_account: Optional[str] = Header(default=None, alias="X-Colab-Account"),
    db: AsyncSession = Depends(get_db),
) -> Response:
    """OpenAI SDK compatible image generation.

    ComfyUI-bound keys run a Studio workflow (pick one with ``comfy.workflow_id``); keys bound to any
    other server (Xinference, LocalAI, sd.cpp...) are forwarded to its native /v1/images/generations.
    """
    ctx = await _auth(db, authorization, x_api_key, x_colab_account)
    if not _uses_studio(ctx):
        return await _run_passthrough("images/generations", request, ctx, db)

    payload = await _json_body(request)
    prompt = str(payload.get("prompt") or "").strip()
    if not prompt:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Field 'prompt' is required"
        )

    width, height = _parse_size(payload.get("size"), (1024, 1024))
    comfy_opts = payload.get("comfy") if isinstance(payload.get("comfy"), dict) else {}
    workflow_slug = str(
        comfy_opts.get("workflow_id")
        or comfy_opts.get("workflow_slug")
        or payload.get("workflow_id")
        or _DEFAULT_IMAGE_WORKFLOW
    )
    want_b64 = str(payload.get("response_format") or "url").lower() == "b64_json"

    runtime = await _best_effort_wake(db, ctx)
    try:
        req_model = StudioTaskCreateRequest(
            workflow_slug=workflow_slug,
            project_name=str(payload.get("project") or "OpenAI API"),
            account_id=ctx.account.id,
            runtime_id=runtime.id if runtime is not None and runtime.service_type == "comfyui" else None,
            title=prompt[:42],
            prompt=prompt,
            negative_prompt=str(comfy_opts.get("negative_prompt") or ""),
            width=width,
            height=height,
            steps=comfy_opts.get("steps"),
            cfg=comfy_opts.get("cfg"),
            shift=comfy_opts.get("shift"),
            sampler=comfy_opts.get("sampler"),
            scheduler=comfy_opts.get("scheduler"),
            seed=comfy_opts.get("seed"),
            frames=comfy_opts.get("frames"),
            auto_dispatch=True,
        )
        task = await studio_service.create_snapshot_task(db, req_model)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    # Real ComfyUI jobs take far longer than the dispatch call: block (bounded) until artifacts exist.
    wait_seconds = _opt_number(comfy_opts.get("wait_seconds"), float)
    if wait_seconds is None:
        wait_seconds = float(get_settings().gateway_image_wait_seconds)
    task = await studio_service.wait_for_task(db, task, timeout_seconds=wait_seconds)

    task_resp = await studio_service.to_task_response(db, task)
    data_items: List[Dict[str, Any]] = []
    for aid in task_resp.asset_ids:
        asset = await db.get(GalleryAsset, aid)
        if asset is None:
            continue
        item = await _asset_payload(request, db, asset, want_b64)
        item["revised_prompt"] = prompt
        data_items.append(item)

    return JSONResponse(
        content={
            "created": int(time.time()),
            "data": data_items,
            "x_colab_account": gateway_service.account_meta(ctx.account),
            "x_studio_task_id": task.id,
            "x_studio_status": task.status,
            "x_studio_error": task.error_message,
            "x_alignment_notes": task_resp.alignment_notes,
        },
        headers=_account_headers(ctx),
    )


@router.get("/v1/files/{asset_id}/content")
async def gateway_download_asset(
    asset_id: str,
    expires: int = Query(...),
    sig: str = Query(...),
    db: AsyncSession = Depends(get_db),
) -> Response:
    """Signed, time-limited download of a generated artifact (the ``url`` returned by media routes)."""
    if expires < int(time.time()) or not hmac.compare_digest(sig, _asset_signature(asset_id, expires)):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail="Download link is invalid or has expired"
        )
    asset = await db.get(GalleryAsset, asset_id)
    if asset is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Asset not found")
    return await _serve_asset(db, asset)


async def _serve_asset(db: AsyncSession, asset: GalleryAsset) -> Response:
    if asset.local_path and Path(asset.local_path).is_file():
        return FileResponse(
            path=asset.local_path,
            media_type=asset.mime_type or "application/octet-stream",
            filename=asset.filename,
        )
    if asset.remote_url:
        runtime = await db.get(RuntimeInstance, asset.runtime_id) if asset.runtime_id else None
        raw = await gateway_service.fetch_remote_bytes(asset.remote_url, runtime)
        return Response(
            content=raw,
            media_type=asset.mime_type or "application/octet-stream",
            headers={"Content-Disposition": f'inline; filename="{asset.filename}"'},
        )
    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Media file not found")


# --------------------------------------------------------------------------------------
# Video generation: OpenAI Videos API shape on top of the ComfyUI Studio queue
# --------------------------------------------------------------------------------------

_VIDEO_STATUS = {
    "queued": "queued",
    "running": "in_progress",
    "completed": "completed",
    "failed": "failed",
    "canceled": "failed",
}


def _task_id_from_video_id(video_id: str) -> str:
    return video_id[len("video_") :] if video_id.startswith("video_") else video_id


async def _video_object(db: AsyncSession, task: StudioTask) -> Dict[str, Any]:
    resp = await studio_service.to_task_response(db, task)
    snap = resp.params_snapshot
    width, height = snap.get("width"), snap.get("height")
    seconds = snap.get("actual_duration_sec")
    error = None
    if task.status in ("failed", "canceled"):
        error = {
            "code": "generation_canceled" if task.status == "canceled" else "generation_failed",
            "message": task.error_message or task.status,
        }
    return {
        "id": f"video_{task.id}",
        "object": "video",
        "model": task.workflow_slug,
        "status": _VIDEO_STATUS.get(task.status, task.status),
        "progress": int(task.progress_pct or 0),
        "created_at": int(task.created_at.timestamp()) if task.created_at else int(time.time()),
        "completed_at": int(task.completed_at.timestamp()) if task.completed_at else None,
        "expires_at": None,
        "prompt": task.prompt,
        "seconds": str(seconds) if seconds is not None else None,
        "size": f"{width}x{height}" if width and height else None,
        "error": error,
        "x_studio_task_id": task.id,
        "x_studio_status": task.status,
        "x_studio_note": task.error_message if task.status == "queued" else "",
        "x_asset_ids": resp.asset_ids,
        "x_alignment_notes": resp.alignment_notes,
    }


async def _load_video_task(db: AsyncSession, ctx: GatewayAuthContext, video_id: str) -> StudioTask:
    task = await db.get(StudioTask, _task_id_from_video_id(video_id))
    # Hide other accounts' jobs behind the same 404 as unknown ids.
    if task is None or (not ctx.is_admin and task.account_id != ctx.account.id):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Video not found")
    return task


async def _resolve_video_workflow(db: AsyncSession, requested: Sequence[Any]) -> StudioWorkflow:
    await studio_service.ensure_seeded(db)
    for candidate in [*requested, _DEFAULT_VIDEO_WORKFLOW]:
        slug = str(candidate or "").strip()
        if not slug:
            continue
        wf = (
            await db.execute(select(StudioWorkflow).where(StudioWorkflow.slug == slug))
        ).scalar_one_or_none()
        if wf is not None:
            return wf
    wf = (
        await db.execute(
            select(StudioWorkflow).where(StudioWorkflow.category == "video").order_by(StudioWorkflow.slug)
        )
    ).scalars().first()
    if wf is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="No video workflow is configured in Studio"
        )
    return wf


@router.post("/v1/videos")
async def gateway_videos_create(
    request: Request,
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="x-api-key"),
    x_colab_account: Optional[str] = Header(default=None, alias="X-Colab-Account"),
    db: AsyncSession = Depends(get_db),
) -> Response:
    """OpenAI Videos API: submit an asynchronous render job, then poll GET /v1/videos/{id}.

    ``model`` may name a Studio video workflow slug (e.g. ``wan22-t2v-14b``); unknown names fall back
    to the default video workflow. Accepts JSON or multipart (``input_reference`` image upload).
    """
    ctx = await _auth(db, authorization, x_api_key, x_colab_account)
    if not _uses_studio(ctx):
        return await _run_passthrough("videos", request, ctx, db)

    fields: Dict[str, Any] = {}
    reference_asset_ids: List[str] = []
    content_type = request.headers.get("content-type", "")
    if "multipart/form-data" in content_type or "application/x-www-form-urlencoded" in content_type:
        form = await request.form()
        for key, value in form.multi_items():
            if hasattr(value, "filename"):
                if key == "input_reference":
                    asset = await studio_service.save_uploaded_asset(
                        db,
                        filename=value.filename or "input_reference.png",
                        content=await value.read(),
                        content_type=value.content_type or "application/octet-stream",
                        prompt="input_reference",
                    )
                    reference_asset_ids.append(asset.id)
            else:
                fields[key] = value
    else:
        fields = await _json_body(request)

    prompt = str(fields.get("prompt") or "").strip()
    if not prompt:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Field 'prompt' is required"
        )
    comfy_opts = fields.get("comfy") if isinstance(fields.get("comfy"), dict) else {}
    wf = await _resolve_video_workflow(
        db, [comfy_opts.get("workflow_id"), fields.get("workflow_id"), fields.get("model")]
    )
    try:
        defaults = json.loads(wf.default_params_json or "{}")
    except ValueError:
        defaults = {}
    if not isinstance(defaults, dict):
        defaults = {}

    width, height = _parse_size(
        fields.get("size"), (int(defaults.get("width") or 1280), int(defaults.get("height") or 720))
    )
    fps = _opt_number(comfy_opts.get("fps"), int) or int(defaults.get("fps") or 24)
    frames = _opt_number(comfy_opts.get("frames"), int)
    seconds = _opt_number(fields.get("seconds"), float)
    if frames is None and seconds is not None and seconds > 0:
        frames = max(1, min(3600, int(round(seconds * fps)) + 1))

    runtime = await _best_effort_wake(db, ctx)
    try:
        req_model = StudioTaskCreateRequest(
            workflow_slug=wf.slug,
            project_name=str(fields.get("project") or "OpenAI Videos API"),
            account_id=ctx.account.id,
            runtime_id=runtime.id if runtime is not None and runtime.service_type == "comfyui" else None,
            title=prompt[:42],
            prompt=prompt,
            negative_prompt=str(comfy_opts.get("negative_prompt") or ""),
            width=width,
            height=height,
            frames=frames,
            fps=fps,
            steps=comfy_opts.get("steps"),
            cfg=comfy_opts.get("cfg"),
            seed=comfy_opts.get("seed"),
            reference_asset_ids=reference_asset_ids,
            auto_dispatch=True,
        )
        task = await studio_service.create_snapshot_task(db, req_model)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return JSONResponse(content=await _video_object(db, task), headers=_account_headers(ctx))


@router.get("/v1/videos")
async def gateway_videos_list(
    limit: int = Query(default=20, ge=1, le=100),
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="x-api-key"),
    x_colab_account: Optional[str] = Header(default=None, alias="X-Colab-Account"),
    db: AsyncSession = Depends(get_db),
) -> JSONResponse:
    ctx = await _auth(db, authorization, x_api_key, x_colab_account)
    await studio_service.ensure_seeded(db)
    video_slugs = (
        await db.execute(select(StudioWorkflow.slug).where(StudioWorkflow.category == "video"))
    ).scalars().all()
    tasks = (
        await db.execute(
            select(StudioTask)
            .where(StudioTask.account_id == ctx.account.id, StudioTask.workflow_slug.in_(video_slugs))
            .order_by(StudioTask.created_at.desc())
            .limit(limit)
        )
    ).scalars().all()
    data = [await _video_object(db, await studio_service.refresh_task(db, t)) for t in tasks]
    return JSONResponse(
        content={"object": "list", "data": data, "has_more": False}, headers=_account_headers(ctx)
    )


@router.get("/v1/videos/{video_id}")
async def gateway_videos_retrieve(
    video_id: str,
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="x-api-key"),
    x_colab_account: Optional[str] = Header(default=None, alias="X-Colab-Account"),
    db: AsyncSession = Depends(get_db),
) -> JSONResponse:
    ctx = await _auth(db, authorization, x_api_key, x_colab_account)
    task = await _load_video_task(db, ctx, video_id)
    task = await studio_service.refresh_task(db, task)
    return JSONResponse(content=await _video_object(db, task), headers=_account_headers(ctx))


@router.get("/v1/videos/{video_id}/content")
async def gateway_videos_content(
    video_id: str,
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="x-api-key"),
    x_colab_account: Optional[str] = Header(default=None, alias="X-Colab-Account"),
    db: AsyncSession = Depends(get_db),
) -> Response:
    ctx = await _auth(db, authorization, x_api_key, x_colab_account)
    task = await _load_video_task(db, ctx, video_id)
    task = await studio_service.refresh_task(db, task)
    if task.status != "completed":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Video is not ready yet (status={_VIDEO_STATUS.get(task.status, task.status)})",
        )
    assets = (
        await db.execute(select(GalleryAsset).where(GalleryAsset.task_id == task.id))
    ).scalars().all()
    if not assets:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Video has no output file")
    # Prefer the actual video over preview frames / audio side outputs.
    assets = sorted(assets, key=lambda a: 0 if a.kind == "video" else 1)
    return await _serve_asset(db, assets[0])


@router.delete("/v1/videos/{video_id}")
async def gateway_videos_delete(
    video_id: str,
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="x-api-key"),
    x_colab_account: Optional[str] = Header(default=None, alias="X-Colab-Account"),
    db: AsyncSession = Depends(get_db),
) -> JSONResponse:
    """Cancels a pending job. Finished artifacts stay in the Studio gallery (delete them there)."""
    ctx = await _auth(db, authorization, x_api_key, x_colab_account)
    task = await _load_video_task(db, ctx, video_id)
    if task.status in ("queued", "running"):
        task.status = "canceled"
        task.completed_at = utcnow()
        await db.commit()
    return JSONResponse(
        content={"id": f"video_{task.id}", "object": "video.deleted", "deleted": True},
        headers=_account_headers(ctx),
    )


# --------------------------------------------------------------------------------------
# Raw reverse proxy to a runtime (any path, streamed both ways)
# --------------------------------------------------------------------------------------


async def _proxy_to_runtime(
    session_name: str,
    path: str,
    request: Request,
    authorization: Optional[str],
    x_api_key: Optional[str],
    token_query: Optional[str],
    db: AsyncSession,
) -> Response:
    effective_auth = authorization
    if not effective_auth and not x_api_key and token_query:
        effective_auth = f"Bearer {token_query}"

    ctx = await gateway_service.resolve_gateway_auth(
        db=db,
        authorization=effective_auth,
        x_api_key=x_api_key,
    )

    rt_res = await db.execute(
        select(RuntimeInstance).where(RuntimeInstance.session_name == session_name)
    )
    runtime = rt_res.scalar_one_or_none()
    if runtime is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Runtime session not found: {session_name}",
        )

    if not ctx.is_admin and runtime.account_id != ctx.account.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="API key is not authorized for this runtime's Colab account",
        )

    if runtime.status != "running":
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Runtime '{session_name}' is not running (status={runtime.status})",
        )

    await orchestrator.touch_activity(db, runtime.id)
    account = await db.get(ColabAccount, runtime.account_id)
    account_name = account.name if account else ""

    if get_settings().colab_provider.strip().lower() == "mock":
        return JSONResponse(
            content={
                "mock_proxy": True,
                "method": request.method,
                "session_name": runtime.session_name,
                "path": f"/{path.lstrip('/')}",
                "service_type": runtime.service_type,
                "remote_port": runtime.remote_port,
                "account_id": runtime.account_id,
                "account_name": account_name,
            },
            headers={
                "X-Colab-Account": account_name,
                "X-Colab-Runtime": runtime.session_name,
            },
        )

    upstream_base = gateway_service.resolve_upstream_url(runtime)
    if not upstream_base:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Runtime has no reachable upstream URL",
        )

    target_url = f"{upstream_base}/{path.lstrip('/')}"
    # The gateway credential must never leak to the upstream via the query string.
    forwarded_query = "&".join(
        part for part in request.url.query.split("&") if part and not part.startswith("token=")
    )
    if forwarded_query:
        target_url = f"{target_url}?{forwarded_query}"

    fwd_headers = {
        k: v
        for k, v in request.headers.items()
        if k.lower() not in _HOP_BY_HOP_HEADERS and k.lower() not in ("authorization", "x-api-key")
    }
    fwd_headers["Accept-Encoding"] = "identity"
    if runtime.service_api_key:
        fwd_headers["Authorization"] = f"Bearer {runtime.service_api_key}"

    body = await request.body()
    client = httpx.AsyncClient(
        timeout=httpx.Timeout(
            connect=15.0,
            read=float(max(30, get_settings().gateway_upstream_timeout_seconds)),
            write=120.0,
            pool=15.0,
        ),
        follow_redirects=False,
    )
    try:
        upstream_req = client.build_request(
            method=request.method, url=target_url, headers=fwd_headers, content=body
        )
        upstream_resp = await client.send(upstream_req, stream=True)
    except httpx.HTTPError as exc:
        await client.aclose()
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Upstream proxy error: {exc}",
        ) from exc

    resp_headers = {
        k: v
        for k, v in upstream_resp.headers.items()
        if k.lower() not in _HOP_BY_HOP_HEADERS and k.lower() != "content-encoding"
    }
    resp_headers["X-Colab-Account"] = account_name
    resp_headers["X-Colab-Runtime"] = runtime.session_name

    async def body_iter():
        try:
            async for chunk in upstream_resp.aiter_raw():
                if chunk:
                    yield chunk
        finally:
            await upstream_resp.aclose()
            await client.aclose()

    return StreamingResponse(
        body_iter(),
        status_code=upstream_resp.status_code,
        headers=resp_headers,
        media_type=upstream_resp.headers.get("content-type"),
    )


@router.api_route(
    "/proxy/{session_name}",
    methods=["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"],
)
async def proxy_runtime_root(
    session_name: str,
    request: Request,
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="x-api-key"),
    token: Optional[str] = Query(default=None),
    db: AsyncSession = Depends(get_db),
) -> Response:
    return await _proxy_to_runtime(
        session_name=session_name,
        path="",
        request=request,
        authorization=authorization,
        x_api_key=x_api_key,
        token_query=token,
        db=db,
    )


@router.api_route(
    "/proxy/{session_name}/{path:path}",
    methods=["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"],
)
async def proxy_runtime_path(
    session_name: str,
    path: str,
    request: Request,
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="x-api-key"),
    token: Optional[str] = Query(default=None),
    db: AsyncSession = Depends(get_db),
) -> Response:
    return await _proxy_to_runtime(
        session_name=session_name,
        path=path,
        request=request,
        authorization=authorization,
        x_api_key=x_api_key,
        token_query=token,
        db=db,
    )


# --------------------------------------------------------------------------------------
# Root alias: every /gateway/v1/* route is also served at /v1/*
# --------------------------------------------------------------------------------------

v1_router = APIRouter(tags=["gateway"])
for _route in list(router.routes):
    _path = getattr(_route, "path", "")
    if _path.startswith("/gateway/v1/") or _path == "/gateway/v1":
        v1_router.add_api_route(
            _path[len("/gateway"):],
            _route.endpoint,
            methods=sorted(_route.methods or {"GET"}),
            response_model=None,
            name=f"{_route.name}_root",
        )
