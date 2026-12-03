from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import httpx
from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, Response, status
from fastapi.responses import JSONResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ..config import get_settings
from ..db import get_db
from ..models import ColabAccount, GalleryAsset, RuntimeInstance
from ..schemas import StudioTaskCreateRequest
from ..services.gateway_service import gateway_service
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


@router.get("/v1/models")
async def gateway_list_models(
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="x-api-key"),
    x_colab_account: Optional[str] = Header(default=None, alias="X-Colab-Account"),
    db: AsyncSession = Depends(get_db),
) -> JSONResponse:
    ctx = await gateway_service.resolve_gateway_auth(
        db=db,
        authorization=authorization,
        x_api_key=x_api_key,
        x_colab_account=x_colab_account,
    )

    model_ids: List[str] = []
    if ctx.conversation is not None:
        if ctx.conversation.model_name:
            model_ids.append(ctx.conversation.model_name)
        if ctx.conversation.notebook_id and ctx.conversation.notebook_id not in model_ids:
            model_ids.append(ctx.conversation.notebook_id)
    if not model_ids:
        model_ids.append("default")

    created_ts = int(time.time())
    data = [
        {
            "id": mid,
            "object": "model",
            "created": created_ts,
            "owned_by": f"colab-account:{ctx.account.name}",
            "x_colab_account": {
                "id": ctx.account.id,
                "name": ctx.account.name,
                "email": ctx.account.email,
            },
            "x_colab_conversation_id": ctx.conversation.id if ctx.conversation else None,
        }
        for mid in model_ids
    ]

    return JSONResponse(
        content={
            "object": "list",
            "data": data,
            "x_colab_account": {
                "id": ctx.account.id,
                "name": ctx.account.name,
                "email": ctx.account.email,
            },
        },
        headers={
            "X-Colab-Account": ctx.account.name,
            "X-Colab-Account-Id": ctx.account.id,
        },
    )


@router.post("/v1/chat/completions")
async def gateway_chat_completions(
    request: Request,
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="x-api-key"),
    x_colab_account: Optional[str] = Header(default=None, alias="X-Colab-Account"),
    db: AsyncSession = Depends(get_db),
) -> JSONResponse:
    ctx = await gateway_service.resolve_gateway_auth(
        db=db,
        authorization=authorization,
        x_api_key=x_api_key,
        x_colab_account=x_colab_account,
    )
    try:
        payload: Dict[str, Any] = await request.json()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Request body must be valid JSON",
        ) from exc

    runtime, auto_woke = await gateway_service.ensure_account_runtime(db, ctx)
    result = await gateway_service.forward_chat_completion(
        db=db,
        conversation=ctx.conversation,
        runtime=runtime,
        payload=payload,
    )
    return JSONResponse(
        content=result,
        headers=_trace_headers(
            account_id=ctx.account.id,
            account_name=ctx.account.name,
            session_name=runtime.session_name,
            auto_woke=auto_woke,
        ),
    )


@router.post("/v1/messages")
async def gateway_anthropic_messages(
    request: Request,
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="x-api-key"),
    x_colab_account: Optional[str] = Header(default=None, alias="X-Colab-Account"),
    db: AsyncSession = Depends(get_db),
) -> JSONResponse:
    ctx = await gateway_service.resolve_gateway_auth(
        db=db,
        authorization=authorization,
        x_api_key=x_api_key,
        x_colab_account=x_colab_account,
    )
    try:
        payload: Dict[str, Any] = await request.json()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Request body must be valid JSON",
        ) from exc

    runtime, auto_woke = await gateway_service.ensure_account_runtime(db, ctx)
    result = await gateway_service.forward_anthropic_messages(
        db=db,
        conversation=ctx.conversation,
        runtime=runtime,
        payload=payload,
    )
    return JSONResponse(
        content=result,
        headers=_trace_headers(
            account_id=ctx.account.id,
            account_name=ctx.account.name,
            session_name=runtime.session_name,
            auto_woke=auto_woke,
        ),
    )


@router.post("/v1/images/generations")
async def gateway_images_generations(
    request: Request,
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="x-api-key"),
    x_colab_account: Optional[str] = Header(default=None, alias="X-Colab-Account"),
    db: AsyncSession = Depends(get_db),
) -> JSONResponse:
    """OpenAI SDK compatible image/video generation endpoint routed to bound Colab account & Studio workflow."""
    ctx = await gateway_service.resolve_gateway_auth(
        db=db,
        authorization=authorization,
        x_api_key=x_api_key,
        x_colab_account=x_colab_account,
    )
    try:
        payload: Dict[str, Any] = await request.json()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Request body must be valid JSON",
        ) from exc

    prompt = str(payload.get("prompt") or "").strip()
    if not prompt:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Field 'prompt' is required"
        )

    size_str = str(payload.get("size") or "1024x1024")
    width, height = 1024, 1024
    if "x" in size_str.lower():
        parts = size_str.lower().split("x", 1)
        try:
            width, height = int(parts[0]), int(parts[1])
        except ValueError:
            pass

    comfy_opts = payload.get("comfy") if isinstance(payload.get("comfy"), dict) else {}
    workflow_slug = str(
        comfy_opts.get("workflow_id")
        or comfy_opts.get("workflow_slug")
        or payload.get("workflow_id")
        or "moss-image-sft"
    )
    project_name = str(payload.get("project") or "OpenAI API")
    response_format = str(payload.get("response_format") or "url").lower()

    req_model = StudioTaskCreateRequest(
        workflow_slug=workflow_slug,
        project_name=project_name,
        account_id=ctx.account.id,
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
    try:
        task = await studio_service.create_snapshot_task(db, req_model)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    task_resp = await studio_service.to_task_response(db, task)
    data_items: List[Dict[str, Any]] = []
    for aid in task_resp.asset_ids:
        asset = await db.get(GalleryAsset, aid)
        if asset is None:
            continue
        item: Dict[str, Any] = {
            "revised_prompt": prompt,
            "url": asset.remote_url or f"/api/studio/gallery/{asset.id}/media",
            "asset_id": asset.id,
        }
        if response_format == "b64_json":
            item["b64_json"] = studio_service.read_asset_b64(asset)
        data_items.append(item)

    return JSONResponse(
        content={
            "created": int(time.time()),
            "data": data_items,
            "x_colab_account": {
                "id": ctx.account.id,
                "name": ctx.account.name,
                "email": ctx.account.email,
            },
            "x_studio_task_id": task.id,
            "x_studio_status": task.status,
            "x_alignment_notes": task_resp.alignment_notes,
        },
        headers={
            "X-Colab-Account": ctx.account.name,
            "X-Colab-Account-Id": ctx.account.id,
        },
    )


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
    if request.url.query:
        target_url = f"{target_url}?{request.url.query}"

    fwd_headers = {
        k: v
        for k, v in request.headers.items()
        if k.lower() not in _HOP_BY_HOP_HEADERS
    }
    if runtime.service_api_key:
        fwd_headers["Authorization"] = f"Bearer {runtime.service_api_key}"

    body = await request.body()
    try:
        async with httpx.AsyncClient(timeout=120.0, follow_redirects=False) as client:
            upstream_resp = await client.request(
                method=request.method,
                url=target_url,
                headers=fwd_headers,
                content=body,
            )
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Upstream proxy error: {exc}",
        ) from exc

    resp_headers = {
        k: v
        for k, v in upstream_resp.headers.items()
        if k.lower() not in _HOP_BY_HOP_HEADERS
    }
    resp_headers["X-Colab-Account"] = account_name
    resp_headers["X-Colab-Runtime"] = runtime.session_name

    return Response(
        content=upstream_resp.content,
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
