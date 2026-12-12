from __future__ import annotations

import json
from typing import Any, Dict, List

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ..db import get_db
from ..deps import ALL_AGENT_SCOPES, AgentAuthContext, get_current_admin, require_agent_scope
from ..models import AdminUser, AgentApiKey, RuntimeInstance
from ..schemas import (
    AgentApiKeyCreateRequest,
    AgentApiKeyResponse,
    AgentApiKeyRevealResponse,
    ComfyJobResultResponse,
    ComfyQueueStatusResponse,
    ComfyQueueWorkflowRequest,
    ComfyQueueWorkflowResponse,
    ComfyWorkflowInfo,
    RuntimeEventItem,
    RuntimeExecActionRequest,
    RuntimeExecCellsRequest,
    RuntimeExecCodeRequest,
    RuntimeExecResponse,
)
from ..security import decrypt_secret, encrypt_secret, generate_agent_api_key
from ..services.comfyui_service import comfyui_service
from ..services.orchestrator import orchestrator

router = APIRouter(prefix="/api/agent", tags=["agent"])


def _parse_scopes(raw: str) -> List[str]:
    try:
        parsed = json.loads(raw or "[]")
        if isinstance(parsed, list):
            return [str(s) for s in parsed if str(s) in ALL_AGENT_SCOPES]
    except json.JSONDecodeError:
        pass
    return sorted(ALL_AGENT_SCOPES)


def _to_agent_key_response(
    akey: AgentApiKey, plain_key: str | None = None
) -> AgentApiKeyResponse:
    return AgentApiKeyResponse(
        id=akey.id,
        name=akey.name,
        key_prefix=akey.key_prefix,
        scopes=_parse_scopes(akey.scopes_json),
        is_active=akey.is_active,
        last_used_at=akey.last_used_at,
        created_at=akey.created_at,
        plain_key=plain_key,
        can_reveal=bool(akey.encrypted_key),
    )


# ---------- Agent Control Keys (Admin-managed) ----------


@router.get("/keys", response_model=List[AgentApiKeyResponse])
async def list_agent_keys(
    _admin: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> List[AgentApiKeyResponse]:
    res = await db.execute(select(AgentApiKey).order_by(AgentApiKey.created_at.desc()))
    return [_to_agent_key_response(k) for k in res.scalars().all()]


@router.post("/keys", response_model=AgentApiKeyResponse, status_code=status.HTTP_201_CREATED)
async def create_agent_key(
    req: AgentApiKeyCreateRequest,
    _admin: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> AgentApiKeyResponse:
    name = req.name.strip()
    dup = (
        await db.execute(select(AgentApiKey).where(AgentApiKey.name == name))
    ).scalar_one_or_none()
    if dup is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"已存在同名 Agent 控制密钥「{name}」",
        )

    valid_scopes = [s for s in req.scopes if s in ALL_AGENT_SCOPES] or sorted(ALL_AGENT_SCOPES)
    plain_key, prefix, key_hash = generate_agent_api_key()
    akey = AgentApiKey(
        name=name,
        key_prefix=prefix,
        key_hash=key_hash,
        encrypted_key=encrypt_secret(plain_key),
        scopes_json=json.dumps(valid_scopes),
        is_active=True,
    )
    db.add(akey)
    await db.commit()
    await db.refresh(akey)
    return _to_agent_key_response(akey, plain_key=plain_key)


@router.post("/keys/{key_id}/reveal", response_model=AgentApiKeyRevealResponse)
async def reveal_agent_key(
    key_id: str,
    _admin: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> AgentApiKeyRevealResponse:
    akey = await db.get(AgentApiKey, key_id)
    if akey is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Agent key not found")
    plain = decrypt_secret(akey.encrypted_key)
    return AgentApiKeyRevealResponse(id=akey.id, name=akey.name, plain_key=plain)


@router.delete("/keys/{key_id}")
async def delete_agent_key(
    key_id: str,
    _admin: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    akey = await db.get(AgentApiKey, key_id)
    if akey is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Agent key not found")
    await db.delete(akey)
    await db.commit()
    return {"deleted": True, "id": key_id}


# ---------- Remote Execution & Structured Events ----------


@router.post("/runtimes/{runtime_id}/exec-code", response_model=RuntimeExecResponse)
async def exec_code_on_runtime(
    runtime_id: str,
    req: RuntimeExecCodeRequest,
    _ctx: AgentAuthContext = Depends(require_agent_scope("exec")),
    db: AsyncSession = Depends(get_db),
) -> RuntimeExecResponse:
    try:
        return await orchestrator.exec_code_on_runtime(db, runtime_id, req.code)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post("/runtimes/{runtime_id}/exec-action", response_model=RuntimeExecResponse)
async def exec_action_on_runtime(
    runtime_id: str,
    req: RuntimeExecActionRequest,
    _ctx: AgentAuthContext = Depends(require_agent_scope("control")),
    db: AsyncSession = Depends(get_db),
) -> RuntimeExecResponse:
    try:
        return await orchestrator.exec_action_on_runtime(
            db,
            runtime_id,
            action_name=req.action,
            params=req.params,
            env_secrets=req.env_secrets,
        )
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post("/runtimes/{runtime_id}/exec-cells", response_model=RuntimeExecResponse)
async def exec_cells_on_runtime(
    runtime_id: str,
    req: RuntimeExecCellsRequest,
    _ctx: AgentAuthContext = Depends(require_agent_scope("exec")),
    db: AsyncSession = Depends(get_db),
) -> RuntimeExecResponse:
    try:
        return await orchestrator.exec_cells_on_runtime(
            db,
            runtime_id,
            cells=req.cells,
            params=req.params,
            env_secrets=req.env_secrets,
        )
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.get("/runtimes/{runtime_id}/events", response_model=List[RuntimeEventItem])
async def list_runtime_events(
    runtime_id: str,
    _ctx: AgentAuthContext = Depends(require_agent_scope("read")),
) -> List[RuntimeEventItem]:
    return orchestrator.get_events(runtime_id)


@router.get("/runtimes/{runtime_id}/milestones")
async def stream_runtime_milestones(
    runtime_id: str,
    _ctx: AgentAuthContext = Depends(require_agent_scope("read")),
    db: AsyncSession = Depends(get_db),
) -> StreamingResponse:
    if await db.get(RuntimeInstance, runtime_id) is None:
        raise HTTPException(status_code=404, detail="Runtime not found")
    await db.close()  # do not hold the auth/lookup transaction open during a long queue

    async def events():
        yield ": connected\n\n"
        async for item in orchestrator.watch_milestones(runtime_id):
            if item is None:
                yield ": keepalive\n\n"
            else:
                yield f"event: {item['event']}\ndata: {json.dumps(item)}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream", headers={
        "Cache-Control": "no-cache", "X-Accel-Buffering": "no",
    })


# ---------- ComfyUI Workflow Control Bridge ----------


@router.get("/runtimes/{runtime_id}/comfyui/workflows", response_model=List[ComfyWorkflowInfo])
async def list_comfyui_workflows(
    runtime_id: str,
    _ctx: AgentAuthContext = Depends(require_agent_scope("comfyui")),
    db: AsyncSession = Depends(get_db),
) -> List[ComfyWorkflowInfo]:
    try:
        return await comfyui_service.list_workflows(db, runtime_id)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.get("/runtimes/{runtime_id}/comfyui/queue", response_model=ComfyQueueStatusResponse)
async def get_comfyui_queue(
    runtime_id: str,
    _ctx: AgentAuthContext = Depends(require_agent_scope("comfyui")),
    db: AsyncSession = Depends(get_db),
) -> ComfyQueueStatusResponse:
    try:
        return await comfyui_service.get_queue_status(db, runtime_id)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post("/runtimes/{runtime_id}/comfyui/queue", response_model=ComfyQueueWorkflowResponse)
async def queue_comfyui_workflow(
    runtime_id: str,
    req: ComfyQueueWorkflowRequest,
    _ctx: AgentAuthContext = Depends(require_agent_scope("comfyui")),
    db: AsyncSession = Depends(get_db),
) -> ComfyQueueWorkflowResponse:
    try:
        return await comfyui_service.queue_workflow(db, runtime_id, req)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc


@router.get(
    "/runtimes/{runtime_id}/comfyui/history/{prompt_id}",
    response_model=ComfyJobResultResponse,
)
async def get_comfyui_job_result(
    runtime_id: str,
    prompt_id: str,
    wait_seconds: float = Query(default=0.0, ge=0.0, le=120.0),
    _ctx: AgentAuthContext = Depends(require_agent_scope("comfyui")),
    db: AsyncSession = Depends(get_db),
) -> ComfyJobResultResponse:
    try:
        return await comfyui_service.get_job_result(
            db, runtime_id, prompt_id, wait_seconds=wait_seconds
        )
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc


@router.post("/runtimes/{runtime_id}/comfyui/interrupt")
async def interrupt_comfyui(
    runtime_id: str,
    _ctx: AgentAuthContext = Depends(require_agent_scope("comfyui")),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    try:
        return await comfyui_service.interrupt(db, runtime_id)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc
