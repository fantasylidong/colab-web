from __future__ import annotations

import asyncio
from typing import Dict, List, Optional

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from ..db import get_db, get_session_factory
from ..deps import get_current_admin
from ..models import AdminUser, ColabAccount, Conversation, RuntimeInstance
from ..schemas import (
    DriveAuthCodeRequest,
    RuntimeLaunchRequest,
    RuntimeLogsResponse,
    RuntimeMetricsResponse,
    RuntimeResponse,
)
from ..security import decode_access_token
from ..services.orchestrator import orchestrator

router = APIRouter(prefix="/api/runtimes", tags=["runtimes"])


def _to_runtime_response(
    runtime: RuntimeInstance,
    account_name: str = "",
) -> RuntimeResponse:
    return RuntimeResponse(
        id=runtime.id,
        session_name=runtime.session_name,
        account_id=runtime.account_id,
        account_name=account_name,
        notebook_id=runtime.notebook_id,
        preset_id=runtime.preset_id,
        conversation_id=runtime.conversation_id,
        gpu_type=runtime.gpu_type,
        high_mem=runtime.high_mem,
        mount_drive=runtime.mount_drive,
        drive_account_id=runtime.drive_account_id,
        gpu_strategy=runtime.gpu_strategy,
        min_vram_gb=runtime.min_vram_gb,
        status=runtime.status,
        service_type=runtime.service_type,
        remote_port=runtime.remote_port,
        local_upstream_url=runtime.local_upstream_url,
        public_url=runtime.public_url,
        cf_hostname=runtime.cf_hostname,
        cf_mode=runtime.cf_mode,
        service_api_key=runtime.service_api_key,
        drive_auth_url=runtime.drive_auth_url,
        error_message=runtime.error_message,
        idle_timeout_minutes=runtime.idle_timeout_minutes,
        cu_rate_per_hour=runtime.cu_rate_per_hour,
        estimated_cu_consumed=runtime.estimated_cu_consumed,
        started_at=runtime.started_at,
        last_activity_at=runtime.last_activity_at,
        stopped_at=runtime.stopped_at,
        created_at=runtime.created_at,
    )


async def _load_account_names(
    db: AsyncSession, account_ids: List[str]
) -> Dict[str, str]:
    if not account_ids:
        return {}
    result = await db.execute(
        select(ColabAccount.id, ColabAccount.name).where(
            ColabAccount.id.in_(set(account_ids))
        )
    )
    return {row[0]: row[1] for row in result.all()}


@router.get("", response_model=List[RuntimeResponse])
async def list_runtimes(
    account_id: Optional[str] = Query(default=None),
    runtime_status: Optional[str] = Query(default=None, alias="status"),
    _admin: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> List[RuntimeResponse]:
    stmt = select(RuntimeInstance).order_by(RuntimeInstance.created_at.desc())
    if account_id:
        stmt = stmt.where(RuntimeInstance.account_id == account_id)
    if runtime_status:
        stmt = stmt.where(RuntimeInstance.status == runtime_status)
    result = await db.execute(stmt)
    runtimes = list(result.scalars().all())
    acc_map = await _load_account_names(db, [rt.account_id for rt in runtimes])
    return [_to_runtime_response(rt, acc_map.get(rt.account_id, "")) for rt in runtimes]


@router.post("/launch", response_model=RuntimeResponse, status_code=status.HTTP_201_CREATED)
async def launch_runtime(
    req: RuntimeLaunchRequest,
    _admin: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> RuntimeResponse:
    try:
        runtime = await orchestrator.launch_runtime(db, req)
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc

    account = await db.get(ColabAccount, runtime.account_id)
    return _to_runtime_response(runtime, account.name if account else "")


@router.get("/{runtime_id}", response_model=RuntimeResponse)
async def get_runtime(
    runtime_id: str,
    _admin: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> RuntimeResponse:
    runtime = await db.get(RuntimeInstance, runtime_id)
    if runtime is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Runtime not found: {runtime_id}",
        )
    account = await db.get(ColabAccount, runtime.account_id)
    return _to_runtime_response(runtime, account.name if account else "")


@router.post("/{runtime_id}/stop", response_model=RuntimeResponse)
async def stop_runtime(
    runtime_id: str,
    _admin: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> RuntimeResponse:
    try:
        runtime = await orchestrator.stop_runtime(db, runtime_id)
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
        ) from exc
    account = await db.get(ColabAccount, runtime.account_id)
    return _to_runtime_response(runtime, account.name if account else "")


@router.post("/{runtime_id}/cancel-queue", response_model=RuntimeResponse)
async def cancel_runtime_gpu_queue(
    runtime_id: str,
    _admin: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> RuntimeResponse:
    try:
        runtime = await orchestrator.cancel_gpu_queue(db, runtime_id)
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
        ) from exc
    account = await db.get(ColabAccount, runtime.account_id)
    return _to_runtime_response(runtime, account.name if account else "")


@router.delete("/{runtime_id}")
async def delete_runtime(
    runtime_id: str,
    _admin: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, object]:
    runtime = await db.get(RuntimeInstance, runtime_id)
    if runtime is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Runtime not found: {runtime_id}",
        )

    if runtime.status not in ("stopped", "error"):
        await orchestrator.stop_runtime(db, runtime_id, reason="Deleted by user")
        runtime = await db.get(RuntimeInstance, runtime_id)

    await db.execute(
        update(Conversation)
        .where(Conversation.active_runtime_id == runtime_id)
        .values(active_runtime_id=None)
    )
    if runtime is not None:
        await db.delete(runtime)
    await db.commit()
    return {"ok": True, "id": runtime_id}


@router.post("/{runtime_id}/drivemount-code", response_model=RuntimeResponse)
async def submit_drivemount_code(
    runtime_id: str,
    req: DriveAuthCodeRequest,
    _admin: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> RuntimeResponse:
    try:
        runtime = await orchestrator.submit_drive_code(db, runtime_id, req.code)
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail=str(exc)
        ) from exc
    account = await db.get(ColabAccount, runtime.account_id)
    return _to_runtime_response(runtime, account.name if account else "")


@router.get("/{runtime_id}/logs", response_model=RuntimeLogsResponse)
async def get_runtime_logs(
    runtime_id: str,
    _admin: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> RuntimeLogsResponse:
    runtime = await db.get(RuntimeInstance, runtime_id)
    if runtime is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Runtime not found: {runtime_id}",
        )
    return RuntimeLogsResponse(
        runtime_id=runtime.id,
        status=runtime.status,
        drive_auth_url=runtime.drive_auth_url,
        lines=orchestrator.get_logs(runtime.id),
    )


@router.websocket("/{runtime_id}/logs/ws")
async def stream_runtime_logs_ws(
    websocket: WebSocket,
    runtime_id: str,
    token: Optional[str] = Query(default=None),
) -> None:
    raw_token = token
    if not raw_token:
        auth_header = websocket.headers.get("authorization", "")
        if auth_header.lower().startswith("bearer "):
            raw_token = auth_header[7:].strip()

    if not raw_token:
        await websocket.close(code=4401)
        return

    try:
        payload = decode_access_token(raw_token)
        username = payload.get("sub")
        if not username:
            raise ValueError("Missing subject")
    except Exception:
        await websocket.close(code=4401)
        return

    session_factory = get_session_factory()
    async with session_factory() as db:
        admin_res = await db.execute(
            select(AdminUser).where(
                AdminUser.username == username,
                AdminUser.is_active == True,  # noqa: E712
            )
        )
        if admin_res.scalar_one_or_none() is None:
            await websocket.close(code=4401)
            return

        rt = await db.get(RuntimeInstance, runtime_id)
        if rt is None:
            await websocket.close(code=4404)
            return
        initial_status = rt.status
        initial_drive_url = rt.drive_auth_url

    await websocket.accept()
    queue = orchestrator.subscribe(runtime_id)
    try:
        await websocket.send_json(
            {
                "type": "snapshot",
                "runtime_id": runtime_id,
                "status": initial_status,
                "drive_auth_url": initial_drive_url,
                "lines": orchestrator.get_logs(runtime_id),
            }
        )
        while True:
            try:
                event = await asyncio.wait_for(queue.get(), timeout=20.0)
                await websocket.send_json(event)
            except asyncio.TimeoutError:
                await websocket.send_json({"type": "ping"})
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
    finally:
        orchestrator.unsubscribe(runtime_id, queue)


@router.get("/{runtime_id}/metrics", response_model=RuntimeMetricsResponse)
async def get_runtime_metrics(
    runtime_id: str,
    _admin: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> RuntimeMetricsResponse:
    try:
        return await orchestrator.probe_metrics(db, runtime_id)
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
        ) from exc
