from __future__ import annotations

from typing import Any, Dict, List

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ..db import get_db
from ..deps import get_current_admin
from ..models import AdminUser, TunnelRecord
from ..schemas import (
    CloudflareConfigResponse,
    CloudflareConfigUpdateRequest,
    CloudflareTestResponse,
    TunnelCreateRequest,
    TunnelRecordResponse,
)
from ..services.cloudflare_service import cloudflare_service

router = APIRouter(prefix="/api/cloudflare", tags=["cloudflare"])


@router.get("/config", response_model=CloudflareConfigResponse)
async def get_cloudflare_config(
    _: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> CloudflareConfigResponse:
    cfg = await cloudflare_service.get_or_init_config(db)
    return cloudflare_service.to_config_response(cfg)


@router.put("/config", response_model=CloudflareConfigResponse)
async def update_cloudflare_config(
    req: CloudflareConfigUpdateRequest,
    _: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> CloudflareConfigResponse:
    cfg = await cloudflare_service.update_config(db, req)
    return cloudflare_service.to_config_response(cfg)


@router.post("/test", response_model=CloudflareTestResponse)
async def test_cloudflare_connection(
    _: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> CloudflareTestResponse:
    return await cloudflare_service.test_connection(db)


@router.get("/tunnels", response_model=List[TunnelRecordResponse])
async def list_tunnels(
    _: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> List[TunnelRecordResponse]:
    res = await db.execute(select(TunnelRecord).order_by(TunnelRecord.created_at.desc()))
    return [TunnelRecordResponse.model_validate(record) for record in res.scalars().all()]


@router.post("/tunnels", response_model=TunnelRecordResponse)
async def create_tunnel(
    req: TunnelCreateRequest,
    _: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> TunnelRecordResponse:
    try:
        provisioned = await cloudflare_service.provision_runtime_ingress(
            db=db,
            runtime_id=None,
            subdomain=req.subdomain,
            service_url=req.service_url,
            mode=req.mode,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc

    if not provisioned:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cloudflare is disabled or incomplete; configure API token, account_id, zone_id, and base_domain first",
        )

    res = await db.execute(select(TunnelRecord).where(TunnelRecord.id == provisioned["record_id"]))
    record = res.scalar_one()
    response = TunnelRecordResponse.model_validate(record)
    response.tunnel_token = provisioned.get("tunnel_token")
    return response


@router.delete("/tunnels/{record_id}")
async def delete_tunnel(
    record_id: str,
    _: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    try:
        await cloudflare_service.delete_tunnel_record(db, record_id)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return {"ok": True, "deleted_id": record_id}
