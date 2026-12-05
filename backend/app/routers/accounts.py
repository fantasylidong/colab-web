from __future__ import annotations

import json
from typing import Any, Dict, List

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from ..db import get_db
from ..deps import get_current_admin
from ..models import AdminUser, ColabAccount, Conversation, RuntimeInstance, utcnow
from ..schemas import (
    AccountImportADCRequest,
    AccountResponse,
    AccountUpdateRequest,
    AccountUsageResponse,
    OAuthCompleteRequest,
    OAuthStartRequest,
    OAuthStartResponse,
)
from ..security import encrypt_secret
from ..services.colab_provider import ColabUsageError, get_colab_provider
from ..services.oauth_service import oauth_service

router = APIRouter(prefix="/api/accounts", tags=["accounts"])

ACTIVE_RUNTIME_STATUSES = (
    "provisioning",
    "waiting_drive_auth",
    "launching_notebook",
    "running",
)


def _build_account_response(account: ColabAccount, active_runtime_count: int = 0) -> AccountResponse:
    return AccountResponse(
        id=account.id,
        name=account.name,
        email=account.email,
        tier=account.tier,
        status=account.status,
        auth_mode=account.auth_mode,
        monthly_cu_budget=account.monthly_cu_budget,
        estimated_cu_used=account.estimated_cu_used,
        notes=account.notes,
        active_runtime_count=active_runtime_count,
        last_verified_at=account.last_verified_at,
        created_at=account.created_at,
    )


async def _active_runtime_count(db: AsyncSession, account_id: str) -> int:
    res = await db.execute(
        select(func.count(RuntimeInstance.id)).where(
            RuntimeInstance.account_id == account_id,
            RuntimeInstance.status.in_(ACTIVE_RUNTIME_STATUSES),
        )
    )
    return int(res.scalar_one() or 0)


@router.get("", response_model=List[AccountResponse])
async def list_accounts(
    _: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> List[AccountResponse]:
    acc_res = await db.execute(select(ColabAccount).order_by(ColabAccount.created_at.asc()))
    accounts = list(acc_res.scalars().all())

    counts_res = await db.execute(
        select(RuntimeInstance.account_id, func.count(RuntimeInstance.id))
        .where(RuntimeInstance.status.in_(ACTIVE_RUNTIME_STATUSES))
        .group_by(RuntimeInstance.account_id)
    )
    counts_map: Dict[str, int] = {str(aid): int(cnt) for aid, cnt in counts_res.all()}

    return [_build_account_response(acc, counts_map.get(acc.id, 0)) for acc in accounts]


@router.post("/oauth/start", response_model=OAuthStartResponse)
async def oauth_start(
    req: OAuthStartRequest,
    _: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> OAuthStartResponse:
    existing = await db.execute(
        select(ColabAccount).where(ColabAccount.name == req.name.strip())
    )
    if existing.scalar_one_or_none() is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Account name '{req.name.strip()}' already exists",
        )
    return oauth_service.start_flow(req)


@router.post("/oauth/complete", response_model=AccountResponse)
async def oauth_complete(
    req: OAuthCompleteRequest,
    _: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> AccountResponse:
    try:
        completed = await oauth_service.complete_flow(req.flow_id, req.code)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    existing = await db.execute(
        select(ColabAccount).where(ColabAccount.name == completed["name"])
    )
    if existing.scalar_one_or_none() is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Account name '{completed['name']}' already exists",
        )

    encrypted = encrypt_secret(json.dumps(completed["credentials_dict"]))
    account = ColabAccount(
        name=completed["name"],
        email=completed["email"],
        tier=completed["tier"],
        status="active",
        auth_mode=completed["auth_mode"],
        encrypted_credentials=encrypted,
        monthly_cu_budget=completed["monthly_cu_budget"],
        notes=completed["notes"],
        last_verified_at=utcnow(),
    )
    db.add(account)
    await db.commit()
    await db.refresh(account)
    return _build_account_response(account, 0)


@router.post("/import-adc", response_model=AccountResponse)
async def import_adc(
    req: AccountImportADCRequest,
    _: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> AccountResponse:
    name = req.name.strip()
    existing = await db.execute(select(ColabAccount).where(ColabAccount.name == name))
    if existing.scalar_one_or_none() is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Account name '{name}' already exists",
        )

    try:
        creds = oauth_service.parse_and_validate_adc(req.adc_json)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    email = (
        req.email.strip()
        or str(creds.get("account") or "").strip()
        or str(creds.get("client_email") or "").strip()
    )
    encrypted = encrypt_secret(json.dumps(creds))
    account = ColabAccount(
        name=name,
        email=email,
        tier=req.tier.strip() or "pro_plus",
        status="active",
        auth_mode="adc",
        encrypted_credentials=encrypted,
        monthly_cu_budget=req.monthly_cu_budget,
        notes=req.notes,
        last_verified_at=utcnow(),
    )
    db.add(account)
    await db.commit()
    await db.refresh(account)
    return _build_account_response(account, 0)


@router.patch("/{account_id}", response_model=AccountResponse)
async def update_account(
    account_id: str,
    req: AccountUpdateRequest,
    _: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> AccountResponse:
    res = await db.execute(select(ColabAccount).where(ColabAccount.id == account_id))
    account = res.scalar_one_or_none()
    if account is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Account not found")

    if req.name is not None:
        new_name = req.name.strip()
        if not new_name:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Account name cannot be empty")
        if new_name != account.name:
            dup = await db.execute(
                select(ColabAccount).where(ColabAccount.name == new_name, ColabAccount.id != account_id)
            )
            if dup.scalar_one_or_none() is not None:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=f"Account name '{new_name}' already exists",
                )
            account.name = new_name

    if req.tier is not None:
        account.tier = req.tier.strip() or account.tier
    if req.monthly_cu_budget is not None:
        account.monthly_cu_budget = req.monthly_cu_budget
    if req.notes is not None:
        account.notes = req.notes

    await db.commit()
    await db.refresh(account)
    active_count = await _active_runtime_count(db, account.id)
    return _build_account_response(account, active_count)


@router.get("/{account_id}/usage", response_model=AccountUsageResponse)
async def get_account_usage(
    account_id: str,
    response: Response,
    _: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> AccountUsageResponse:
    account = await db.get(ColabAccount, account_id)
    if account is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Account not found")

    headers = {"Cache-Control": "no-store"}
    try:
        usage = await get_colab_provider().get_account_usage(account)
    except ColabUsageError as exc:
        code, message = {
            "credentials": (422, "此账户的授权凭证不可用，请检查凭证或重新授权。"),
            "unavailable": (503, "服务器无法运行 Colab CLI 额度查询。"),
            "timeout": (504, "查询 Google Colab 额度超时，请稍后重试。"),
            "upstream": (502, "未能读取 Google Colab 额度，请验证账户凭证后重试。"),
        }[exc.reason]
        raise HTTPException(status_code=code, detail=message, headers=headers) from None

    if usage is None:
        raise HTTPException(status_code=503, detail="模拟模式无法查询 Google Colab 额度。", headers=headers)
    response.headers.update(headers)
    return usage


@router.post("/{account_id}/verify")
async def verify_account(
    account_id: str,
    _: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    res = await db.execute(select(ColabAccount).where(ColabAccount.id == account_id))
    account = res.scalar_one_or_none()
    if account is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Account not found")

    ok, detail = await oauth_service.verify_account_credentials(account)
    if ok:
        account.status = "active"
        if detail and "@" in detail:
            account.email = detail
        account.last_verified_at = utcnow()
    else:
        account.status = "expired"

    await db.commit()
    await db.refresh(account)
    active_count = await _active_runtime_count(db, account.id)
    payload = _build_account_response(account, active_count).model_dump(mode="json")
    payload["ok"] = ok
    payload["message"] = "Credentials verified" if ok else detail
    return payload


@router.delete("/{account_id}")
async def delete_account(
    account_id: str,
    _: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    res = await db.execute(select(ColabAccount).where(ColabAccount.id == account_id))
    account = res.scalar_one_or_none()
    if account is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Account not found")

    conv_res = await db.execute(
        select(func.count(Conversation.id)).where(Conversation.account_id == account_id)
    )
    if int(conv_res.scalar_one() or 0) > 0:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Cannot delete account with bound conversations; remove or reassign conversations first",
        )

    await db.delete(account)
    await db.commit()
    return {"ok": True, "deleted_id": account_id}
