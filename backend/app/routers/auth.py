from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from ..config import get_settings
from ..db import get_db
from ..deps import bearer_scheme, get_current_admin
from ..models import AdminUser
from ..schemas import (
    AdminLoginRequest,
    AdminSetupRequest,
    AuthStatusResponse,
    TokenResponse,
)
from ..security import (
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)

router = APIRouter(prefix="/api/auth", tags=["auth"])


async def ensure_seeded_admin(db: AsyncSession) -> Optional[AdminUser]:
    """Auto-seed initial admin user from env settings if no admin exists yet."""
    settings = get_settings()
    username = settings.admin_username.strip()
    password = settings.admin_password
    if not username or not password:
        return None

    count_res = await db.execute(select(func.count(AdminUser.id)))
    existing_count = int(count_res.scalar_one() or 0)
    if existing_count > 0:
        return None

    admin = AdminUser(
        username=username,
        password_hash=hash_password(password),
        is_active=True,
    )
    db.add(admin)
    await db.commit()
    await db.refresh(admin)
    return admin


@router.get("/status", response_model=AuthStatusResponse)
async def auth_status(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
    db: AsyncSession = Depends(get_db),
) -> AuthStatusResponse:
    await ensure_seeded_admin(db)

    count_res = await db.execute(select(func.count(AdminUser.id)))
    admin_count = int(count_res.scalar_one() or 0)
    needs_setup = admin_count == 0

    authenticated = False
    username: Optional[str] = None
    if credentials and credentials.credentials:
        try:
            payload = decode_access_token(credentials.credentials)
            sub = payload.get("sub")
            if sub:
                res = await db.execute(select(AdminUser).where(AdminUser.username == sub))
                user = res.scalar_one_or_none()
                if user and user.is_active:
                    authenticated = True
                    username = user.username
        except Exception:
            authenticated = False
            username = None

    return AuthStatusResponse(
        needs_setup=needs_setup,
        authenticated=authenticated,
        username=username,
        provider_mode=get_settings().colab_provider,
    )


@router.post("/setup", response_model=TokenResponse)
async def setup_admin(
    req: AdminSetupRequest,
    db: AsyncSession = Depends(get_db),
) -> TokenResponse:
    await ensure_seeded_admin(db)

    count_res = await db.execute(select(func.count(AdminUser.id)))
    if int(count_res.scalar_one() or 0) > 0:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Admin user is already initialized",
        )

    username = req.username.strip()
    admin = AdminUser(
        username=username,
        password_hash=hash_password(req.password),
        is_active=True,
    )
    db.add(admin)
    await db.commit()
    await db.refresh(admin)

    token = create_access_token(admin.username)
    return TokenResponse(access_token=token, token_type="bearer", username=admin.username)


@router.post("/login", response_model=TokenResponse)
async def login(
    req: AdminLoginRequest,
    db: AsyncSession = Depends(get_db),
) -> TokenResponse:
    await ensure_seeded_admin(db)

    res = await db.execute(select(AdminUser).where(AdminUser.username == req.username.strip()))
    user = res.scalar_one_or_none()
    if user is None or not user.is_active or not verify_password(req.password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )

    token = create_access_token(user.username)
    return TokenResponse(access_token=token, token_type="bearer", username=user.username)


@router.get("/me")
async def get_me(current_admin: AdminUser = Depends(get_current_admin)) -> Dict[str, Any]:
    return {
        "id": current_admin.id,
        "username": current_admin.username,
        "is_active": current_admin.is_active,
        "created_at": current_admin.created_at,
    }
