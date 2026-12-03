from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Callable, Optional, Set

from fastapi import Depends, Header, HTTPException, Query, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from .db import get_db
from .models import AdminUser, AgentApiKey, utcnow
from .security import decode_access_token, hash_virtual_api_key

bearer_scheme = HTTPBearer(auto_error=False)
ALL_AGENT_SCOPES: Set[str] = {"read", "control", "exec", "comfyui"}


@dataclass
class AgentAuthContext:
    principal_type: str  # "admin" | "agent_key"
    principal_id: str
    principal_name: str
    scopes: Set[str]

    def has_scope(self, scope: str) -> bool:
        return self.principal_type == "admin" or scope in self.scopes


async def get_current_admin(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
    token_query: Optional[str] = Query(default=None, alias="token"),
    db: AsyncSession = Depends(get_db),
) -> AdminUser:
    raw_token = credentials.credentials if credentials else token_query
    if not raw_token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required",
            headers={"WWW-Authenticate": "Bearer"},
        )
    try:
        payload = decode_access_token(raw_token)
        username = payload.get("sub")
        if not username:
            raise ValueError("Missing subject")
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    result = await db.execute(select(AdminUser).where(AdminUser.username == username))
    user = result.scalar_one_or_none()
    if not user or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User not found or inactive",
        )
    return user


async def resolve_agent_or_admin(
    db: AsyncSession,
    bearer_token: Optional[str],
    x_agent_key: Optional[str],
) -> AgentAuthContext:
    raw_key = (x_agent_key or "").strip() or (bearer_token or "").strip()
    if not raw_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required (Bearer JWT or cwa_ Agent Control Key)",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if raw_key.startswith("cwa_"):
        key_hash = hash_virtual_api_key(raw_key)
        res = await db.execute(
            select(AgentApiKey).where(
                AgentApiKey.key_hash == key_hash,
                AgentApiKey.is_active.is_(True),
            )
        )
        akey = res.scalar_one_or_none()
        if akey is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or revoked Agent Control Key",
            )
        try:
            scopes_list = json.loads(akey.scopes_json or "[]")
            scopes = {str(s) for s in scopes_list if isinstance(s, str)}
        except json.JSONDecodeError:
            scopes = set(ALL_AGENT_SCOPES)
        akey.last_used_at = utcnow()
        await db.commit()
        return AgentAuthContext(
            principal_type="agent_key",
            principal_id=akey.id,
            principal_name=akey.name,
            scopes=scopes,
        )

    # Otherwise try Admin JWT
    try:
        payload = decode_access_token(raw_key)
        username = payload.get("sub")
        if not username:
            raise ValueError("Missing subject")
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
        )

    user = (
        await db.execute(select(AdminUser).where(AdminUser.username == username))
    ).scalar_one_or_none()
    if not user or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User not found or inactive",
        )
    return AgentAuthContext(
        principal_type="admin",
        principal_id=user.id,
        principal_name=user.username,
        scopes=set(ALL_AGENT_SCOPES),
    )


def require_agent_scope(scope: str) -> Callable[..., AgentAuthContext]:
    async def _dep(
        credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
        x_agent_key: Optional[str] = Header(default=None, alias="X-Agent-Key"),
        db: AsyncSession = Depends(get_db),
    ) -> AgentAuthContext:
        ctx = await resolve_agent_or_admin(
            db=db,
            bearer_token=credentials.credentials if credentials else None,
            x_agent_key=x_agent_key,
        )
        if not ctx.has_scope(scope):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Agent key '{ctx.principal_name}' lacks required scope '{scope}'",
            )
        return ctx

    return _dep
