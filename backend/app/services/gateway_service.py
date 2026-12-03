from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import httpx
from fastapi import HTTPException, status
from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from ..config import get_settings
from ..models import (
    AdminUser,
    ColabAccount,
    Conversation,
    RuntimeInstance,
    VirtualApiKey,
    utcnow,
)
from ..schemas import RuntimeLaunchRequest
from ..security import decode_access_token, hash_virtual_api_key
from .colab_provider import MockColabProvider
from .orchestrator import orchestrator


@dataclass
class GatewayAuthContext:
    account: ColabAccount
    conversation: Optional[Conversation] = None
    virtual_key: Optional[VirtualApiKey] = None
    is_admin: bool = False


class GatewayService:
    """Authenticates Virtual API keys / admin tokens, wakes bound runtimes, and forwards LLM requests."""

    async def resolve_gateway_auth(
        self,
        db: AsyncSession,
        authorization: Optional[str] = None,
        x_api_key: Optional[str] = None,
        x_colab_account: Optional[str] = None,
    ) -> GatewayAuthContext:
        raw_token = self._extract_token(authorization, x_api_key)
        if not raw_token:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Missing API key or Bearer token",
                headers={"WWW-Authenticate": "Bearer"},
            )

        # 1. Virtual API Key path (cw_...)
        if raw_token.startswith("cw_"):
            key_hash = hash_virtual_api_key(raw_token)
            result = await db.execute(
                select(VirtualApiKey).where(
                    VirtualApiKey.key_hash == key_hash,
                    VirtualApiKey.is_active == True,  # noqa: E712
                )
            )
            vkey = result.scalar_one_or_none()
            if vkey is None:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Invalid or revoked virtual API key",
                )
            conversation = await db.get(Conversation, vkey.conversation_id)
            if conversation is None:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Conversation bound to this API key no longer exists",
                )
            account = await db.get(ColabAccount, conversation.account_id)
            if account is None:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Colab account bound to this conversation no longer exists",
                )
            vkey.last_used_at = utcnow()
            await db.commit()
            return GatewayAuthContext(
                account=account,
                conversation=conversation,
                virtual_key=vkey,
                is_admin=False,
            )

        # 2. Admin JWT path (with optional X-Colab-Account override)
        try:
            payload = decode_access_token(raw_token)
            username = payload.get("sub")
            if not username:
                raise ValueError("Missing subject")
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid API key or token",
            ) from exc

        admin_res = await db.execute(
            select(AdminUser).where(
                AdminUser.username == username,
                AdminUser.is_active == True,  # noqa: E712
            )
        )
        admin = admin_res.scalar_one_or_none()
        if admin is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Admin user not found or inactive",
            )

        account: Optional[ColabAccount] = None
        if x_colab_account and x_colab_account.strip():
            target = x_colab_account.strip()
            acc_res = await db.execute(
                select(ColabAccount).where(
                    or_(ColabAccount.id == target, ColabAccount.name == target)
                )
            )
            account = acc_res.scalar_one_or_none()
            if account is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Requested X-Colab-Account not found: {target}",
                )
        else:
            acc_res = await db.execute(
                select(ColabAccount).order_by(ColabAccount.created_at.asc())
            )
            account = acc_res.scalars().first()
            if account is None:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="No Colab accounts configured",
                )

        conv_res = await db.execute(
            select(Conversation)
            .where(Conversation.account_id == account.id)
            .order_by(Conversation.updated_at.desc())
        )
        conv = conv_res.scalars().first()

        return GatewayAuthContext(
            account=account,
            conversation=conv,
            virtual_key=None,
            is_admin=True,
        )

    @staticmethod
    def _extract_token(
        authorization: Optional[str],
        x_api_key: Optional[str],
    ) -> str:
        if x_api_key and x_api_key.strip():
            return x_api_key.strip()
        if authorization and authorization.strip():
            auth = authorization.strip()
            if auth.lower().startswith("bearer "):
                return auth[7:].strip()
            return auth
        return ""

    async def ensure_conversation_runtime(
        self,
        db: AsyncSession,
        conversation: Conversation,
        wait_timeout: Optional[float] = None,
    ) -> Tuple[RuntimeInstance, bool]:
        settings = get_settings()
        default_timeout = (
            15.0
            if settings.colab_provider.strip().lower() == "mock"
            else float(min(180, settings.runtime_boot_timeout_seconds))
        )
        effective_timeout = wait_timeout if wait_timeout is not None else default_timeout

        if conversation.active_runtime_id:
            rt = await db.get(RuntimeInstance, conversation.active_runtime_id)
            if rt is not None:
                if rt.status == "running":
                    await orchestrator.touch_activity(db, rt.id)
                    return rt, False
                if rt.status in ("provisioning", "launching_notebook"):
                    ready = await orchestrator.wait_until_running(
                        rt.id, timeout_seconds=effective_timeout
                    )
                    await db.refresh(rt)
                    return rt, False
                if rt.status == "waiting_drive_auth":
                    raise HTTPException(
                        status_code=status.HTTP_409_CONFLICT,
                        detail="Active runtime is waiting for interactive Google Drive authorization.",
                    )

        if not conversation.auto_wake:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Conversation runtime is stopped and auto_wake is disabled.",
            )

        if conversation.mount_drive:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Conversation requires interactive Google Drive mount; start it from the WebUI first.",
            )

        try:
            params = json.loads(conversation.params_json or "{}")
            if not isinstance(params, dict):
                params = {}
        except json.JSONDecodeError:
            params = {}

        launch_req = RuntimeLaunchRequest(
            account_id=conversation.account_id,
            notebook_id=conversation.notebook_id,
            preset_id=conversation.preset_id,
            conversation_id=conversation.id,
            gpu_type=conversation.gpu_type,
            mount_drive=conversation.mount_drive,
            subdomain=conversation.subdomain,
            params=params,
        )
        launched = await orchestrator.launch_runtime(db, launch_req)
        try:
            ready = await orchestrator.wait_until_running(
                launched.id, timeout_seconds=effective_timeout
            )
        except TimeoutError as exc:
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail=str(exc),
            ) from exc
        except RuntimeError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=str(exc),
            ) from exc

        await db.refresh(launched)
        return launched, True

    async def ensure_account_runtime(
        self,
        db: AsyncSession,
        ctx: GatewayAuthContext,
    ) -> Tuple[RuntimeInstance, bool]:
        if ctx.conversation is not None:
            return await self.ensure_conversation_runtime(db, ctx.conversation)

        result = await db.execute(
            select(RuntimeInstance)
            .where(
                RuntimeInstance.account_id == ctx.account.id,
                RuntimeInstance.status == "running",
            )
            .order_by(RuntimeInstance.started_at.desc())
        )
        rt = result.scalars().first()
        if rt is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"No running runtime available for account '{ctx.account.name}'",
            )
        await orchestrator.touch_activity(db, rt.id)
        return rt, False

    @staticmethod
    def resolve_upstream_url(runtime: RuntimeInstance) -> str:
        if runtime.local_upstream_url:
            return runtime.local_upstream_url.rstrip("/")
        if runtime.public_url:
            return runtime.public_url.rstrip("/")
        return ""

    async def forward_chat_completion(
        self,
        db: AsyncSession,
        conversation: Optional[Conversation],
        runtime: RuntimeInstance,
        payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        account = await db.get(ColabAccount, runtime.account_id)
        if account is None:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Runtime account missing",
            )

        await orchestrator.touch_activity(db, runtime.id)

        messages: List[Dict[str, Any]] = list(payload.get("messages") or [])
        if (
            conversation is not None
            and conversation.system_prompt
            and not any(
                isinstance(m, dict) and m.get("role") == "system" for m in messages
            )
        ):
            messages = [
                {"role": "system", "content": conversation.system_prompt}
            ] + messages

        model = (
            payload.get("model")
            or (conversation.model_name if conversation else None)
            or "default"
        )
        upstream = self.resolve_upstream_url(runtime)
        is_mock = get_settings().colab_provider.strip().lower() == "mock"

        if is_mock or not upstream:
            reply_text = MockColabProvider.mock_chat_completion(
                account_name=account.name,
                account_email=account.email,
                runtime_session=runtime.session_name,
                model=str(model),
                messages=messages,
                gpu_type=runtime.gpu_type,
            )
            prompt_tokens = max(
                1, sum(len(str(m.get("content", "")).split()) for m in messages if isinstance(m, dict))
            )
            completion_tokens = max(1, len(reply_text.split()))
            return {
                "id": f"chatcmpl-{uuid.uuid4().hex[:20]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": str(model),
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": reply_text},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
                "x_colab_account": {
                    "id": account.id,
                    "name": account.name,
                    "email": account.email,
                },
                "x_colab_runtime": {
                    "id": runtime.id,
                    "session_name": runtime.session_name,
                    "gpu_type": runtime.gpu_type,
                    "notebook_id": runtime.notebook_id,
                },
            }

        forward_body = dict(payload)
        forward_body["messages"] = messages
        forward_body["model"] = str(model)
        forward_body["stream"] = False

        headers = {"Content-Type": "application/json"}
        if runtime.service_api_key:
            headers["Authorization"] = f"Bearer {runtime.service_api_key}"

        try:
            async with httpx.AsyncClient(timeout=120.0) as client:
                resp = await client.post(
                    f"{upstream}/v1/chat/completions",
                    json=forward_body,
                    headers=headers,
                )
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Failed to contact Colab runtime upstream: {exc}",
            ) from exc

        if resp.status_code >= 400:
            raise HTTPException(status_code=resp.status_code, detail=resp.text)

        data = resp.json()
        if isinstance(data, dict):
            data["x_colab_account"] = {
                "id": account.id,
                "name": account.name,
                "email": account.email,
            }
            data["x_colab_runtime"] = {
                "id": runtime.id,
                "session_name": runtime.session_name,
                "gpu_type": runtime.gpu_type,
                "notebook_id": runtime.notebook_id,
            }
        return data

    async def forward_anthropic_messages(
        self,
        db: AsyncSession,
        conversation: Optional[Conversation],
        runtime: RuntimeInstance,
        payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        account = await db.get(ColabAccount, runtime.account_id)
        if account is None:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Runtime account missing",
            )

        await orchestrator.touch_activity(db, runtime.id)

        messages: List[Dict[str, Any]] = list(payload.get("messages") or [])
        system_prompt = payload.get("system") or (
            conversation.system_prompt if conversation else ""
        )
        model = (
            payload.get("model")
            or (conversation.model_name if conversation else None)
            or "default"
        )
        upstream = self.resolve_upstream_url(runtime)
        is_mock = get_settings().colab_provider.strip().lower() == "mock"

        if is_mock or not upstream:
            reply_text = MockColabProvider.mock_chat_completion(
                account_name=account.name,
                account_email=account.email,
                runtime_session=runtime.session_name,
                model=str(model),
                messages=messages,
                gpu_type=runtime.gpu_type,
            )
            input_tokens = max(
                1, sum(len(str(m.get("content", "")).split()) for m in messages if isinstance(m, dict))
            )
            output_tokens = max(1, len(reply_text.split()))
            return {
                "id": f"msg_{uuid.uuid4().hex[:20]}",
                "type": "message",
                "role": "assistant",
                "model": str(model),
                "content": [{"type": "text", "text": reply_text}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                },
                "x_colab_account": {
                    "id": account.id,
                    "name": account.name,
                    "email": account.email,
                },
                "x_colab_runtime": {
                    "id": runtime.id,
                    "session_name": runtime.session_name,
                    "gpu_type": runtime.gpu_type,
                    "notebook_id": runtime.notebook_id,
                },
            }

        headers = {"Content-Type": "application/json"}
        if runtime.service_api_key:
            headers["x-api-key"] = runtime.service_api_key
            headers["Authorization"] = f"Bearer {runtime.service_api_key}"

        forward_body = dict(payload)
        forward_body["model"] = str(model)
        forward_body["stream"] = False
        if system_prompt and "system" not in forward_body:
            forward_body["system"] = system_prompt

        try:
            async with httpx.AsyncClient(timeout=120.0) as client:
                resp = await client.post(
                    f"{upstream}/v1/messages",
                    json=forward_body,
                    headers=headers,
                )
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Failed to contact Colab runtime upstream: {exc}",
            ) from exc

        # Fallback: if upstream only implements OpenAI /v1/chat/completions, translate transparently
        if resp.status_code == 404:
            oai_messages: List[Dict[str, Any]] = []
            if system_prompt:
                oai_messages.append({"role": "system", "content": str(system_prompt)})
            for m in messages:
                if isinstance(m, dict):
                    content = m.get("content", "")
                    if isinstance(content, list):
                        text_parts = [
                            b.get("text", "")
                            for b in content
                            if isinstance(b, dict) and b.get("type") == "text"
                        ]
                        content = "\n".join(text_parts)
                    oai_messages.append({"role": m.get("role", "user"), "content": content})

            oai_resp = await self.forward_chat_completion(
                db=db,
                conversation=conversation,
                runtime=runtime,
                payload={
                    "model": str(model),
                    "messages": oai_messages,
                    "max_tokens": payload.get("max_tokens", 2048),
                    "temperature": payload.get("temperature", 0.7),
                },
            )
            assistant_text = (
                oai_resp.get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
            )
            usage = oai_resp.get("usage", {})
            return {
                "id": f"msg_{uuid.uuid4().hex[:20]}",
                "type": "message",
                "role": "assistant",
                "model": str(model),
                "content": [{"type": "text", "text": assistant_text}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {
                    "input_tokens": usage.get("prompt_tokens", 0),
                    "output_tokens": usage.get("completion_tokens", 0),
                },
                "x_colab_account": oai_resp.get("x_colab_account"),
                "x_colab_runtime": oai_resp.get("x_colab_runtime"),
            }

        if resp.status_code >= 400:
            raise HTTPException(status_code=resp.status_code, detail=resp.text)

        data = resp.json()
        if isinstance(data, dict):
            data["x_colab_account"] = {
                "id": account.id,
                "name": account.name,
                "email": account.email,
            }
            data["x_colab_runtime"] = {
                "id": runtime.id,
                "session_name": runtime.session_name,
                "gpu_type": runtime.gpu_type,
                "notebook_id": runtime.notebook_id,
            }
        return data


gateway_service = GatewayService()
