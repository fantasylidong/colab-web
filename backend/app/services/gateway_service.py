from __future__ import annotations

import json
import logging
import time
import uuid
from dataclasses import dataclass
from typing import Any, AsyncIterator, Dict, Iterator, List, Optional, Sequence, Set, Tuple

import httpx
from fastapi import HTTPException, status
from fastapi.responses import JSONResponse, Response, StreamingResponse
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
from .gateway_protocols import (
    anthropic_message_to_sse,
    anthropic_to_openai_request,
    estimate_tokens,
    openai_completion_to_sse,
    openai_to_anthropic_response,
)
from .orchestrator import orchestrator

logger = logging.getLogger(__name__)

_MODEL_CACHE_TTL_SECONDS = 60.0

# Upstream response headers worth relaying; everything else (hop-by-hop, length, encoding) is recomputed.
_RELAYED_RESPONSE_HEADERS = {
    "content-disposition",
    "cache-control",
    "x-request-id",
    "openai-processing-ms",
    "retry-after",
}


_BOOT_RETRY_AFTER_SECONDS = 30


def _still_booting(session_name: str) -> HTTPException:
    """The machine is still starting. 503 + Retry-After is what OpenAI / Anthropic SDKs retry on by
    themselves, so a slow first model load does not surface as an error to the caller."""
    return HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail=(
            f"Runtime '{session_name}' is still starting (loading the model can take several minutes). "
            f"Retry in {_BOOT_RETRY_AFTER_SECONDS} seconds; the machine keeps booting in the meantime."
        ),
        headers={"Retry-After": str(_BOOT_RETRY_AFTER_SECONDS)},
    )


_NON_CHAT_MODEL_HINTS = (
    "embed", "bge-", "e5-", "gte-", "minilm", "rerank", "whisper", "tts", "kokoro", "piper", "clip",
)


def _looks_like_non_chat_model(model_id: str) -> bool:
    """Embedding, reranking and speech models cannot answer a chat request."""
    low = model_id.lower()
    return any(hint in low for hint in _NON_CHAT_MODEL_HINTS)


class UpstreamResponseError(HTTPException):
    """An error answered by the Colab runtime itself; carries the original body so the gateway can
    relay it verbatim (OpenAI/Anthropic SDKs parse their native error envelopes)."""

    def __init__(self, status_code: int, body: bytes, content_type: str = "application/json") -> None:
        super().__init__(status_code=status_code, detail=body.decode("utf-8", errors="replace"))
        self.body = body
        self.content_type = content_type


@dataclass
class GatewayAuthContext:
    account: ColabAccount
    conversation: Optional[Conversation] = None
    virtual_key: Optional[VirtualApiKey] = None
    is_admin: bool = False


class GatewayService:
    """Authenticates Virtual API keys / admin tokens, wakes bound runtimes, and forwards AI requests."""

    def __init__(self) -> None:
        self._model_cache: Dict[str, Tuple[float, List[str]]] = {}
        # Runtimes whose upstream answered 404 on /v1/messages (OpenAI-only servers).
        self._openai_only_runtimes: Set[str] = set()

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
            else float(
                max(1, min(settings.gateway_wake_timeout_seconds, settings.runtime_boot_timeout_seconds))
            )
        )
        effective_timeout = wait_timeout if wait_timeout is not None else default_timeout

        if conversation.active_runtime_id:
            rt = await db.get(RuntimeInstance, conversation.active_runtime_id)
            if rt is not None:
                if rt.status == "running":
                    await orchestrator.touch_activity(db, rt.id)
                    return rt, False
                if rt.status in ("queuing_gpu", "provisioning", "launching_notebook"):
                    # A launch is already in flight: wait for it instead of spawning a duplicate VM.
                    try:
                        await orchestrator.wait_until_running(
                            rt.id, timeout_seconds=effective_timeout
                        )
                    except TimeoutError as exc:
                        raise _still_booting(rt.session_name) from exc
                    except RuntimeError as exc:
                        raise HTTPException(
                            status_code=status.HTTP_502_BAD_GATEWAY,
                            detail=str(exc),
                        ) from exc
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
            raise _still_booting(launched.session_name) from exc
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


    # ------------------------------------------------------------------
    # Shared upstream plumbing
    # ------------------------------------------------------------------

    @staticmethod
    def is_mock() -> bool:
        return get_settings().colab_provider.strip().lower() == "mock"

    @staticmethod
    def account_meta(account: ColabAccount) -> Dict[str, Any]:
        return {"id": account.id, "name": account.name, "email": account.email}

    @staticmethod
    def runtime_meta(runtime: RuntimeInstance) -> Dict[str, Any]:
        return {
            "id": runtime.id,
            "session_name": runtime.session_name,
            "gpu_type": runtime.gpu_type,
            "notebook_id": runtime.notebook_id,
        }

    @staticmethod
    def upstream_headers(runtime: RuntimeInstance, anthropic: bool = False) -> Dict[str, str]:
        # identity encoding lets us relay the byte stream untouched (no re-compression bookkeeping).
        headers = {"Accept-Encoding": "identity"}
        if runtime.service_api_key:
            headers["Authorization"] = f"Bearer {runtime.service_api_key}"
            if anthropic:
                headers["x-api-key"] = runtime.service_api_key
        if anthropic:
            headers["anthropic-version"] = "2023-06-01"
        return headers

    @staticmethod
    def _timeout() -> httpx.Timeout:
        read_timeout = float(max(30, get_settings().gateway_upstream_timeout_seconds))
        return httpx.Timeout(connect=15.0, read=read_timeout, write=read_timeout, pool=15.0)

    async def _require_account(self, db: AsyncSession, runtime: RuntimeInstance) -> ColabAccount:
        account = await db.get(ColabAccount, runtime.account_id)
        if account is None:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Runtime account missing",
            )
        return account

    async def _open_upstream(
        self,
        runtime: RuntimeInstance,
        method: str,
        path: str,
        *,
        json_body: Optional[Dict[str, Any]] = None,
        content: Optional[bytes] = None,
        content_type: Optional[str] = None,
        query: str = "",
        anthropic: bool = False,
    ) -> Tuple[httpx.AsyncClient, httpx.Response]:
        """Open a streamed upstream request. Caller owns closing both the response and the client."""
        upstream = self.resolve_upstream_url(runtime)
        if not upstream:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Runtime has no reachable upstream URL",
            )
        url = f"{upstream}{path}"
        if query:
            url = f"{url}?{query}"
        headers = self.upstream_headers(runtime, anthropic=anthropic)
        if content_type:
            headers["Content-Type"] = content_type

        client = httpx.AsyncClient(timeout=self._timeout(), follow_redirects=False)
        try:
            request = client.build_request(
                method, url, headers=headers, json=json_body, content=content
            )
            response = await client.send(request, stream=True)
        except httpx.HTTPError as exc:
            await client.aclose()
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Failed to contact Colab runtime upstream: {type(exc).__name__}: {exc}".rstrip(": "),
            ) from exc
        return client, response

    @staticmethod
    async def _raise_upstream_error(client: httpx.AsyncClient, response: httpx.Response) -> None:
        try:
            body = await response.aread()
        finally:
            await response.aclose()
            await client.aclose()
        raise UpstreamResponseError(
            status_code=response.status_code,
            body=body,
            content_type=response.headers.get("content-type", "application/json"),
        )

    @staticmethod
    def _relay(
        client: httpx.AsyncClient,
        response: httpx.Response,
        extra_headers: Optional[Dict[str, str]] = None,
    ) -> StreamingResponse:
        """Relay an already-open upstream response to the client chunk by chunk (SSE, audio, JSON...)."""

        async def body_iter() -> AsyncIterator[bytes]:
            try:
                async for chunk in response.aiter_raw():
                    if chunk:
                        yield chunk
            except httpx.HTTPError as exc:
                # Headers are already sent, so the client only sees a truncated body. Record why.
                logger.warning(
                    "Upstream %s ended mid-stream: %s: %s", response.request.url.path, type(exc).__name__, exc
                )
                raise
            finally:
                await response.aclose()
                await client.aclose()

        headers = {
            k: v
            for k, v in response.headers.items()
            if k.lower() in _RELAYED_RESPONSE_HEADERS
        }
        headers.update(extra_headers or {})
        if "text/event-stream" in response.headers.get("content-type", ""):
            headers.setdefault("Cache-Control", "no-cache")
            headers["X-Accel-Buffering"] = "no"  # keep reverse proxies from buffering SSE
        return StreamingResponse(
            body_iter(),
            status_code=response.status_code,
            media_type=response.headers.get("content-type"),
            headers=headers,
        )

    @staticmethod
    def _sse_response(events: Iterator[bytes], extra_headers: Optional[Dict[str, str]]) -> StreamingResponse:
        headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        headers.update(extra_headers or {})
        return StreamingResponse(events, media_type="text/event-stream", headers=headers)

    # ------------------------------------------------------------------
    # Model discovery & alias resolution
    # ------------------------------------------------------------------

    async def list_upstream_models(self, runtime: RuntimeInstance) -> List[str]:
        """Model ids served by the runtime (cached briefly). Empty when unknown/unreachable."""
        if self.is_mock() or runtime.status != "running":
            return []
        now = time.monotonic()
        cached = self._model_cache.get(runtime.id)
        if cached and now - cached[0] < _MODEL_CACHE_TTL_SECONDS:
            return cached[1]
        upstream = self.resolve_upstream_url(runtime)
        if not upstream:
            return []
        ids: List[str] = []
        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                resp = await client.get(
                    f"{upstream}/v1/models", headers=self.upstream_headers(runtime)
                )
            if resp.status_code == 200:
                data = resp.json()
                items = data.get("data") if isinstance(data, dict) else data
                for item in items or []:
                    if isinstance(item, dict) and item.get("id"):
                        ids.append(str(item["id"]))
        except (httpx.HTTPError, ValueError):
            ids = []
        self._model_cache[runtime.id] = (now, ids)
        return ids

    async def fetch_upstream_json(self, runtime: RuntimeInstance, path: str) -> Any:
        """Best-effort GET of a JSON document from the runtime; None when unreachable or not JSON."""
        upstream = self.resolve_upstream_url(runtime)
        if not upstream:
            return None
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.get(f"{upstream}{path}", headers=self.upstream_headers(runtime))
            return resp.json() if resp.status_code == 200 else None
        except (httpx.HTTPError, ValueError):
            return None

    async def resolve_model(
        self,
        runtime: RuntimeInstance,
        conversation: Optional[Conversation],
        requested: Any,
    ) -> str:
        """Map gateway aliases ("default", the notebook id, the conversation label) to a served model.

        Explicit model names the upstream knows are passed through; unknown explicit names are also
        passed through so multi-model servers (Ollama, Xinference, Speaches) can load them on demand.
        """
        requested_str = str(requested or "").strip()
        label = (conversation.model_name if conversation else "") or ""
        aliases = {"", "default"}
        if conversation is not None:
            aliases.add(conversation.notebook_id)
            if label:
                aliases.add(label)
        if requested_str and requested_str not in aliases:
            return requested_str

        served = await self.list_upstream_models(runtime)
        if requested_str and requested_str in served:
            return requested_str
        if label and label != "default" and (label in served or not served):
            return label
        if served:
            # Multi-model servers list embedding / reranking models next to chat models, in no
            # useful order (seen on Ollama: the embedder came first, so "default" chat failed).
            chat_capable = [mid for mid in served if not _looks_like_non_chat_model(mid)]
            return (chat_capable or served)[0]
        return requested_str or (label if label != "default" else "") or "default"

    # ------------------------------------------------------------------
    # OpenAI Chat Completions
    # ------------------------------------------------------------------

    async def _prepare_chat_body(
        self,
        conversation: Optional[Conversation],
        runtime: RuntimeInstance,
        payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        messages: List[Dict[str, Any]] = list(payload.get("messages") or [])
        if (
            conversation is not None
            and conversation.system_prompt
            and not any(
                isinstance(m, dict) and m.get("role") in ("system", "developer") for m in messages
            )
        ):
            messages = [{"role": "system", "content": conversation.system_prompt}] + messages
        body = dict(payload)
        body["messages"] = messages
        body["model"] = await self.resolve_model(runtime, conversation, payload.get("model"))
        return body

    def _mock_chat_completion(
        self,
        account: ColabAccount,
        runtime: RuntimeInstance,
        body: Dict[str, Any],
    ) -> Dict[str, Any]:
        messages = body.get("messages") or []
        reply_text = MockColabProvider.mock_chat_completion(
            account_name=account.name,
            account_email=account.email,
            runtime_session=runtime.session_name,
            model=str(body.get("model")),
            messages=messages,
            gpu_type=runtime.gpu_type,
        )
        prompt_tokens = estimate_tokens(messages)
        completion_tokens = estimate_tokens(reply_text)
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:20]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": str(body.get("model")),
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
            "x_colab_account": self.account_meta(account),
            "x_colab_runtime": self.runtime_meta(runtime),
        }

    async def forward_chat_completion(
        self,
        db: AsyncSession,
        conversation: Optional[Conversation],
        runtime: RuntimeInstance,
        payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Non-streaming chat completion; returns the parsed OpenAI response body."""
        account = await self._require_account(db, runtime)
        await orchestrator.touch_activity(db, runtime.id)
        body = await self._prepare_chat_body(conversation, runtime, payload)
        body["stream"] = False
        body.pop("stream_options", None)

        if self.is_mock() or not self.resolve_upstream_url(runtime):
            return self._mock_chat_completion(account, runtime, body)

        client, resp = await self._open_upstream(
            runtime, "POST", "/v1/chat/completions", json_body=body
        )
        if resp.status_code >= 400:
            await self._raise_upstream_error(client, resp)
        try:
            raw = await resp.aread()
        finally:
            await resp.aclose()
            await client.aclose()
        try:
            data = json.loads(raw)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Upstream returned a non-JSON chat completion",
            ) from exc
        if isinstance(data, dict):
            data["x_colab_account"] = self.account_meta(account)
            data["x_colab_runtime"] = self.runtime_meta(runtime)
        return data

    async def chat_completion_response(
        self,
        db: AsyncSession,
        conversation: Optional[Conversation],
        runtime: RuntimeInstance,
        payload: Dict[str, Any],
        trace_headers: Dict[str, str],
    ) -> Response:
        """Chat completion honouring ``stream``: JSON for false, relayed SSE for true."""
        if not payload.get("stream"):
            data = await self.forward_chat_completion(db, conversation, runtime, payload)
            return JSONResponse(content=data, headers=trace_headers)

        account = await self._require_account(db, runtime)
        await orchestrator.touch_activity(db, runtime.id)
        body = await self._prepare_chat_body(conversation, runtime, payload)
        body["stream"] = True

        if self.is_mock() or not self.resolve_upstream_url(runtime):
            completion = self._mock_chat_completion(account, runtime, body)
            stream_opts = payload.get("stream_options")
            include_usage = isinstance(stream_opts, dict) and bool(stream_opts.get("include_usage"))
            return self._sse_response(
                openai_completion_to_sse(completion, include_usage=include_usage), trace_headers
            )

        client, resp = await self._open_upstream(
            runtime, "POST", "/v1/chat/completions", json_body=body
        )
        if resp.status_code >= 400:
            await self._raise_upstream_error(client, resp)
        return self._relay(client, resp, trace_headers)

    # ------------------------------------------------------------------
    # Anthropic Messages
    # ------------------------------------------------------------------

    def _effective_system(self, conversation: Optional[Conversation], payload: Dict[str, Any]) -> Any:
        return payload.get("system") or (conversation.system_prompt if conversation else "") or ""

    async def _anthropic_via_openai(
        self,
        db: AsyncSession,
        conversation: Optional[Conversation],
        runtime: RuntimeInstance,
        payload: Dict[str, Any],
        model: str,
    ) -> Dict[str, Any]:
        """Serve /v1/messages from an upstream that only speaks OpenAI chat completions."""
        system_default = conversation.system_prompt if conversation else ""
        oai_request = anthropic_to_openai_request(payload, system_default=system_default or "")
        oai_request["model"] = model
        oai_request.setdefault("max_tokens", 2048)
        oai_resp = await self.forward_chat_completion(
            db=db, conversation=conversation, runtime=runtime, payload=oai_request
        )
        message = openai_to_anthropic_response(oai_resp, model)
        message["x_colab_account"] = oai_resp.get("x_colab_account")
        message["x_colab_runtime"] = oai_resp.get("x_colab_runtime")
        return message

    def _mock_anthropic_message(
        self,
        account: ColabAccount,
        runtime: RuntimeInstance,
        payload: Dict[str, Any],
        model: str,
    ) -> Dict[str, Any]:
        messages = list(payload.get("messages") or [])
        reply_text = MockColabProvider.mock_chat_completion(
            account_name=account.name,
            account_email=account.email,
            runtime_session=runtime.session_name,
            model=model,
            messages=messages,
            gpu_type=runtime.gpu_type,
        )
        return {
            "id": f"msg_{uuid.uuid4().hex[:20]}",
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": [{"type": "text", "text": reply_text}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {
                "input_tokens": estimate_tokens([payload.get("system"), messages]),
                "output_tokens": estimate_tokens(reply_text),
            },
            "x_colab_account": self.account_meta(account),
            "x_colab_runtime": self.runtime_meta(runtime),
        }

    async def anthropic_messages_response(
        self,
        db: AsyncSession,
        conversation: Optional[Conversation],
        runtime: RuntimeInstance,
        payload: Dict[str, Any],
        trace_headers: Dict[str, str],
    ) -> Response:
        """Anthropic Messages honouring ``stream``; falls back to OpenAI translation when needed."""
        account = await self._require_account(db, runtime)
        await orchestrator.touch_activity(db, runtime.id)
        wants_stream = bool(payload.get("stream"))
        model = await self.resolve_model(runtime, conversation, payload.get("model"))

        def finish(message: Dict[str, Any]) -> Response:
            if wants_stream:
                return self._sse_response(anthropic_message_to_sse(message), trace_headers)
            return JSONResponse(content=message, headers=trace_headers)

        if self.is_mock() or not self.resolve_upstream_url(runtime):
            return finish(self._mock_anthropic_message(account, runtime, payload, model))

        if runtime.id not in self._openai_only_runtimes:
            body = dict(payload)
            body["model"] = model
            system = self._effective_system(conversation, payload)
            if system and "system" not in body:
                body["system"] = system
            client, resp = await self._open_upstream(
                runtime, "POST", "/v1/messages", json_body=body, anthropic=True
            )
            if resp.status_code in (404, 405, 501):
                # Upstream has no native Anthropic endpoint: remember and translate from now on.
                await resp.aclose()
                await client.aclose()
                self._openai_only_runtimes.add(runtime.id)
            elif resp.status_code >= 400:
                await self._raise_upstream_error(client, resp)
            elif wants_stream:
                return self._relay(client, resp, trace_headers)
            else:
                try:
                    raw = await resp.aread()
                finally:
                    await resp.aclose()
                    await client.aclose()
                try:
                    data = json.loads(raw)
                except ValueError as exc:
                    raise HTTPException(
                        status_code=status.HTTP_502_BAD_GATEWAY,
                        detail="Upstream returned a non-JSON Anthropic message",
                    ) from exc
                if isinstance(data, dict):
                    data["x_colab_account"] = self.account_meta(account)
                    data["x_colab_runtime"] = self.runtime_meta(runtime)
                return JSONResponse(content=data, headers=trace_headers)

        return finish(await self._anthropic_via_openai(db, conversation, runtime, payload, model))

    async def forward_anthropic_messages(
        self,
        db: AsyncSession,
        conversation: Optional[Conversation],
        runtime: RuntimeInstance,
        payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Non-streaming Anthropic message as a dict (kept for internal callers)."""
        non_stream = dict(payload)
        non_stream["stream"] = False
        resp = await self.anthropic_messages_response(db, conversation, runtime, non_stream, {})
        return json.loads(bytes(resp.body))  # type: ignore[attr-defined]

    async def count_message_tokens(
        self,
        db: AsyncSession,
        conversation: Optional[Conversation],
        runtime: Optional[RuntimeInstance],
        payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Anthropic ``/v1/messages/count_tokens``: ask the upstream, else estimate locally."""
        if runtime is not None and not self.is_mock() and self.resolve_upstream_url(runtime):
            body = dict(payload)
            body["model"] = await self.resolve_model(runtime, conversation, payload.get("model"))
            try:
                client, resp = await self._open_upstream(
                    runtime, "POST", "/v1/messages/count_tokens", json_body=body, anthropic=True
                )
                try:
                    if resp.status_code == 200:
                        data = json.loads(await resp.aread())
                        if isinstance(data, dict) and "input_tokens" in data:
                            return data
                finally:
                    await resp.aclose()
                    await client.aclose()
            except (HTTPException, ValueError):
                pass
        return {
            "input_tokens": estimate_tokens(
                [payload.get("system"), payload.get("messages"), payload.get("tools")]
            )
        }

    # ------------------------------------------------------------------
    # Generic OpenAI-compatible pass-through (embeddings, audio, rerank, responses, images...)
    # ------------------------------------------------------------------

    async def passthrough(
        self,
        db: AsyncSession,
        conversation: Optional[Conversation],
        runtime: RuntimeInstance,
        *,
        method: str,
        candidate_paths: Sequence[str],
        body: bytes,
        content_type: str,
        query: str,
        trace_headers: Dict[str, str],
    ) -> Response:
        """Relay a request to the first upstream path that exists, streaming the answer back.

        JSON bodies get the gateway model alias resolved; multipart bodies (audio/image uploads)
        are forwarded byte-for-byte.
        """
        await orchestrator.touch_activity(db, runtime.id)
        out_body = body
        if body and "application/json" in (content_type or "").lower():
            try:
                parsed = json.loads(body)
            except ValueError as exc:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Request body must be valid JSON",
                ) from exc
            if isinstance(parsed, dict):
                requested = str(parsed.get("model") or "").strip()
                if requested in ("", "default") or (
                    conversation is not None and requested == conversation.notebook_id
                ):
                    # Same alias resolution as chat: many servers (Ollama's /v1/responses and
                    # /v1/completions among them) reject a missing model instead of applying a
                    # default. Path-specific models (embedders, speech, rerankers) are resolved
                    # from the conversation label only, or left to the upstream.
                    label = (conversation.model_name if conversation else "") or ""
                    if label == "default":  # the WebUI's placeholder label is not a model name
                        label = ""
                    if label:
                        parsed["model"] = label
                    elif any(p.endswith(("/responses", "/completions")) for p in candidate_paths):
                        parsed["model"] = await self.resolve_model(runtime, conversation, requested)
                    else:
                        # Let the upstream apply its own default model.
                        parsed.pop("model", None)
                out_body = json.dumps(parsed, ensure_ascii=False).encode("utf-8")

        last_index = len(candidate_paths) - 1
        for index, path in enumerate(candidate_paths):
            client, resp = await self._open_upstream(
                runtime,
                method,
                path,
                content=out_body if method not in ("GET", "HEAD") else None,
                content_type=content_type if method not in ("GET", "HEAD") else None,
                query=query,
            )
            if resp.status_code in (404, 405) and index < last_index:
                await resp.aclose()
                await client.aclose()
                continue
            if resp.status_code >= 400:
                await self._raise_upstream_error(client, resp)
            return self._relay(client, resp, trace_headers)
        raise HTTPException(  # pragma: no cover - loop always returns or raises
            status_code=status.HTTP_502_BAD_GATEWAY, detail="No upstream path available"
        )

    async def fetch_remote_bytes(self, url: str, runtime: Optional[RuntimeInstance] = None) -> bytes:
        """Download a generated artifact (e.g. a ComfyUI /view URL) for b64/content delivery."""
        headers = self.upstream_headers(runtime) if runtime is not None else {}
        try:
            async with httpx.AsyncClient(timeout=self._timeout(), follow_redirects=True) as client:
                resp = await client.get(url, headers=headers)
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Failed to download generated artifact: {exc}",
            ) from exc
        if resp.status_code >= 400:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Artifact download failed with HTTP {resp.status_code}",
            )
        return resp.content


gateway_service = GatewayService()
