from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ..db import get_db
from ..deps import get_current_admin
from ..models import (
    AdminUser,
    ColabAccount,
    Conversation,
    ConversationMessage,
    NotebookPreset,
    RuntimeInstance,
    VirtualApiKey,
    utcnow,
)
from ..schemas import (
    ConversationChatRequest,
    ConversationChatResponse,
    ConversationCreateRequest,
    ConversationMessageResponse,
    ConversationResponse,
    ConversationSpeechOptionsResponse,
    ConversationSpeechRequest,
    ConversationUpdateRequest,
    RuntimeLaunchRequest,
    RuntimeResponse,
    VirtualApiKeyCreateRequest,
    VirtualApiKeyResponse,
    VirtualApiKeyRevealResponse,
)
from ..security import decrypt_secret, encrypt_secret, generate_virtual_api_key
from ..services import speech_service
from ..services.gateway_service import gateway_service
from ..services.notebook_engine import notebook_engine
from ..services.orchestrator import orchestrator
from .runtimes import _to_runtime_response

router = APIRouter(prefix="/api/conversations", tags=["conversations"])


def _safe_parse_params(raw: str) -> Dict[str, Any]:
    try:
        parsed = json.loads(raw or "{}")
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


async def _to_conversation_response(
    db: AsyncSession, conv: Conversation
) -> ConversationResponse:
    account = await db.get(ColabAccount, conv.account_id)
    rt_status = "stopped"
    rt_public_url = ""
    if conv.active_runtime_id:
        rt = await db.get(RuntimeInstance, conv.active_runtime_id)
        if rt is not None:
            rt_status = rt.status
            rt_public_url = rt.public_url or rt.local_upstream_url

    return ConversationResponse(
        id=conv.id,
        title=conv.title,
        account_id=conv.account_id,
        account_name=account.name if account else "",
        account_email=account.email if account else "",
        notebook_id=conv.notebook_id,
        preset_id=conv.preset_id,
        active_runtime_id=conv.active_runtime_id,
        runtime_status=rt_status,
        runtime_public_url=rt_public_url,
        gpu_type=conv.gpu_type,
        mount_drive=conv.mount_drive,
        subdomain=conv.subdomain,
        model_name=conv.model_name,
        system_prompt=conv.system_prompt,
        params=_safe_parse_params(conv.params_json),
        auto_wake=conv.auto_wake,
        created_at=conv.created_at,
        updated_at=conv.updated_at,
    )


@router.get("", response_model=List[ConversationResponse])
async def list_conversations(
    _admin: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> List[ConversationResponse]:
    result = await db.execute(
        select(Conversation).order_by(Conversation.updated_at.desc())
    )
    convs = list(result.scalars().all())
    return [await _to_conversation_response(db, c) for c in convs]


@router.post("", response_model=ConversationResponse, status_code=status.HTTP_201_CREATED)
async def create_conversation(
    req: ConversationCreateRequest,
    _admin: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> ConversationResponse:
    account = await db.get(ColabAccount, req.account_id)
    if account is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Colab account not found: {req.account_id}",
        )

    try:
        nb_info = notebook_engine.get_notebook(req.notebook_id)
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
        ) from exc

    preset: Optional[NotebookPreset] = None
    if req.preset_id:
        preset = await db.get(NotebookPreset, req.preset_id)
        if preset is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Preset not found: {req.preset_id}",
            )

    gpu_type = (
        req.gpu_type
        or (preset.gpu_type if preset else None)
        or nb_info.default_gpu
        or "H100"
    )
    mount_drive = (
        req.mount_drive
        if req.mount_drive is not None
        else (preset.mount_drive if preset else nb_info.requires_drive)
    )
    subdomain = (req.subdomain or (preset.subdomain if preset else "")).strip()

    merged_params: Dict[str, Any] = {}
    if preset and preset.params_json:
        merged_params.update(_safe_parse_params(preset.params_json))
    if req.params:
        merged_params.update(req.params)

    conv = Conversation(
        title=req.title.strip(),
        account_id=account.id,
        notebook_id=nb_info.id,
        preset_id=preset.id if preset else None,
        gpu_type=gpu_type,
        mount_drive=mount_drive,
        subdomain=subdomain,
        model_name=req.model_name.strip() or "default",
        system_prompt=req.system_prompt,
        params_json=json.dumps(merged_params, ensure_ascii=False),
        auto_wake=req.auto_wake,
    )
    db.add(conv)
    await db.commit()
    await db.refresh(conv)
    return await _to_conversation_response(db, conv)


@router.get("/{conv_id}", response_model=ConversationResponse)
async def get_conversation(
    conv_id: str,
    _admin: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> ConversationResponse:
    conv = await db.get(Conversation, conv_id)
    if conv is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Conversation not found: {conv_id}",
        )
    return await _to_conversation_response(db, conv)


@router.patch("/{conv_id}", response_model=ConversationResponse)
async def update_conversation(
    conv_id: str,
    req: ConversationUpdateRequest,
    _admin: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> ConversationResponse:
    conv = await db.get(Conversation, conv_id)
    if conv is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Conversation not found: {conv_id}",
        )

    if req.account_id is not None:
        acc = await db.get(ColabAccount, req.account_id)
        if acc is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Colab account not found: {req.account_id}",
            )
        conv.account_id = acc.id
        # Keep existing virtual API keys' denormalized account_id in sync
        keys_res = await db.execute(
            select(VirtualApiKey).where(VirtualApiKey.conversation_id == conv.id)
        )
        for vkey in keys_res.scalars().all():
            vkey.account_id = acc.id

    if req.notebook_id is not None:
        try:
            nb = notebook_engine.get_notebook(req.notebook_id)
        except KeyError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
            ) from exc
        conv.notebook_id = nb.id

    if req.title is not None:
        conv.title = req.title.strip()
    if req.gpu_type is not None:
        conv.gpu_type = req.gpu_type
    if req.mount_drive is not None:
        conv.mount_drive = req.mount_drive
    if req.subdomain is not None:
        conv.subdomain = req.subdomain.strip()
    if req.model_name is not None:
        conv.model_name = req.model_name.strip() or "default"
    if req.system_prompt is not None:
        conv.system_prompt = req.system_prompt
    if req.params is not None:
        conv.params_json = json.dumps(req.params, ensure_ascii=False)
    if req.auto_wake is not None:
        conv.auto_wake = req.auto_wake

    conv.updated_at = utcnow()
    await db.commit()
    await db.refresh(conv)
    return await _to_conversation_response(db, conv)


@router.delete("/{conv_id}")
async def delete_conversation(
    conv_id: str,
    _admin: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, object]:
    conv = await db.get(Conversation, conv_id)
    if conv is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Conversation not found: {conv_id}",
        )

    if conv.active_runtime_id:
        rt = await db.get(RuntimeInstance, conv.active_runtime_id)
        if (
            rt is not None
            and rt.conversation_id == conv.id
            and rt.status not in ("stopped", "error")
        ):
            await orchestrator.stop_runtime(
                db, rt.id, reason="Bound conversation deleted"
            )

    conv = await db.get(Conversation, conv_id)
    if conv is not None:
        await db.delete(conv)
        await db.commit()
    return {"ok": True, "id": conv_id}


@router.post("/{conv_id}/start", response_model=RuntimeResponse)
async def start_conversation_runtime(
    conv_id: str,
    _admin: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> RuntimeResponse:
    conv = await db.get(Conversation, conv_id)
    if conv is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Conversation not found: {conv_id}",
        )

    if conv.active_runtime_id:
        existing = await db.get(RuntimeInstance, conv.active_runtime_id)
        if existing is not None and existing.status in (
            "provisioning",
            "waiting_drive_auth",
            "launching_notebook",
            "running",
        ):
            acc = await db.get(ColabAccount, existing.account_id)
            return _to_runtime_response(existing, acc.name if acc else "")

    launch_req = RuntimeLaunchRequest(
        account_id=conv.account_id,
        notebook_id=conv.notebook_id,
        preset_id=conv.preset_id,
        conversation_id=conv.id,
        gpu_type=conv.gpu_type,
        mount_drive=conv.mount_drive,
        subdomain=conv.subdomain,
        params=_safe_parse_params(conv.params_json),
    )
    try:
        runtime = await orchestrator.launch_runtime(db, launch_req)
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc

    acc = await db.get(ColabAccount, runtime.account_id)
    return _to_runtime_response(runtime, acc.name if acc else "")


@router.post("/{conv_id}/stop", response_model=ConversationResponse)
async def stop_conversation_runtime(
    conv_id: str,
    _admin: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> ConversationResponse:
    conv = await db.get(Conversation, conv_id)
    if conv is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Conversation not found: {conv_id}",
        )
    if conv.active_runtime_id:
        rt = await db.get(RuntimeInstance, conv.active_runtime_id)
        if rt is not None and rt.status != "stopped":
            await orchestrator.stop_runtime(db, rt.id, reason="Stopped from conversation")
    conv = await db.get(Conversation, conv_id)
    assert conv is not None
    return await _to_conversation_response(db, conv)


@router.get("/{conv_id}/messages", response_model=List[ConversationMessageResponse])
async def list_conversation_messages(
    conv_id: str,
    _admin: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> List[ConversationMessageResponse]:
    conv = await db.get(Conversation, conv_id)
    if conv is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Conversation not found: {conv_id}",
        )
    result = await db.execute(
        select(ConversationMessage)
        .where(ConversationMessage.conversation_id == conv_id)
        .order_by(ConversationMessage.created_at.asc())
    )
    return [
        ConversationMessageResponse.model_validate(m)
        for m in result.scalars().all()
    ]


@router.post("/{conv_id}/chat", response_model=ConversationChatResponse)
async def chat_in_conversation(
    conv_id: str,
    req: ConversationChatRequest,
    _admin: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> ConversationChatResponse:
    conv = await db.get(Conversation, conv_id)
    if conv is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Conversation not found: {conv_id}",
        )

    runtime, auto_woke = await gateway_service.ensure_conversation_runtime(db, conv)

    user_msg = ConversationMessage(
        conversation_id=conv.id,
        role="user",
        content=req.message,
        account_id=conv.account_id,
        runtime_id=runtime.id,
    )
    db.add(user_msg)
    await db.commit()
    await db.refresh(user_msg)

    # Load recent message history for multi-turn context
    history_res = await db.execute(
        select(ConversationMessage)
        .where(ConversationMessage.conversation_id == conv.id)
        .order_by(ConversationMessage.created_at.desc())
        .limit(30)
    )
    recent_msgs = list(reversed(history_res.scalars().all()))
    messages_payload = [{"role": m.role, "content": m.content} for m in recent_msgs]

    t0 = time.perf_counter()
    completion = await gateway_service.forward_chat_completion(
        db=db,
        conversation=conv,
        runtime=runtime,
        payload={
            "model": conv.model_name,
            "messages": messages_payload,
            "temperature": req.temperature,
            "max_tokens": req.max_tokens,
        },
    )
    latency_ms = int((time.perf_counter() - t0) * 1000)

    choices = completion.get("choices") or []
    assistant_content = ""
    if choices and isinstance(choices[0], dict):
        msg_obj = choices[0].get("message") or {}
        if isinstance(msg_obj, dict):
            assistant_content = str(msg_obj.get("content") or "")

    assistant_msg = ConversationMessage(
        conversation_id=conv.id,
        role="assistant",
        content=assistant_content,
        account_id=conv.account_id,
        runtime_id=runtime.id,
        latency_ms=latency_ms,
    )
    db.add(assistant_msg)
    conv.updated_at = utcnow()
    await db.commit()
    await db.refresh(assistant_msg)

    return ConversationChatResponse(
        user_message=ConversationMessageResponse.model_validate(user_msg),
        assistant_message=ConversationMessageResponse.model_validate(assistant_msg),
        account_id=conv.account_id,
        runtime_id=runtime.id,
        auto_woke=auto_woke,
    )


# ---------- Text to speech (WebUI speech page) ----------


@router.get("/{conv_id}/speech/options", response_model=ConversationSpeechOptionsResponse)
async def conversation_speech_options(
    conv_id: str,
    _admin: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> ConversationSpeechOptionsResponse:
    """Speech models and voices offered by the conversation's TTS server (never wakes it)."""
    conv = await db.get(Conversation, conv_id)
    if conv is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Conversation not found: {conv_id}",
        )
    return await speech_service.get_speech_options(db, conv)


@router.post("/{conv_id}/speech")
async def conversation_speech(
    conv_id: str,
    req: ConversationSpeechRequest,
    _admin: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> Response:
    """Synthesize speech with the conversation's TTS server and return the audio bytes."""
    conv = await db.get(Conversation, conv_id)
    if conv is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Conversation not found: {conv_id}",
        )
    return await speech_service.synthesize_speech(db, conv, req)


@router.get("/{conv_id}/api-keys", response_model=List[VirtualApiKeyResponse])
async def list_conversation_api_keys(
    conv_id: str,
    _admin: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> List[VirtualApiKeyResponse]:
    conv = await db.get(Conversation, conv_id)
    if conv is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Conversation not found: {conv_id}",
        )
    result = await db.execute(
        select(VirtualApiKey)
        .where(VirtualApiKey.conversation_id == conv_id)
        .order_by(VirtualApiKey.created_at.desc())
    )
    keys = result.scalars().all()
    return [
        VirtualApiKeyResponse(
            id=k.id,
            name=k.name,
            key_prefix=k.key_prefix,
            conversation_id=k.conversation_id,
            account_id=k.account_id,
            is_active=k.is_active,
            last_used_at=k.last_used_at,
            created_at=k.created_at,
            plain_key=None,
            can_reveal=bool(k.encrypted_key),
        )
        for k in keys
    ]


@router.post(
    "/{conv_id}/api-keys",
    response_model=VirtualApiKeyResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_conversation_api_key(
    conv_id: str,
    req: VirtualApiKeyCreateRequest,
    _admin: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> VirtualApiKeyResponse:
    conv = await db.get(Conversation, conv_id)
    if conv is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Conversation not found: {conv_id}",
        )

    plain_key, key_prefix, key_hash = generate_virtual_api_key()
    vkey = VirtualApiKey(
        name=req.name.strip(),
        key_prefix=key_prefix,
        key_hash=key_hash,
        encrypted_key=encrypt_secret(plain_key),
        conversation_id=conv.id,
        account_id=conv.account_id,
        is_active=True,
    )
    db.add(vkey)
    await db.commit()
    await db.refresh(vkey)

    return VirtualApiKeyResponse(
        id=vkey.id,
        name=vkey.name,
        key_prefix=vkey.key_prefix,
        conversation_id=vkey.conversation_id,
        account_id=vkey.account_id,
        is_active=vkey.is_active,
        last_used_at=vkey.last_used_at,
        created_at=vkey.created_at,
        plain_key=plain_key,
        can_reveal=True,
    )


@router.post(
    "/{conv_id}/api-keys/{key_id}/reveal",
    response_model=VirtualApiKeyRevealResponse,
)
async def reveal_conversation_api_key(
    conv_id: str,
    key_id: str,
    _admin: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> VirtualApiKeyRevealResponse:
    result = await db.execute(
        select(VirtualApiKey).where(
            VirtualApiKey.id == key_id,
            VirtualApiKey.conversation_id == conv_id,
        )
    )
    vkey = result.scalar_one_or_none()
    if vkey is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Virtual API key not found: {key_id}",
        )
    if not vkey.encrypted_key:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="此旧密钥未启用加密保存，请重新生成一个新密钥以支持随时查看复用",
        )
    try:
        plain = decrypt_secret(vkey.encrypted_key)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc
    return VirtualApiKeyRevealResponse(id=vkey.id, name=vkey.name, plain_key=plain)


@router.delete("/{conv_id}/api-keys/{key_id}")
async def delete_conversation_api_key(
    conv_id: str,
    key_id: str,
    _admin: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, object]:
    result = await db.execute(
        select(VirtualApiKey).where(
            VirtualApiKey.id == key_id,
            VirtualApiKey.conversation_id == conv_id,
        )
    )
    vkey = result.scalar_one_or_none()
    if vkey is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Virtual API key not found: {key_id}",
        )

    await db.delete(vkey)
    await db.commit()
    return {"ok": True, "id": key_id}
