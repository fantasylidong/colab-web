"""Text-to-speech for the WebUI: discover what a conversation's TTS server offers and synthesize audio.

The public gateway route (``/gateway/v1/audio/speech``) serves API clients holding a virtual key; this
module backs the admin-facing speech page, which is scoped to a conversation instead.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import httpx
from fastapi import HTTPException, status
from fastapi.responses import Response
from sqlalchemy.ext.asyncio import AsyncSession

from pathlib import Path

from sqlalchemy import select

from ..config import get_settings
from ..models import Conversation, RuntimeInstance, SpeechClip
from ..schemas import (
    ConversationSpeechOptionsResponse,
    ConversationSpeechRequest,
    SpeechClipResponse,
    SpeechModelOption,
    SpeechVoiceOption,
)
from .gateway_protocols import mock_wav
from .gateway_service import UpstreamResponseError, gateway_service
from .notebook_engine import notebook_engine

SPEECH_FORMATS = ["mp3", "wav", "flac", "pcm"]
MAX_SAVED_CLIPS = 200
_MIME_EXTENSIONS = {
    "audio/mpeg": "mp3",
    "audio/mp3": "mp3",
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/wave": "wav",
    "audio/flac": "flac",
    "audio/x-flac": "flac",
    "audio/ogg": "ogg",
    "audio/opus": "opus",
    "audio/aac": "aac",
    "audio/pcm": "pcm",
    "audio/l16": "pcm",
}

# Voices bundled with Kokoro v1.0 (the Speaches station's default TTS model). The first letter of a
# voice is its language and the second its gender; the language of the voice decides how text is read.
_KOKORO_VOICE_NAMES = (
    "zf_xiaoxiao zf_xiaobei zf_xiaoni zf_xiaoyi zm_yunxi zm_yunjian zm_yunxia zm_yunyang "
    "af_heart af_alloy af_aoede af_bella af_jessica af_kore af_nicole af_nova af_river af_sarah af_sky "
    "am_adam am_echo am_eric am_fenrir am_liam am_michael am_onyx am_puck am_santa "
    "bf_alice bf_emma bf_isabella bf_lily bm_daniel bm_fable bm_george bm_lewis "
    "jf_alpha jf_gongitsune jf_nezumi jf_tebukuro jm_kumo "
    "ef_dora em_alex em_santa ff_siwis hf_alpha hf_beta hm_omega hm_psi if_sara im_nicola "
    "pf_dora pm_alex pm_santa"
).split()
_KOKORO_LANGUAGES = {
    "a": "en-us", "b": "en-gb", "j": "ja", "z": "zh", "e": "es", "f": "fr-fr", "h": "hi", "i": "it", "p": "pt-br",
}
_PREFERRED_DEFAULT_VOICES = ("zf_xiaoxiao", "af_heart")


def _kokoro_voices() -> List[SpeechVoiceOption]:
    return [
        SpeechVoiceOption(
            name=name,
            language=_KOKORO_LANGUAGES.get(name[0], ""),
            gender="female" if name[1] == "f" else "male",
        )
        for name in _KOKORO_VOICE_NAMES
    ]


def _notebook_meta(conversation: Conversation) -> tuple[str, List[str]]:
    try:
        nb = notebook_engine.get_notebook(conversation.notebook_id)
    except KeyError:
        return "", []
    return nb.service_type, list(nb.capabilities)


def _parse_voices(raw: Any) -> List[SpeechVoiceOption]:
    voices: List[SpeechVoiceOption] = []
    for item in raw if isinstance(raw, list) else []:
        if isinstance(item, str) and item:
            voices.append(SpeechVoiceOption(name=item))
        elif isinstance(item, dict) and (item.get("name") or item.get("id")):
            voices.append(
                SpeechVoiceOption(
                    name=str(item.get("name") or item.get("id")),
                    language=str(item.get("language") or ""),
                    gender=str(item.get("gender") or ""),
                )
            )
    return voices


def _parse_upstream_models(payload: Any) -> List[SpeechModelOption]:
    """Keep the entries of a /v1/models answer that are speech models."""
    items = payload.get("data") if isinstance(payload, dict) else payload
    models: List[SpeechModelOption] = []
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict) or not item.get("id"):
            continue
        task = str(item.get("task") or item.get("model_type") or "").lower()
        voices = _parse_voices(item.get("voices"))
        if voices or task in ("text-to-speech", "tts"):
            models.append(SpeechModelOption(id=str(item["id"]), voices=voices))
    return models


def _pick_default_voice(models: List[SpeechModelOption]) -> str:
    names = [voice.name for model in models for voice in model.voices]
    for preferred in _PREFERRED_DEFAULT_VOICES:
        if preferred in names:
            return preferred
    return names[0] if names else ""


async def get_speech_options(db: AsyncSession, conversation: Conversation) -> ConversationSpeechOptionsResponse:
    service_type, capabilities = _notebook_meta(conversation)
    runtime: Optional[RuntimeInstance] = None
    if conversation.active_runtime_id:
        runtime = await db.get(RuntimeInstance, conversation.active_runtime_id)
    running = runtime is not None and runtime.status == "running"

    models: List[SpeechModelOption] = []
    source = "defaults"
    if running and runtime is not None and not gateway_service.is_mock():
        # Listing is best effort and never wakes a stopped machine.
        payload = await gateway_service.fetch_upstream_json(runtime, "/v1/models")
        models = _parse_upstream_models(payload)
        if models:
            source = "upstream"

    default_model = models[0].id if models else ""
    if not models and service_type == "speaches":
        # Not running yet (or mock mode): offer what the station ships with by default.
        models = [SpeechModelOption(id="tts-1", voices=_kokoro_voices())]
        default_model = "tts-1"

    return ConversationSpeechOptionsResponse(
        conversation_id=conversation.id,
        service_type=service_type,
        supports_tts="tts" in capabilities,
        runtime_running=running,
        source=source,
        models=models,
        default_model=default_model,
        default_voice=_pick_default_voice(models),
        formats=SPEECH_FORMATS,
    )


def _readable_upstream_error(exc: UpstreamResponseError) -> str:
    try:
        data = json.loads(exc.body)
    except ValueError:
        data = None
    message = ""
    if isinstance(data, dict):
        error = data.get("error")
        if isinstance(error, dict):
            message = str(error.get("message") or "")
        message = message or str(data.get("detail") or data.get("message") or (error if isinstance(error, str) else ""))
    if not message:
        message = exc.body.decode("utf-8", errors="replace")[:300]
    return f"语音服务返回错误（HTTP {exc.status_code}）：{message}"


def _speech_dir() -> Path:
    path = get_settings().data_dir / "speech"
    path.mkdir(parents=True, exist_ok=True)
    return path


async def _save_clip(
    db: AsyncSession,
    conversation: Conversation,
    req: ConversationSpeechRequest,
    model: str,
    audio: bytes,
    mime_type: str,
    voice: str = "",
) -> SpeechClip:
    mime = (mime_type or "").split(";")[0].strip().lower()
    extension = _MIME_EXTENSIONS.get(mime, req.response_format)
    clip = SpeechClip(
        conversation_id=conversation.id,
        account_id=conversation.account_id,
        text=req.input,
        voice=voice or req.voice.strip(),
        model=model,
        mime_type=mime or "application/octet-stream",
        extension=extension,
        file_size_bytes=len(audio),
    )
    db.add(clip)
    await db.flush()
    path = _speech_dir() / f"{clip.id}.{extension}"
    path.write_bytes(audio)
    clip.file_path = str(path)

    # Keep disk use bounded: drop the oldest clips beyond the cap.
    stale = (
        await db.execute(select(SpeechClip).order_by(SpeechClip.created_at.desc()).offset(MAX_SAVED_CLIPS))
    ).scalars().all()
    for old in stale:
        _remove_file(old)
        await db.delete(old)
    await db.commit()
    await db.refresh(clip)
    return clip


def _remove_file(clip: SpeechClip) -> None:
    try:
        if clip.file_path:
            Path(clip.file_path).unlink(missing_ok=True)
    except OSError:
        pass


async def to_clip_response(db: AsyncSession, clip: SpeechClip) -> SpeechClipResponse:
    conversation = await db.get(Conversation, clip.conversation_id) if clip.conversation_id else None
    return SpeechClipResponse(
        id=clip.id,
        conversation_id=clip.conversation_id,
        conversation_title=conversation.title if conversation else "",
        text=clip.text,
        voice=clip.voice,
        model=clip.model,
        mime_type=clip.mime_type,
        extension=clip.extension,
        file_size_bytes=clip.file_size_bytes,
        created_at=clip.created_at,
    )


async def list_clips(db: AsyncSession, limit: int = 50) -> List[SpeechClipResponse]:
    clips = (
        await db.execute(select(SpeechClip).order_by(SpeechClip.created_at.desc()).limit(limit))
    ).scalars().all()
    return [await to_clip_response(db, clip) for clip in clips]


async def delete_clip(db: AsyncSession, clip: SpeechClip) -> None:
    _remove_file(clip)
    await db.delete(clip)
    await db.commit()


async def synthesize_speech(
    db: AsyncSession,
    conversation: Conversation,
    req: ConversationSpeechRequest,
) -> Response:
    """Wake the conversation's runtime if needed, synthesize the audio, save it and return it."""
    service_type, _capabilities = _notebook_meta(conversation)
    runtime, auto_woke = await gateway_service.ensure_conversation_runtime(db, conversation)
    headers = {
        "X-Colab-Runtime": runtime.session_name,
        "X-Colab-Auto-Woke": "true" if auto_woke else "false",
    }

    model = req.model.strip() or ("tts-1" if service_type == "speaches" else "")
    voice = req.voice.strip()
    if not voice and service_type == "speaches":
        # Speaches rejects a request without a voice (422 "Field required"); use the default the
        # speech page would have preselected.
        voice = (await get_speech_options(db, conversation)).default_voice or "af_heart"
    payload: Dict[str, Any] = {
        "input": req.input,
        "response_format": req.response_format,
        "speed": req.speed,
    }
    if model:
        payload["model"] = model
    if voice:
        payload["voice"] = voice

    if gateway_service.is_mock() or not gateway_service.resolve_upstream_url(runtime):
        audio, mime_type = mock_wav(req.input), "audio/wav"
    else:
        try:
            upstream = await gateway_service.passthrough(
                db,
                conversation,
                runtime,
                method="POST",
                candidate_paths=["/v1/audio/speech"],
                body=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                content_type="application/json",
                query="",
                trace_headers=headers,
            )
        except UpstreamResponseError as exc:
            # An upstream 401/403 concerns the runtime's service key, not the admin session: it must
            # not reach the WebUI as an authentication failure of its own.
            code = exc.status_code if exc.status_code not in (401, 403) else status.HTTP_502_BAD_GATEWAY
            raise HTTPException(status_code=code, detail=_readable_upstream_error(exc)) from exc
        # The whole clip is needed to store it, so the stream is collected here. A server that fails
        # while synthesizing has already sent its 200 header and simply cuts the stream off.
        try:
            audio = b"".join([chunk async for chunk in upstream.body_iterator])
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=(
                    "语音服务在合成过程中中断（常见原因：该音色不支持这段文字的语言，或服务端出错，"
                    f"详见机器日志）：{type(exc).__name__}"
                ),
            ) from exc
        mime_type = upstream.media_type or "application/octet-stream"
        if not audio:
            raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail="语音服务返回了空的音频")

    clip = await _save_clip(db, conversation, req, model, audio, mime_type, voice)
    headers["X-Speech-Clip-Id"] = clip.id
    return Response(content=audio, media_type=mime_type, headers=headers)
