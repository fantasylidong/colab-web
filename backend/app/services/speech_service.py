"""Text-to-speech for the WebUI: discover what a conversation's TTS server offers and synthesize audio.

The public gateway route (``/gateway/v1/audio/speech``) serves API clients holding a virtual key; this
module backs the admin-facing speech page, which is scoped to a conversation instead.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from fastapi import HTTPException, status
from fastapi.responses import Response
from sqlalchemy.ext.asyncio import AsyncSession

from ..models import Conversation, RuntimeInstance
from ..schemas import (
    ConversationSpeechOptionsResponse,
    ConversationSpeechRequest,
    SpeechModelOption,
    SpeechVoiceOption,
)
from .gateway_protocols import mock_wav
from .gateway_service import UpstreamResponseError, gateway_service
from .notebook_engine import notebook_engine

SPEECH_FORMATS = ["mp3", "wav", "flac", "pcm"]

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


async def synthesize_speech(
    db: AsyncSession,
    conversation: Conversation,
    req: ConversationSpeechRequest,
) -> Response:
    """Wake the conversation's runtime if needed and return the synthesized audio."""
    service_type, _capabilities = _notebook_meta(conversation)
    runtime, auto_woke = await gateway_service.ensure_conversation_runtime(db, conversation)
    headers = {
        "X-Colab-Runtime": runtime.session_name,
        "X-Colab-Auto-Woke": "true" if auto_woke else "false",
    }

    model = req.model.strip() or ("tts-1" if service_type == "speaches" else "")
    payload: Dict[str, Any] = {
        "input": req.input,
        "response_format": req.response_format,
        "speed": req.speed,
    }
    if model:
        payload["model"] = model
    if req.voice.strip():
        payload["voice"] = req.voice.strip()

    if gateway_service.is_mock() or not gateway_service.resolve_upstream_url(runtime):
        return Response(content=mock_wav(req.input), media_type="audio/wav", headers=headers)

    try:
        return await gateway_service.passthrough(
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
        # An upstream 401/403 concerns the runtime's service key, not the admin session: it must not
        # reach the WebUI as an authentication failure of its own.
        code = exc.status_code if exc.status_code not in (401, 403) else status.HTTP_502_BAD_GATEWAY
        raise HTTPException(status_code=code, detail=_readable_upstream_error(exc)) from exc
