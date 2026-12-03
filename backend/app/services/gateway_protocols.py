"""Pure protocol helpers for the AI gateway: Anthropic <-> OpenAI translation, SSE framing, mock media.

Everything here is side-effect free so it can be unit-tested without a runtime.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import re
import struct
import time
import uuid
import wave
import zlib
from typing import Any, Dict, Iterator, List, Optional

# --------------------------------------------------------------------------------------
# Token estimation (used only where the upstream cannot count for us)
# --------------------------------------------------------------------------------------


def _iter_text(obj: Any) -> Iterator[str]:
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for key, value in obj.items():
            # Skip inline media payloads: they are not text tokens.
            if key in ("data", "b64_json") and isinstance(value, str) and len(value) > 256:
                continue
            if key == "url" and isinstance(value, str) and value.startswith("data:"):
                continue
            yield from _iter_text(value)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            yield from _iter_text(item)


def estimate_tokens(obj: Any) -> int:
    """Rough token estimate: ~4 chars per token for Latin text, ~1.5 chars for CJK."""
    total = 0.0
    for text in _iter_text(obj):
        cjk = len(re.findall(r"[　-鿿가-힯]", text))
        total += cjk / 1.5 + (len(text) - cjk) / 4.0
    return max(1, int(math.ceil(total)))


# --------------------------------------------------------------------------------------
# Anthropic Messages  ->  OpenAI Chat Completions (request)
# --------------------------------------------------------------------------------------


def _system_to_text(system: Any) -> str:
    if isinstance(system, str):
        return system
    if isinstance(system, list):
        parts = [
            str(block.get("text", ""))
            for block in system
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        return "\n\n".join(p for p in parts if p)
    return ""


def _image_block_to_openai(block: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    source = block.get("source")
    if not isinstance(source, dict):
        return None
    src_type = source.get("type")
    if src_type == "base64" and source.get("data"):
        media_type = source.get("media_type") or "image/png"
        return {
            "type": "image_url",
            "image_url": {"url": f"data:{media_type};base64,{source['data']}"},
        }
    if src_type == "url" and source.get("url"):
        return {"type": "image_url", "image_url": {"url": str(source["url"])}}
    return None


def _tool_result_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for block in content:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "text":
                parts.append(str(block.get("text", "")))
            elif block.get("type") == "image":
                parts.append("[image omitted]")
        return "\n".join(parts)
    if content is None:
        return ""
    return json.dumps(content, ensure_ascii=False)


def anthropic_to_openai_request(payload: Dict[str, Any], system_default: str = "") -> Dict[str, Any]:
    """Translate an Anthropic /v1/messages body into an OpenAI /v1/chat/completions body.

    Preserves multimodal image blocks, tool definitions, tool calls and tool results.
    """
    oai_messages: List[Dict[str, Any]] = []
    system_text = _system_to_text(payload.get("system")) or system_default
    if system_text:
        oai_messages.append({"role": "system", "content": system_text})

    for msg in payload.get("messages") or []:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if isinstance(content, str):
            oai_messages.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            continue

        parts: List[Dict[str, Any]] = []
        tool_calls: List[Dict[str, Any]] = []
        tool_results: List[Dict[str, Any]] = []
        for block in content:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "text":
                parts.append({"type": "text", "text": str(block.get("text", ""))})
            elif btype == "image":
                converted = _image_block_to_openai(block)
                if converted:
                    parts.append(converted)
            elif btype == "tool_use":
                tool_calls.append(
                    {
                        "id": str(block.get("id") or f"call_{uuid.uuid4().hex[:16]}"),
                        "type": "function",
                        "function": {
                            "name": str(block.get("name", "")),
                            "arguments": json.dumps(block.get("input") or {}, ensure_ascii=False),
                        },
                    }
                )
            elif btype == "tool_result":
                tool_results.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(block.get("tool_use_id", "")),
                        "content": _tool_result_to_text(block.get("content")),
                    }
                )
            # thinking / redacted_thinking / document blocks have no chat-completions equivalent.

        if role == "assistant":
            text = "".join(p["text"] for p in parts if p.get("type") == "text")
            entry: Dict[str, Any] = {"role": "assistant", "content": text or None}
            if tool_calls:
                entry["tool_calls"] = tool_calls
            if text or tool_calls:
                oai_messages.append(entry)
        else:
            # Tool results must directly follow the assistant tool_calls turn.
            oai_messages.extend(tool_results)
            if parts:
                only_text = all(p.get("type") == "text" for p in parts)
                oai_messages.append(
                    {
                        "role": role,
                        "content": "\n".join(p["text"] for p in parts) if only_text else parts,
                    }
                )

    body: Dict[str, Any] = {"messages": oai_messages}
    if payload.get("model"):
        body["model"] = payload["model"]
    for src, dst in (
        ("max_tokens", "max_tokens"),
        ("temperature", "temperature"),
        ("top_p", "top_p"),
        ("stop_sequences", "stop"),
    ):
        if payload.get(src) is not None:
            body[dst] = payload[src]

    tools = payload.get("tools")
    if isinstance(tools, list) and tools:
        oai_tools = [
            {
                "type": "function",
                "function": {
                    "name": str(tool.get("name", "")),
                    "description": str(tool.get("description", "")),
                    "parameters": tool.get("input_schema") or {"type": "object", "properties": {}},
                },
            }
            for tool in tools
            # Server-side tools (web_search etc.) carry a "type" and no input_schema: not translatable.
            if isinstance(tool, dict) and tool.get("name") and "input_schema" in tool
        ]
        if oai_tools:
            body["tools"] = oai_tools
            choice = payload.get("tool_choice")
            if isinstance(choice, dict):
                ctype = choice.get("type")
                if ctype == "any":
                    body["tool_choice"] = "required"
                elif ctype == "tool" and choice.get("name"):
                    body["tool_choice"] = {
                        "type": "function",
                        "function": {"name": str(choice["name"])},
                    }
                elif ctype == "none":
                    body["tool_choice"] = "none"
                elif ctype == "auto":
                    body["tool_choice"] = "auto"
    return body


# --------------------------------------------------------------------------------------
# OpenAI Chat Completions  ->  Anthropic Messages (response)
# --------------------------------------------------------------------------------------

_FINISH_TO_STOP_REASON = {
    "stop": "end_turn",
    "length": "max_tokens",
    "tool_calls": "tool_use",
    "function_call": "tool_use",
    "content_filter": "refusal",
}


def openai_to_anthropic_response(oai: Dict[str, Any], model: str) -> Dict[str, Any]:
    choices = oai.get("choices") or [{}]
    choice = choices[0] if isinstance(choices[0], dict) else {}
    message = choice.get("message") or {}
    content_blocks: List[Dict[str, Any]] = []

    text = message.get("content")
    if isinstance(text, list):  # some servers return content parts
        text = "".join(
            str(p.get("text", "")) for p in text if isinstance(p, dict) and p.get("type") == "text"
        )
    if text:
        content_blocks.append({"type": "text", "text": str(text)})

    for call in message.get("tool_calls") or []:
        if not isinstance(call, dict):
            continue
        fn = call.get("function") or {}
        raw_args = fn.get("arguments") or "{}"
        try:
            parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        except json.JSONDecodeError:
            parsed_args = {"_raw_arguments": raw_args}
        if not isinstance(parsed_args, dict):
            parsed_args = {"value": parsed_args}
        content_blocks.append(
            {
                "type": "tool_use",
                "id": str(call.get("id") or f"toolu_{uuid.uuid4().hex[:20]}"),
                "name": str(fn.get("name", "")),
                "input": parsed_args,
            }
        )

    if not content_blocks:
        content_blocks.append({"type": "text", "text": ""})

    usage = oai.get("usage") or {}
    has_tool_use = any(b["type"] == "tool_use" for b in content_blocks)
    stop_reason = _FINISH_TO_STOP_REASON.get(str(choice.get("finish_reason") or "stop"), "end_turn")
    if has_tool_use:
        stop_reason = "tool_use"
    return {
        "id": f"msg_{uuid.uuid4().hex[:24]}",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content_blocks,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {
            "input_tokens": int(usage.get("prompt_tokens") or 0),
            "output_tokens": int(usage.get("completion_tokens") or 0),
        },
    }


# --------------------------------------------------------------------------------------
# SSE framing for clients that asked for stream=true when only a full response exists
# --------------------------------------------------------------------------------------


def _chunk_text(text: str, size: int = 48) -> List[str]:
    return [text[i : i + size] for i in range(0, len(text), size)] or [""]


def _sse(data: Any, event: Optional[str] = None) -> bytes:
    payload = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)
    prefix = f"event: {event}\n" if event else ""
    return f"{prefix}data: {payload}\n\n".encode("utf-8")


def anthropic_message_to_sse(message: Dict[str, Any]) -> Iterator[bytes]:
    """Replay a complete Anthropic message as the official streaming event sequence."""
    usage = message.get("usage") or {}
    start_message = {
        k: v for k, v in message.items() if k not in ("content", "stop_reason", "stop_sequence", "usage")
    }
    start_message.update(
        {
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {"input_tokens": int(usage.get("input_tokens") or 0), "output_tokens": 0},
        }
    )
    yield _sse({"type": "message_start", "message": start_message}, "message_start")

    for index, block in enumerate(message.get("content") or []):
        btype = block.get("type")
        if btype == "tool_use":
            start_block = {"type": "tool_use", "id": block.get("id"), "name": block.get("name"), "input": {}}
            yield _sse(
                {"type": "content_block_start", "index": index, "content_block": start_block},
                "content_block_start",
            )
            yield _sse(
                {
                    "type": "content_block_delta",
                    "index": index,
                    "delta": {
                        "type": "input_json_delta",
                        "partial_json": json.dumps(block.get("input") or {}, ensure_ascii=False),
                    },
                },
                "content_block_delta",
            )
        else:
            yield _sse(
                {
                    "type": "content_block_start",
                    "index": index,
                    "content_block": {"type": "text", "text": ""},
                },
                "content_block_start",
            )
            for piece in _chunk_text(str(block.get("text", ""))):
                if piece:
                    yield _sse(
                        {
                            "type": "content_block_delta",
                            "index": index,
                            "delta": {"type": "text_delta", "text": piece},
                        },
                        "content_block_delta",
                    )
        yield _sse({"type": "content_block_stop", "index": index}, "content_block_stop")

    yield _sse(
        {
            "type": "message_delta",
            "delta": {
                "stop_reason": message.get("stop_reason") or "end_turn",
                "stop_sequence": message.get("stop_sequence"),
            },
            "usage": {"output_tokens": int(usage.get("output_tokens") or 0)},
        },
        "message_delta",
    )
    yield _sse({"type": "message_stop"}, "message_stop")


def openai_completion_to_sse(completion: Dict[str, Any], include_usage: bool = False) -> Iterator[bytes]:
    """Replay a complete chat.completion as chat.completion.chunk events terminated by [DONE]."""
    base = {
        "id": completion.get("id") or f"chatcmpl-{uuid.uuid4().hex[:20]}",
        "object": "chat.completion.chunk",
        "created": completion.get("created") or int(time.time()),
        "model": completion.get("model") or "default",
    }
    choice = (completion.get("choices") or [{}])[0]
    message = choice.get("message") or {}

    def chunk(delta: Dict[str, Any], finish_reason: Optional[str] = None) -> bytes:
        return _sse({**base, "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]})

    yield chunk({"role": "assistant", "content": ""})
    for piece in _chunk_text(str(message.get("content") or "")):
        if piece:
            yield chunk({"content": piece})
    if message.get("tool_calls"):
        yield chunk(
            {
                "tool_calls": [
                    {**call, "index": idx} for idx, call in enumerate(message["tool_calls"])
                ]
            }
        )
    yield chunk({}, str(choice.get("finish_reason") or "stop"))
    if include_usage and completion.get("usage"):
        yield _sse({**base, "choices": [], "usage": completion["usage"]})
    yield _sse("[DONE]")


# --------------------------------------------------------------------------------------
# Mock payloads (COLAB_PROVIDER=mock): deterministic, dependency-free stand-ins
# --------------------------------------------------------------------------------------


def _as_list(value: Any) -> List[Any]:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def mock_embeddings(payload: Dict[str, Any], model: str) -> Dict[str, Any]:
    inputs = _as_list(payload.get("input"))
    try:
        dims = int(payload.get("dimensions") or 16)
    except (TypeError, ValueError):
        dims = 16
    dims = max(1, min(dims, 4096))
    as_b64 = str(payload.get("encoding_format") or "float").lower() == "base64"

    data: List[Dict[str, Any]] = []
    for index, item in enumerate(inputs):
        seed = hashlib.sha256(json.dumps(item, ensure_ascii=False, sort_keys=True).encode("utf-8")).digest()
        raw: List[float] = []
        counter = 0
        while len(raw) < dims:
            block = hashlib.sha256(seed + counter.to_bytes(4, "big")).digest()
            raw.extend((b - 127.5) / 127.5 for b in block)
            counter += 1
        vec = raw[:dims]
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        vec = [round(v / norm, 6) for v in vec]
        embedding: Any = vec
        if as_b64:
            embedding = base64.b64encode(struct.pack(f"<{len(vec)}f", *vec)).decode("ascii")
        data.append({"object": "embedding", "index": index, "embedding": embedding})

    tokens = estimate_tokens(inputs)
    return {
        "object": "list",
        "data": data,
        "model": model,
        "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
    }


def _tokenize_words(text: str) -> set:
    return set(re.findall(r"[a-z0-9]+|[一-鿿]", str(text).lower()))


def mock_rerank(payload: Dict[str, Any], model: str) -> Dict[str, Any]:
    query_words = _tokenize_words(payload.get("query", ""))
    documents = _as_list(payload.get("documents"))
    scored: List[Dict[str, Any]] = []
    for index, doc in enumerate(documents):
        text = doc.get("text", "") if isinstance(doc, dict) else str(doc)
        doc_words = _tokenize_words(text)
        overlap = len(query_words & doc_words)
        score = round(overlap / max(1, len(query_words | doc_words)), 6)
        entry: Dict[str, Any] = {"index": index, "relevance_score": score}
        if payload.get("return_documents", True):
            entry["document"] = {"text": text}
        scored.append(entry)
    scored.sort(key=lambda item: (-item["relevance_score"], item["index"]))
    top_n = payload.get("top_n")
    if isinstance(top_n, int) and top_n > 0:
        scored = scored[:top_n]
    tokens = estimate_tokens([payload.get("query", ""), documents])
    return {
        "id": f"rerank-{uuid.uuid4().hex[:20]}",
        "model": model,
        "results": scored,
        "usage": {"total_tokens": tokens},
    }


def mock_wav(text: str, sample_rate: int = 16000) -> bytes:
    """A short, valid mono 16-bit WAV tone whose length scales with the input text."""
    duration = max(0.25, min(3.0, len(text or "") * 0.03))
    frames = int(sample_rate * duration)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(
            b"".join(
                struct.pack("<h", int(6000 * math.sin(2 * math.pi * 440 * (i / sample_rate))))
                for i in range(frames)
            )
        )
    return buf.getvalue()


def mock_png(width: int = 8, height: int = 8, rgb: tuple = (86, 132, 255)) -> bytes:
    """A tiny valid solid-colour PNG (no imaging dependency required)."""

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    row = b"\x00" + bytes(rgb) * width
    raw = row * height
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )
