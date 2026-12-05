"""Gateway behaviour against a *real* HTTP upstream (not the mock provider).

A tiny fake inference server runs on a local port; the runtime row is pointed at it and the provider
mode flipped to "real", so these tests cover the actual relay code: streamed SSE, binary audio,
multipart uploads, verbatim error envelopes, path fallbacks and the Anthropic -> OpenAI translation.
"""
from __future__ import annotations

import asyncio
import json
import socket
import threading
import time
from typing import Any, Dict, List

import httpx
import pytest
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from app.models import RuntimeInstance

from .test_gateway_multimodal import _bind_key, _sse_events


class FakeUpstream:
    """Minimal OpenAI-compatible server that records what the gateway sent it."""

    def __init__(self) -> None:
        self.requests: List[Dict[str, Any]] = []
        self.native_anthropic = False
        self.app = FastAPI()
        self._build_routes()
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        self.port = sock.getsockname()[1]
        sock.close()
        self.server = uvicorn.Server(
            uvicorn.Config(self.app, host="127.0.0.1", port=self.port, log_level="warning")
        )
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> None:
        self.thread.start()
        deadline = time.time() + 10
        while not self.server.started:
            if time.time() > deadline:
                raise RuntimeError("fake upstream did not start")
            time.sleep(0.02)

    def stop(self) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=10)

    def last(self, path: str) -> Dict[str, Any]:
        return [r for r in self.requests if r["path"] == path][-1]

    def _build_routes(self) -> None:
        app = self.app

        @app.middleware("http")
        async def record(request: Request, call_next):
            body = await request.body()
            entry: Dict[str, Any] = {
                "path": request.url.path,
                "query": request.url.query,
                "authorization": request.headers.get("authorization"),
                "content_type": request.headers.get("content-type", ""),
                "raw": body,
            }
            if "application/json" in entry["content_type"] and body:
                entry["json"] = json.loads(body)
            self.requests.append(entry)
            return await call_next(request)

        @app.get("/v1/models")
        async def models() -> Dict[str, Any]:
            return {
                "object": "list",
                "data": [
                    {"id": "real-model-a"},
                    {"id": "real-model-b"},
                    {
                        "id": "speaches-ai/Kokoro-82M-v1.0-ONNX",
                        "task": "text-to-speech",
                        "voices": [
                            {"name": "af_heart", "language": "en-us", "gender": "female"},
                            {"name": "zf_xiaoxiao", "language": "zh", "gender": "female"},
                        ],
                    },
                ],
            }

        @app.post("/v1/chat/completions")
        async def chat(request: Request) -> Response:
            body = await request.json()
            if body.get("model") == "missing-model":
                return JSONResponse(
                    status_code=404,
                    content={"error": {"message": "model 'missing-model' not found", "type": "not_found_error"}},
                )
            if body.get("stream"):

                async def gen():
                    for piece in ("Hel", "lo ", "from ", "upstream"):
                        chunk = {
                            "id": "chatcmpl-up",
                            "object": "chat.completion.chunk",
                            "model": body["model"],
                            "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                        }
                        yield f"data: {json.dumps(chunk)}\n\n".encode()
                        await asyncio.sleep(0.01)
                    yield b"data: [DONE]\n\n"

                return StreamingResponse(gen(), media_type="text/event-stream")

            message: Dict[str, Any] = {"role": "assistant", "content": f"echo:{body['model']}"}
            finish = "stop"
            if body.get("tools"):
                message = {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": body["tools"][0]["function"]["name"], "arguments": '{"city": "Paris"}'},
                        }
                    ],
                }
                finish = "tool_calls"
            return JSONResponse(
                {
                    "id": "chatcmpl-up",
                    "object": "chat.completion",
                    "model": body["model"],
                    "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16},
                }
            )

        @app.post("/v1/messages")
        async def messages(request: Request) -> Response:
            if not self.native_anthropic:
                return JSONResponse(status_code=404, content={"detail": "Not Found"})
            body = await request.json()
            if body.get("stream"):

                async def gen():
                    yield b'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_native"}}\n\n'
                    yield b'event: message_stop\ndata: {"type":"message_stop"}\n\n'

                return StreamingResponse(gen(), media_type="text/event-stream")
            return JSONResponse(
                {
                    "id": "msg_native",
                    "type": "message",
                    "role": "assistant",
                    "model": body["model"],
                    "content": [{"type": "text", "text": "native anthropic"}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 3, "output_tokens": 2},
                }
            )

        @app.post("/v1/embeddings")
        async def embeddings(request: Request) -> Response:
            body = await request.json()
            if "input" not in body:
                return JSONResponse(
                    status_code=422,
                    content={"error": {"message": "input is required", "type": "invalid_request_error"}},
                )
            return JSONResponse(
                {"object": "list", "model": body.get("model"), "data": [{"index": 0, "embedding": [0.1, 0.2]}]}
            )

        # Only the un-prefixed rerank route exists (Infinity / TEI / vLLM style).
        @app.post("/rerank")
        async def rerank(request: Request) -> Dict[str, Any]:
            body = await request.json()
            return {"results": [{"index": 0, "relevance_score": 0.9}], "model": body.get("model")}

        @app.post("/v1/audio/speech")
        async def speech(request: Request) -> Response:
            body = await request.json()
            if body.get("voice") == "no_such_voice":
                return JSONResponse(status_code=400, content={"detail": "Voice 'no_such_voice' is not supported."})
            if body.get("voice") == "locked":
                return JSONResponse(status_code=401, content={"detail": "Invalid API key"})
            if body.get("voice") == "breaks_midway":
                # Like Speaches when synthesis fails after the 200 header was sent: the connection
                # closes in the middle of a chunked body (written raw, as a crashing server leaves it).
                raise _CutConnection()
            return Response(
                content=b"ID3-fake-mp3-bytes",
                media_type="audio/mpeg",
                headers={"Content-Disposition": 'attachment; filename="speech.mp3"'},
            )

        @app.post("/v1/audio/transcriptions")
        async def transcriptions(request: Request) -> Dict[str, Any]:
            form = await request.form()
            upload = form["file"]
            return {"text": f"{upload.filename}:{len(await upload.read())}:{form.get('model')}"}

        @app.get("/custom/stream")
        async def custom_stream() -> Response:
            async def gen():
                for index in range(3):
                    yield f"line-{index}\n".encode()
                    await asyncio.sleep(0.01)

            return StreamingResponse(gen(), media_type="text/plain")


class _CutConnection(Exception):
    pass


class _TruncatingServer:
    """Answers every request with a 200 chunked body that is cut off before its final chunk."""

    def __init__(self) -> None:
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(8)
        self.port = self.sock.getsockname()[1]
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def _serve(self) -> None:
        while True:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            with conn:
                data = b""
                while b"\r\n\r\n" not in data:
                    chunk = conn.recv(65536)
                    if not chunk:
                        break
                    data += chunk
                head, _, rest = data.partition(b"\r\n\r\n")
                length = 0
                for line in head.split(b"\r\n"):
                    if line.lower().startswith(b"content-length:"):
                        length = int(line.split(b":", 1)[1])
                while len(rest) < length:
                    more = conn.recv(65536)
                    if not more:
                        break
                    rest += more
                payload = b"RIFF-partial-audio"
                conn.sendall(
                    b"HTTP/1.1 200 OK\r\ncontent-type: audio/wav\r\ntransfer-encoding: chunked\r\n\r\n"
                    + f"{len(payload):x}\r\n".encode() + payload + b"\r\n"
                )  # ...and no terminating 0-length chunk

    def close(self) -> None:
        self.sock.close()


@pytest.fixture
def upstream():
    fake = FakeUpstream()
    fake.start()
    yield fake
    fake.stop()


async def _real_runtime(client, admin_headers, db_session, test_settings, upstream, notebook, name, model_name=""):
    """Launch a (mock) runtime for a bound key, then point it at the fake upstream in real mode."""
    _account, conv, key = await _bind_key(client, admin_headers, notebook, name, model_name)
    woke = await client.post(
        "/gateway/v1/chat/completions",
        headers={"Authorization": f"Bearer {key}"},
        json={"messages": [{"role": "user", "content": "wake"}]},
    )
    assert woke.status_code == 200, woke.text
    session_name = woke.headers["X-Colab-Runtime"]

    from sqlalchemy import select

    runtime = (
        await db_session.execute(select(RuntimeInstance).where(RuntimeInstance.session_name == session_name))
    ).scalar_one()
    runtime.local_upstream_url = upstream.base_url
    await db_session.commit()
    await db_session.refresh(runtime)
    test_settings.colab_provider = "real"
    return key, runtime, conv


@pytest.mark.asyncio
async def test_real_upstream_chat_streaming_alias_resolution_and_errors(
    client: httpx.AsyncClient, admin_headers, db_session, test_settings, upstream: FakeUpstream
) -> None:
    key, runtime, _conv = await _real_runtime(
        client, admin_headers, db_session, test_settings, upstream, "Ollama_Multimodal_Station", "acct-real"
    )
    auth = {"Authorization": f"Bearer {key}"}

    # "default" resolves to the first model the upstream actually serves, and the upstream is
    # authenticated with the runtime's service key (never the caller's virtual key).
    plain = await client.post(
        "/gateway/v1/chat/completions",
        headers=auth,
        json={"model": "default", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert plain.status_code == 200, plain.text
    assert plain.json()["choices"][0]["message"]["content"] == "echo:real-model-a"
    assert plain.json()["x_colab_runtime"]["session_name"] == runtime.session_name
    sent = upstream.last("/v1/chat/completions")
    assert sent["authorization"] == f"Bearer {runtime.service_api_key}"
    assert key not in (sent["authorization"] or "")
    assert sent["json"]["stream"] is False

    # An explicit served model is passed through untouched
    explicit = await client.post(
        "/gateway/v1/chat/completions",
        headers=auth,
        json={"model": "real-model-b", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert explicit.json()["choices"][0]["message"]["content"] == "echo:real-model-b"

    # stream=true relays the upstream SSE byte stream
    streamed = await client.post(
        "/gateway/v1/chat/completions",
        headers=auth,
        json={"model": "real-model-b", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
    )
    assert streamed.status_code == 200
    assert streamed.headers["content-type"].startswith("text/event-stream")
    assert streamed.headers["X-Colab-Runtime"] == runtime.session_name
    events = _sse_events(streamed.text)
    assert events[-1][1] == "[DONE]"
    text = "".join(json.loads(d)["choices"][0]["delta"]["content"] for _, d in events[:-1])
    assert text == "Hello from upstream"
    assert upstream.last("/v1/chat/completions")["json"]["stream"] is True

    # Upstream errors come back verbatim (status + native error envelope), for both modes
    for stream in (False, True):
        failed = await client.post(
            "/gateway/v1/chat/completions",
            headers=auth,
            json={"model": "missing-model", "stream": stream, "messages": [{"role": "user", "content": "hi"}]},
        )
        assert failed.status_code == 404
        assert failed.json()["error"]["message"] == "model 'missing-model' not found"

    # /v1/models now advertises what the running upstream serves
    listed = [m["id"] for m in (await client.get("/gateway/v1/models", headers=auth)).json()["data"]]
    assert "real-model-a" in listed and "real-model-b" in listed


@pytest.mark.asyncio
async def test_real_upstream_anthropic_fallback_translation_and_native_passthrough(
    client: httpx.AsyncClient, admin_headers, db_session, test_settings, upstream: FakeUpstream
) -> None:
    key, runtime, _conv = await _real_runtime(
        client, admin_headers, db_session, test_settings, upstream, "Ollama_Multimodal_Station", "acct-anth"
    )
    headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
    payload = {
        "model": "real-model-a",
        "max_tokens": 64,
        "system": "Be brief.",
        "tools": [{"name": "get_weather", "description": "Weather", "input_schema": {"type": "object"}}],
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Weather in Paris? See photo."},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "QUJD"}},
                ],
            }
        ],
    }

    # Upstream has no /v1/messages (404) -> translated through /v1/chat/completions
    resp = await client.post("/gateway/v1/messages", headers=headers, json=payload)
    assert resp.status_code == 200, resp.text
    message = resp.json()
    assert message["type"] == "message" and message["stop_reason"] == "tool_use"
    tool_use = [b for b in message["content"] if b["type"] == "tool_use"][0]
    assert tool_use["name"] == "get_weather" and tool_use["input"] == {"city": "Paris"}
    assert message["usage"] == {"input_tokens": 12, "output_tokens": 4}

    translated = upstream.last("/v1/chat/completions")["json"]
    assert translated["messages"][0] == {"role": "system", "content": "Be brief."}
    assert translated["messages"][1]["content"][1]["image_url"]["url"] == "data:image/png;base64,QUJD"
    assert translated["tools"][0]["function"]["name"] == "get_weather"

    # The 404 is remembered: the next call does not probe /v1/messages again
    probes_before = len([r for r in upstream.requests if r["path"] == "/v1/messages"])
    streamed = await client.post("/gateway/v1/messages", headers=headers, json={**payload, "stream": True})
    assert streamed.status_code == 200 and streamed.headers["content-type"].startswith("text/event-stream")
    names = [n for n, _ in _sse_events(streamed.text)]
    assert names[0] == "message_start" and names[-1] == "message_stop"
    assert len([r for r in upstream.requests if r["path"] == "/v1/messages"]) == probes_before == 1

    # A different runtime whose upstream speaks Anthropic natively is relayed as-is
    upstream.native_anthropic = True
    test_settings.colab_provider = "mock"
    key2, _rt2, _conv2 = await _real_runtime(
        client, admin_headers, db_session, test_settings, upstream, "Ollama_Multimodal_Station", "acct-anth-native"
    )
    native = await client.post(
        "/gateway/v1/messages",
        headers={"x-api-key": key2},
        json={"model": "real-model-a", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]},
    )
    assert native.status_code == 200 and native.json()["content"][0]["text"] == "native anthropic"
    assert native.json()["x_colab_account"]["name"] == "acct-anth-native"
    native_stream = await client.post(
        "/gateway/v1/messages",
        headers={"x-api-key": key2},
        json={"model": "real-model-a", "max_tokens": 16, "stream": True, "messages": [{"role": "user", "content": "hi"}]},
    )
    assert "msg_native" in native_stream.text


@pytest.mark.asyncio
async def test_real_upstream_multimodal_passthrough_and_reverse_proxy(
    client: httpx.AsyncClient, admin_headers, db_session, test_settings, upstream: FakeUpstream
) -> None:
    key, runtime, _conv = await _real_runtime(
        client,
        admin_headers,
        db_session,
        test_settings,
        upstream,
        "Speaches_Audio_Station",
        "acct-media",
        model_name="bound-model",
    )
    auth = {"Authorization": f"Bearer {key}"}

    # Binary audio is relayed byte-for-byte with its content type
    speech = await client.post("/gateway/v1/audio/speech", headers=auth, json={"model": "tts-1", "input": "hi"})
    assert speech.status_code == 200 and speech.content == b"ID3-fake-mp3-bytes"
    assert speech.headers["content-type"] == "audio/mpeg"
    assert 'filename="speech.mp3"' in speech.headers["content-disposition"]
    assert upstream.last("/v1/audio/speech")["json"]["model"] == "tts-1"

    # Multipart uploads are forwarded untouched
    audio_bytes = b"RIFF" + b"\x00" * 2000
    stt = await client.post(
        "/gateway/v1/audio/transcriptions",
        headers=auth,
        data={"model": "whisper-1"},
        files={"file": ("call.wav", audio_bytes, "audio/wav")},
    )
    assert stt.status_code == 200, stt.text
    assert stt.json()["text"] == f"call.wav:{len(audio_bytes)}:whisper-1"
    assert upstream.last("/v1/audio/transcriptions")["authorization"] == f"Bearer {runtime.service_api_key}"

    # A missing / "default" model falls back to the conversation's model label
    emb = await client.post("/gateway/v1/embeddings", headers=auth, json={"model": "default", "input": "x"})
    assert emb.status_code == 200 and emb.json()["model"] == "bound-model"

    # Upstream validation errors are relayed verbatim
    bad = await client.post("/gateway/v1/embeddings", headers=auth, json={"model": "m"})
    assert bad.status_code == 422 and bad.json()["error"]["message"] == "input is required"

    # /v1/rerank is absent upstream (404) -> the gateway retries the un-prefixed /rerank
    rerank = await client.post(
        "/gateway/v1/rerank", headers=auth, json={"model": "r", "query": "q", "documents": ["d"]}
    )
    assert rerank.status_code == 200 and rerank.json()["results"][0]["relevance_score"] == 0.9

    # Raw reverse proxy: streams the body and never forwards the caller's credential
    proxied = await client.get(
        f"/gateway/proxy/{runtime.session_name}/custom/stream?token={key}&keep=1"
    )
    assert proxied.status_code == 200 and proxied.text == "line-0\nline-1\nline-2\n"
    seen = upstream.last("/custom/stream")
    assert seen["authorization"] == f"Bearer {runtime.service_api_key}"
    assert seen["query"] == "keep=1"


@pytest.mark.asyncio
async def test_real_upstream_speech_page_options_and_synthesis(
    client: httpx.AsyncClient, admin_headers, db_session, test_settings, upstream: FakeUpstream
) -> None:
    _key, runtime, conv = await _real_runtime(
        client, admin_headers, db_session, test_settings, upstream, "Speaches_Audio_Station", "acct-tts"
    )
    base = f"/api/conversations/{conv['id']}/speech"

    # Options come from the running server: only speech models, with their voices.
    options = (await client.get(f"{base}/options", headers=admin_headers)).json()
    assert options["supports_tts"] is True and options["runtime_running"] is True
    assert options["source"] == "upstream"
    assert [m["id"] for m in options["models"]] == ["speaches-ai/Kokoro-82M-v1.0-ONNX"]
    assert options["default_model"] == "speaches-ai/Kokoro-82M-v1.0-ONNX"
    assert options["default_voice"] == "zf_xiaoxiao"  # a Chinese voice is preferred when available
    assert {v["name"]: v["language"] for v in options["models"][0]["voices"]}["zf_xiaoxiao"] == "zh"

    speech = await client.post(
        base,
        headers=admin_headers,
        json={"input": "你好，世界", "model": options["default_model"], "voice": "zf_xiaoxiao", "speed": 1.25},
    )
    assert speech.status_code == 200, speech.text
    assert speech.content == b"ID3-fake-mp3-bytes" and speech.headers["content-type"] == "audio/mpeg"
    assert speech.headers["X-Colab-Runtime"] == runtime.session_name
    sent = upstream.last("/v1/audio/speech")
    assert sent["json"] == {
        "input": "你好，世界",
        "response_format": "mp3",
        "speed": 1.25,
        "model": "speaches-ai/Kokoro-82M-v1.0-ONNX",
        "voice": "zf_xiaoxiao",
    }
    assert sent["authorization"] == f"Bearer {runtime.service_api_key}"

    # A blank model falls back to the station's alias instead of the WebUI's "default" label, and a
    # blank voice to the page's default (seen on Speaches: no voice -> 422 "Field required").
    await client.post(base, headers=admin_headers, json={"input": "hi"})
    assert upstream.last("/v1/audio/speech")["json"]["model"] == "tts-1"
    assert upstream.last("/v1/audio/speech")["json"]["voice"] == "zf_xiaoxiao"

    # The server's own explanation reaches the page...
    bad_voice = await client.post(base, headers=admin_headers, json={"input": "hi", "voice": "no_such_voice"})
    assert bad_voice.status_code == 400 and "no_such_voice" in bad_voice.json()["detail"]
    # ...but an upstream auth failure is not presented as the admin's own session expiring.
    locked = await client.post(base, headers=admin_headers, json={"input": "hi", "voice": "locked"})
    assert locked.status_code == 502 and "Invalid API key" in locked.json()["detail"]

    # A stream cut off mid-way is reported as an upstream failure, and nothing is saved.
    clips_before = len((await client.get("/api/speech/clips", headers=admin_headers)).json())
    truncating = _TruncatingServer()
    original_upstream = runtime.local_upstream_url
    try:
        runtime.local_upstream_url = f"http://127.0.0.1:{truncating.port}"
        await db_session.commit()
        cut = await client.post(base, headers=admin_headers, json={"input": "你好", "voice": "zf_xiaoxiao"})
    finally:
        runtime.local_upstream_url = original_upstream
        await db_session.commit()
        truncating.close()
    assert cut.status_code == 502, (cut.status_code, cut.content[:120])
    assert "中断" in cut.json()["detail"]
    assert len((await client.get("/api/speech/clips", headers=admin_headers)).json()) == clips_before

    assert (await client.post(base, json={"input": "hi"})).status_code == 401
    assert (await client.post(base, headers=admin_headers, json={"input": ""})).status_code == 422
    assert (await client.post(base, headers=admin_headers, json={"input": "hi", "speed": 9})).status_code == 422
    missing = await client.post("/api/conversations/nope/speech", headers=admin_headers, json={"input": "hi"})
    assert missing.status_code == 404


@pytest.mark.asyncio
async def test_default_alias_skips_embedding_models_listed_first(
    client: httpx.AsyncClient, admin_headers, db_session, test_settings, upstream: FakeUpstream
) -> None:
    """Seen on Ollama: /v1/models listed "nomic-embed-text:latest" before "gemma3:12b", so a chat
    request for "default" was sent to the embedder and rejected."""
    from app.services.gateway_service import _looks_like_non_chat_model, gateway_service

    key, runtime, _conv = await _real_runtime(
        client, admin_headers, db_session, test_settings, upstream, "Ollama_Multimodal_Station", "acct-order"
    )
    gateway_service._model_cache[runtime.id] = (
        float("inf"),
        ["nomic-embed-text:latest", "bge-reranker-v2-m3", "gemma3:12b", "llama3.2:3b"],
    )
    try:
        resp = await client.post(
            "/gateway/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": "default", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert resp.status_code == 200, resp.text
        assert upstream.last("/v1/chat/completions")["json"]["model"] == "gemma3:12b"

        # An explicit model name is still sent as-is, even an embedding one.
        await client.post(
            "/gateway/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": "nomic-embed-text:latest", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert upstream.last("/v1/chat/completions")["json"]["model"] == "nomic-embed-text:latest"

        # Seen on Ollama: /v1/responses ("model is required") and /v1/completions ("model ''
        # not found") reject a missing model, so "default" must resolve there too.
        for path, body in (
            ("/v1/responses", {"model": "default", "input": "hi"}),
            ("/v1/completions", {"model": "default", "prompt": "hi"}),
        ):
            await client.post(path, headers={"Authorization": f"Bearer {key}"}, json=body)
            assert upstream.last(path)["json"]["model"] == "gemma3:12b", path
        # Model-specific endpoints keep leaving "default" to the upstream.
        await client.post(
            "/v1/embeddings", headers={"Authorization": f"Bearer {key}"}, json={"model": "default", "input": "x"}
        )
        assert "model" not in upstream.last("/v1/embeddings")["json"]
    finally:
        gateway_service._model_cache.pop(runtime.id, None)

    assert _looks_like_non_chat_model("BAAI/bge-m3") and _looks_like_non_chat_model("Systran/faster-whisper-large-v3")
    assert not _looks_like_non_chat_model("qwen3:8b") and not _looks_like_non_chat_model("gemma3:12b")
