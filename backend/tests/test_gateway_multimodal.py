from __future__ import annotations

import base64
import json
from typing import Dict, Optional, Tuple

import httpx
import pytest

# These tests only use notebooks shipped in this repository, so they run on a standalone clone.


async def _create_account(client: httpx.AsyncClient, admin_headers: Dict[str, str], name: str) -> dict:
    resp = await client.post(
        "/api/accounts/import-adc",
        headers=admin_headers,
        json={
            "name": name,
            "email": f"{name}@colab.test",
            "tier": "pro_plus",
            "adc_json": json.dumps(
                {
                    "type": "authorized_user",
                    "client_id": f"client-{name}.apps.googleusercontent.com",
                    "client_secret": f"secret-{name}",
                    "refresh_token": f"1//refresh-{name}",
                }
            ),
        },
    )
    assert resp.status_code in (200, 201), resp.text
    return resp.json()


async def _bind_key(
    client: httpx.AsyncClient,
    admin_headers: Dict[str, str],
    notebook_id: str,
    name: str,
    model_name: str = "",
    account: Optional[dict] = None,
) -> Tuple[dict, dict, str]:
    """Create (or reuse) an account, a conversation bound to ``notebook_id`` and a virtual API key."""
    account = account or await _create_account(client, admin_headers, name)
    conv_resp = await client.post(
        "/api/conversations",
        headers=admin_headers,
        json={
            "title": f"{name} workspace",
            "account_id": account["id"],
            "notebook_id": notebook_id,
            "gpu_type": "T4",
            "mount_drive": False,
            "model_name": model_name,
            "auto_wake": True,
        },
    )
    assert conv_resp.status_code in (200, 201), conv_resp.text
    conv = conv_resp.json()
    key_resp = await client.post(
        f"/api/conversations/{conv['id']}/api-keys", headers=admin_headers, json={"name": f"{name}-key"}
    )
    assert key_resp.status_code in (200, 201), key_resp.text
    return account, conv, key_resp.json()["plain_key"]


def _sse_events(text: str) -> list:
    events = []
    for block in text.strip().split("\n\n"):
        name, data = None, None
        for line in block.split("\n"):
            if line.startswith("event: "):
                name = line[7:]
            elif line.startswith("data: "):
                data = line[6:]
        events.append((name, data))
    return events


@pytest.mark.asyncio
async def test_chat_and_messages_streaming_sse(client: httpx.AsyncClient, admin_headers: Dict[str, str]) -> None:
    account, _conv, key = await _bind_key(client, admin_headers, "Ollama_Multimodal_Station", "acct-llm", "gemma3:12b")
    auth = {"Authorization": f"Bearer {key}"}

    models = (await client.get("/gateway/v1/models", headers=auth)).json()
    assert "chat" in models["x_colab_capabilities"] and "vision" in models["x_colab_capabilities"]
    assert models["data"][0]["x_colab_service_type"] == "ollama"

    # OpenAI streaming: stream=true must answer text/event-stream chunks ending in [DONE]
    resp = await client.post(
        "/gateway/v1/chat/completions",
        headers=auth,
        json={
            "model": "default",
            "stream": True,
            "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": "streaming ping"}],
        },
    )
    assert resp.status_code == 200, resp.text
    assert resp.headers["content-type"].startswith("text/event-stream")
    assert resp.headers["X-Colab-Account"] == "acct-llm" and resp.headers["X-Colab-Auto-Woke"] == "true"
    events = _sse_events(resp.text)
    assert events[-1][1] == "[DONE]"
    chunks = [json.loads(data) for _, data in events[:-1]]
    assert all(c["object"] == "chat.completion.chunk" for c in chunks)
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])
    assert "streaming ping" in text and "acct-llm" in text
    # "default" is a gateway alias: it resolves to the conversation's model label.
    assert chunks[0]["model"] == "gemma3:12b"
    assert chunks[-1]["usage"]["total_tokens"] > 0

    # Non-streaming still returns a plain JSON completion
    plain = await client.post(
        "/gateway/v1/chat/completions",
        headers=auth,
        json={"messages": [{"role": "user", "content": "plain ping"}]},
    )
    assert plain.headers["content-type"].startswith("application/json")
    assert plain.json()["object"] == "chat.completion" and plain.json()["model"] == "gemma3:12b"

    # Anthropic streaming (what Claude Code sends)
    anth = await client.post(
        "/gateway/v1/messages",
        headers={"x-api-key": key, "anthropic-version": "2023-06-01"},
        json={
            "model": "gemma3:12b",
            "max_tokens": 128,
            "stream": True,
            "messages": [{"role": "user", "content": [{"type": "text", "text": "anthropic stream ping"}]}],
        },
    )
    assert anth.status_code == 200, anth.text
    assert anth.headers["content-type"].startswith("text/event-stream")
    anth_events = _sse_events(anth.text)
    names = [n for n, _ in anth_events]
    assert names[0] == "message_start" and names[-1] == "message_stop" and "content_block_delta" in names
    streamed = "".join(
        json.loads(d)["delta"]["text"] for n, d in anth_events if n == "content_block_delta"
    )
    assert "anthropic stream ping" in streamed

    # Token counting works and must not require a body the model would reject
    count = await client.post(
        "/gateway/v1/messages/count_tokens",
        headers={"x-api-key": key},
        json={"model": "gemma3:12b", "messages": [{"role": "user", "content": "count these tokens please"}]},
    )
    assert count.status_code == 200 and count.json()["input_tokens"] >= 1

    # Invalid JSON bodies are a client error, not a crash
    bad = await client.post(
        "/gateway/v1/chat/completions", headers={**auth, "Content-Type": "application/json"}, content=b"[1, 2"
    )
    assert bad.status_code == 400
    assert account["id"] == resp.headers["X-Colab-Account-Id"]


@pytest.mark.asyncio
async def test_embeddings_rerank_completions_and_responses(
    client: httpx.AsyncClient, admin_headers: Dict[str, str]
) -> None:
    _acc, _conv, key = await _bind_key(
        client, admin_headers, "Infinity_Embedding_Rerank_Station", "acct-rag", "BAAI/bge-m3"
    )
    auth = {"Authorization": f"Bearer {key}"}

    caps = (await client.get("/gateway/v1/models", headers=auth)).json()["x_colab_capabilities"]
    assert caps == ["embeddings", "rerank"]

    emb = await client.post(
        "/gateway/v1/embeddings", headers=auth, json={"input": ["alpha", "beta"], "dimensions": 12}
    )
    assert emb.status_code == 200, emb.text
    body = emb.json()
    assert body["object"] == "list" and body["model"] == "BAAI/bge-m3"
    assert [d["index"] for d in body["data"]] == [0, 1] and len(body["data"][0]["embedding"]) == 12
    assert emb.headers["X-Colab-Account"] == "acct-rag"

    b64 = await client.post(
        "/gateway/v1/embeddings", headers=auth, json={"input": "alpha", "dimensions": 4, "encoding_format": "base64"}
    )
    assert len(base64.b64decode(b64.json()["data"][0]["embedding"])) == 4 * 4  # float32

    rerank = await client.post(
        "/gateway/v1/rerank",
        headers=auth,
        json={
            "query": "deploy embedding model on colab",
            "documents": ["weather is nice today", "how to deploy an embedding model on colab gpu"],
        },
    )
    assert rerank.status_code == 200, rerank.text
    results = rerank.json()["results"]
    assert results[0]["index"] == 1 and results[0]["relevance_score"] > results[1]["relevance_score"]

    completion = await client.post(
        "/gateway/v1/completions", headers=auth, json={"model": "any", "prompt": "def add(a, b):"}
    )
    assert completion.status_code == 200 and completion.json()["object"] == "text_completion"
    assert "def add(a, b):" in completion.json()["choices"][0]["text"]

    responses = await client.post(
        "/gateway/v1/responses", headers=auth, json={"model": "any", "input": "responses api ping"}
    )
    assert responses.status_code == 200
    assert responses.json()["object"] == "response" and "responses api ping" in responses.json()["output_text"]

    for path in ("/gateway/v1/embeddings", "/gateway/v1/rerank", "/gateway/v1/audio/speech"):
        assert (await client.post(path, json={})).status_code == 401


@pytest.mark.asyncio
async def test_audio_speech_and_transcription(client: httpx.AsyncClient, admin_headers: Dict[str, str]) -> None:
    _acc, _conv, key = await _bind_key(client, admin_headers, "Speaches_Audio_Station", "acct-voice")
    auth = {"Authorization": f"Bearer {key}"}

    speech = await client.post(
        "/gateway/v1/audio/speech",
        headers=auth,
        json={"model": "tts-1", "voice": "af_heart", "input": "Hello from the gateway"},
    )
    assert speech.status_code == 200, speech.text
    assert speech.headers["content-type"] == "audio/wav"
    assert speech.content[:4] == b"RIFF" and speech.content[8:12] == b"WAVE"
    assert speech.headers["X-Colab-Account"] == "acct-voice"

    missing_input = await client.post("/gateway/v1/audio/speech", headers=auth, json={"model": "tts-1"})
    assert missing_input.status_code == 400

    stt = await client.post(
        "/gateway/v1/audio/transcriptions",
        headers=auth,
        data={"model": "whisper-1"},
        files={"file": ("meeting.wav", speech.content, "audio/wav")},
    )
    assert stt.status_code == 200, stt.text
    assert "meeting.wav" in stt.json()["text"] and "acct-voice" in stt.json()["text"]

    as_text = await client.post(
        "/gateway/v1/audio/transcriptions",
        headers=auth,
        data={"model": "whisper-1", "response_format": "text"},
        files={"file": ("memo.wav", speech.content, "audio/wav")},
    )
    assert as_text.headers["content-type"].startswith("text/plain") and "memo.wav" in as_text.text

    no_file = await client.post("/gateway/v1/audio/transcriptions", headers=auth, data={"model": "whisper-1"})
    assert no_file.status_code == 400


@pytest.mark.asyncio
async def test_non_comfy_image_route_is_forwarded_to_the_bound_server(
    client: httpx.AsyncClient, admin_headers: Dict[str, str]
) -> None:
    _acc, _conv, key = await _bind_key(client, admin_headers, "Xinference_AllInOne_Station", "acct-xinf")
    resp = await client.post(
        "/gateway/v1/images/generations",
        headers={"Authorization": f"Bearer {key}"},
        json={"model": "any-image-model", "prompt": "a lighthouse", "response_format": "b64_json"},
    )
    assert resp.status_code == 200, resp.text
    # Forwarded to the server itself (not queued as a ComfyUI Studio task)
    assert "x_studio_task_id" not in resp.json()
    assert base64.b64decode(resp.json()["data"][0]["b64_json"])[:8] == b"\x89PNG\r\n\x1a\n"
    assert resp.headers["X-Colab-Runtime"]


@pytest.mark.asyncio
async def test_video_api_lifecycle_and_signed_asset_download(
    client: httpx.AsyncClient, admin_headers: Dict[str, str]
) -> None:
    # Admin token + an account without any conversation => media routes use the ComfyUI Studio queue.
    account = await _create_account(client, admin_headers, "acct-video")
    auth = {**admin_headers, "X-Colab-Account": "acct-video"}

    created = await client.post(
        "/gateway/v1/videos",
        headers=auth,
        json={"model": "wan22-t2v-14b", "prompt": "a paper boat drifting down a rainy street", "seconds": "4", "size": "832x480"},
    )
    assert created.status_code == 200, created.text
    video = created.json()
    assert video["object"] == "video" and video["id"].startswith("video_")
    assert video["model"] == "wan22-t2v-14b" and video["status"] == "completed" and video["progress"] == 100
    assert video["size"] is not None and video["x_asset_ids"]

    fetched = await client.get(f"/gateway/v1/videos/{video['id']}", headers=auth)
    assert fetched.status_code == 200 and fetched.json()["id"] == video["id"]

    content = await client.get(f"/gateway/v1/videos/{video['id']}/content", headers=auth)
    assert content.status_code == 200 and len(content.content) > 0

    listing = await client.get("/gateway/v1/videos", headers=auth)
    assert [v["id"] for v in listing.json()["data"]] == [video["id"]]

    # Unknown model names fall back to the default video workflow instead of failing
    fallback = await client.post(
        "/gateway/v1/videos", headers=auth, json={"model": "sora-2", "prompt": "fallback"}
    )
    assert fallback.status_code == 200 and fallback.json()["model"] == "wan22-t2v-14b"

    assert (await client.post("/gateway/v1/videos", headers=auth, json={"model": "x"})).status_code == 400
    assert (await client.get("/gateway/v1/videos/video_does_not_exist", headers=auth)).status_code == 404
    assert (await client.get(f"/gateway/v1/videos/{video['id']}")).status_code == 401

    deleted = await client.delete(f"/gateway/v1/videos/{video['id']}", headers=auth)
    assert deleted.json() == {"id": video["id"], "object": "video.deleted", "deleted": True}

    # Image generation returns a signed, credential-free download link for locally stored artifacts
    image = await client.post(
        "/gateway/v1/images/generations", headers=auth, json={"prompt": "a red bicycle", "size": "512x512"}
    )
    assert image.status_code == 200, image.text
    url = image.json()["data"][0]["url"]
    assert url.startswith("http://test/gateway/v1/files/") and "sig=" in url
    path = url[len("http://test") :]
    download = await client.get(path)  # no Authorization header on purpose
    assert download.status_code == 200 and len(download.content) > 0

    tampered = path.replace("sig=", "sig=0")
    assert (await client.get(tampered)).status_code == 403
    expired = path.split("?")[0] + "?expires=1&sig=" + path.split("sig=")[1]
    assert (await client.get(expired)).status_code == 403
    assert account["id"]


@pytest.mark.asyncio
async def test_video_jobs_are_isolated_between_accounts(
    client: httpx.AsyncClient, admin_headers: Dict[str, str]
) -> None:
    account_one = await _create_account(client, admin_headers, "acct-one")
    account_two = await _create_account(client, admin_headers, "acct-two")

    created = await client.post(
        "/gateway/v1/videos",
        headers={**admin_headers, "X-Colab-Account": "acct-one"},
        json={"prompt": "private clip of account one"},
    )
    assert created.status_code == 200, created.text
    video_id = created.json()["id"]

    _a, _ca, key_one = await _bind_key(client, admin_headers, "hello_gpu_test", "acct-one", account=account_one)
    _b, _cb, key_two = await _bind_key(client, admin_headers, "hello_gpu_test", "acct-two", account=account_two)

    owner = {"Authorization": f"Bearer {key_one}"}
    stranger = {"Authorization": f"Bearer {key_two}"}
    assert (await client.get(f"/gateway/v1/videos/{video_id}", headers=owner)).status_code == 200
    assert (await client.get(f"/gateway/v1/videos/{video_id}/content", headers=owner)).status_code == 200

    # Another account's key sees the same 404 as for an unknown id, and cannot cancel the job.
    assert (await client.get(f"/gateway/v1/videos/{video_id}", headers=stranger)).status_code == 404
    assert (await client.get(f"/gateway/v1/videos/{video_id}/content", headers=stranger)).status_code == 404
    assert (await client.delete(f"/gateway/v1/videos/{video_id}", headers=stranger)).status_code == 404
    assert (await client.get("/gateway/v1/videos", headers=stranger)).json()["data"] == []
    assert [v["id"] for v in (await client.get("/gateway/v1/videos", headers=owner)).json()["data"]] == [video_id]


@pytest.mark.asyncio
async def test_speech_page_endpoints_in_mock_mode(client: httpx.AsyncClient, admin_headers: Dict[str, str]) -> None:
    _acc, conv, _key = await _bind_key(client, admin_headers, "Speaches_Audio_Station", "acct-speech-page")
    _acc2, llm_conv, _key2 = await _bind_key(client, admin_headers, "hello_gpu_test", "acct-no-tts")
    base = f"/api/conversations/{conv['id']}/speech"

    # Before the machine runs, the page still gets the voices the station ships with.
    options = (await client.get(f"{base}/options", headers=admin_headers)).json()
    assert options["supports_tts"] is True and options["runtime_running"] is False
    assert options["source"] == "defaults" and options["default_model"] == "tts-1"
    voices = {v["name"]: v for v in options["models"][0]["voices"]}
    assert options["default_voice"] == "zf_xiaoxiao"
    assert voices["zf_xiaoxiao"] == {"name": "zf_xiaoxiao", "language": "zh", "gender": "female"}
    assert voices["bm_george"] == {"name": "bm_george", "language": "en-gb", "gender": "male"}
    assert options["formats"] == ["mp3", "wav", "flac", "pcm"]

    # A notebook without speech synthesis is reported as such (the page uses this to filter).
    other = (
        await client.get(f"/api/conversations/{llm_conv['id']}/speech/options", headers=admin_headers)
    ).json()
    assert other["supports_tts"] is False and other["models"] == []

    # Synthesizing wakes the bound machine and returns playable audio.
    speech = await client.post(base, headers=admin_headers, json={"input": "你好，这是一段测试语音。", "voice": "zf_xiaoxiao"})
    assert speech.status_code == 200, speech.text
    assert speech.headers["content-type"] == "audio/wav" and speech.content[:4] == b"RIFF"
    assert speech.headers["X-Colab-Auto-Woke"] == "true"
    again = await client.post(base, headers=admin_headers, json={"input": "second clip"})
    assert again.headers["X-Colab-Auto-Woke"] == "false"

    assert (await client.get(f"{base}/options")).status_code == 401


@pytest.mark.asyncio
async def test_generated_speech_is_saved_and_can_be_replayed_and_deleted(
    client: httpx.AsyncClient, admin_headers: Dict[str, str], test_settings
) -> None:
    _acc, conv, _key = await _bind_key(client, admin_headers, "Speaches_Audio_Station", "acct-clips")
    base = f"/api/conversations/{conv['id']}/speech"

    first = await client.post(base, headers=admin_headers, json={"input": "第一条", "voice": "zf_xiaoxiao"})
    second = await client.post(base, headers=admin_headers, json={"input": "第二条", "model": "tts-1"})
    assert first.status_code == 200 and second.status_code == 200
    first_id = first.headers["X-Speech-Clip-Id"]

    clips = (await client.get("/api/speech/clips", headers=admin_headers)).json()
    assert [c["text"] for c in clips] == ["第二条", "第一条"]  # newest first
    saved = next(c for c in clips if c["id"] == first_id)
    assert saved["voice"] == "zf_xiaoxiao" and saved["model"] == "tts-1" and saved["extension"] == "wav"
    assert saved["conversation_title"] == conv["title"] and saved["file_size_bytes"] == len(first.content)

    # The stored file is exactly what was returned, and survives independently of the response.
    token = admin_headers["Authorization"].split(" ", 1)[1]
    audio = await client.get(f"/api/speech/clips/{first_id}/audio?token={token}")  # as an <audio> tag would
    assert audio.status_code == 200 and audio.content == first.content
    assert audio.headers["content-type"] == "audio/wav"
    assert audio.headers["content-disposition"].startswith("inline")
    download = await client.get(f"/api/speech/clips/{first_id}/audio?download=true", headers=admin_headers)
    assert download.headers["content-disposition"].startswith("attachment")
    assert list((test_settings.data_dir / "speech").glob(f"{first_id}.*"))

    assert (await client.get(f"/api/speech/clips/{first_id}/audio")).status_code == 401
    assert (await client.get("/api/speech/clips")).status_code == 401

    deleted = await client.delete(f"/api/speech/clips/{first_id}", headers=admin_headers)
    assert deleted.json() == {"deleted": True, "id": first_id}
    assert not list((test_settings.data_dir / "speech").glob(f"{first_id}.*"))
    assert (await client.get(f"/api/speech/clips/{first_id}/audio", headers=admin_headers)).status_code == 404
    assert [c["text"] for c in (await client.get("/api/speech/clips", headers=admin_headers)).json()] == ["第二条"]

    # A failed synthesis leaves nothing behind.
    assert (await client.post(base, headers=admin_headers, json={"input": ""})).status_code == 422
    assert len((await client.get("/api/speech/clips", headers=admin_headers)).json()) == 1


@pytest.mark.asyncio
async def test_request_during_a_slow_boot_gets_a_retryable_503(
    client: httpx.AsyncClient, admin_headers: Dict[str, str], db_session
) -> None:
    """A machine that is still loading its model answers 503 + Retry-After (which SDKs retry on by
    themselves) and no second machine is started."""
    from fastapi import HTTPException
    from sqlalchemy import select

    from app.models import Conversation, RuntimeInstance
    from app.services.gateway_service import gateway_service

    account, conv, _key = await _bind_key(client, admin_headers, "Ollama_Multimodal_Station", "acct-slow-boot")
    runtime = RuntimeInstance(
        session_name="cw-slow-boot",
        account_id=account["id"],
        notebook_id="Ollama_Multimodal_Station",
        gpu_type="T4",
        status="launching_notebook",
        service_type="ollama",
    )
    db_session.add(runtime)
    await db_session.flush()
    conversation = await db_session.get(Conversation, conv["id"])
    conversation.active_runtime_id = runtime.id
    await db_session.commit()

    with pytest.raises(HTTPException) as excinfo:
        await gateway_service.ensure_conversation_runtime(db_session, conversation, wait_timeout=0.2)
    assert excinfo.value.status_code == 503
    assert excinfo.value.headers == {"Retry-After": "30"}
    assert "still starting" in excinfo.value.detail

    runtimes = (
        await db_session.execute(select(RuntimeInstance).where(RuntimeInstance.account_id == account["id"]))
    ).scalars().all()
    assert len(runtimes) == 1


@pytest.mark.asyncio
async def test_gateway_is_also_served_at_the_root_v1_path(
    client: httpx.AsyncClient, admin_headers: Dict[str, str]
) -> None:
    """A deployment can be used as `https://host/v1`, the base URL OpenAI clients assume, and Anthropic
    clients (which append /v1/messages themselves) can use the bare host."""
    _acc, _conv, key = await _bind_key(client, admin_headers, "Ollama_Multimodal_Station", "acct-root", "gemma3:12b")
    auth = {"Authorization": f"Bearer {key}"}

    models = await client.get("/v1/models", headers=auth)
    assert models.status_code == 200 and models.json()["object"] == "list"

    chat = await client.post(
        "/v1/chat/completions", headers=auth, json={"messages": [{"role": "user", "content": "root path ping"}]}
    )
    assert chat.status_code == 200 and "root path ping" in chat.json()["choices"][0]["message"]["content"]
    assert chat.headers["X-Colab-Account"] == "acct-root"

    messages = await client.post(
        "/v1/messages",
        headers={"x-api-key": key, "anthropic-version": "2023-06-01"},
        json={"model": "default", "max_tokens": 32, "messages": [{"role": "user", "content": "hi"}]},
    )
    assert messages.status_code == 200 and messages.json()["type"] == "message"

    emb = await client.post("/v1/embeddings", headers=auth, json={"input": "x"})
    assert emb.status_code == 200

    # Same authentication as the /gateway/v1 copy, and unknown /v1 paths are API 404s, not the SPA.
    assert (await client.get("/v1/models")).status_code == 401
    missing = await client.get("/v1/does-not-exist", headers=auth)
    assert missing.status_code in (404, 405) and "text/html" not in missing.headers.get("content-type", "")
    # The WebUI still loads at the root.
    assert (await client.get("/conversations")).status_code == 200
