from __future__ import annotations

import json

from app.services.gateway_protocols import (
    anthropic_message_to_sse,
    anthropic_to_openai_request,
    estimate_tokens,
    mock_embeddings,
    mock_png,
    mock_rerank,
    mock_wav,
    openai_completion_to_sse,
    openai_to_anthropic_response,
)


def _parse_sse(chunks) -> list:
    events = []
    for raw in b"".join(chunks).decode("utf-8").strip().split("\n\n"):
        event, data = None, None
        for line in raw.split("\n"):
            if line.startswith("event: "):
                event = line[len("event: ") :]
            elif line.startswith("data: "):
                data = line[len("data: ") :]
        events.append((event, data))
    return events


def test_anthropic_request_translation_keeps_images_tools_and_tool_results() -> None:
    payload = {
        "model": "claude-x",
        "max_tokens": 300,
        "stop_sequences": ["END"],
        "system": [{"type": "text", "text": "You are terse."}],
        "tools": [
            {"name": "get_weather", "description": "Weather", "input_schema": {"type": "object"}},
            {"type": "web_search_20250305", "name": "web_search"},  # server tool: not translatable
        ],
        "tool_choice": {"type": "tool", "name": "get_weather"},
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is in this picture?"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "QUJD"}},
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "hmm"},
                    {"type": "text", "text": "Let me check."},
                    {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": [{"type": "text", "text": "18C"}]},
                    {"type": "text", "text": "Thanks"},
                ],
            },
        ],
    }
    body = anthropic_to_openai_request(payload)

    assert body["max_tokens"] == 300 and body["stop"] == ["END"]
    roles = [m["role"] for m in body["messages"]]
    assert roles == ["system", "user", "assistant", "tool", "user"]
    assert body["messages"][0]["content"] == "You are terse."

    image_part = body["messages"][1]["content"][1]
    assert image_part == {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,QUJD"}}

    assistant = body["messages"][2]
    assert assistant["content"] == "Let me check."
    assert assistant["tool_calls"][0]["id"] == "toolu_1"
    assert json.loads(assistant["tool_calls"][0]["function"]["arguments"]) == {"city": "Paris"}

    # The tool result must directly follow the assistant tool call, before the user's follow-up text.
    assert body["messages"][3] == {"role": "tool", "tool_call_id": "toolu_1", "content": "18C"}
    assert body["messages"][4]["content"] == "Thanks"

    assert [t["function"]["name"] for t in body["tools"]] == ["get_weather"]
    assert body["tool_choice"] == {"type": "function", "function": {"name": "get_weather"}}


def test_openai_response_translation_maps_tool_calls_and_stop_reason() -> None:
    oai = {
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": "Calling a tool",
                    "tool_calls": [
                        {"id": "call_9", "type": "function", "function": {"name": "f", "arguments": '{"a": 1}'}},
                        {"id": "call_bad", "type": "function", "function": {"name": "g", "arguments": "{not json"}},
                    ],
                },
            }
        ],
        "usage": {"prompt_tokens": 11, "completion_tokens": 7},
    }
    msg = openai_to_anthropic_response(oai, "m")
    assert msg["stop_reason"] == "tool_use"
    assert msg["usage"] == {"input_tokens": 11, "output_tokens": 7}
    assert [b["type"] for b in msg["content"]] == ["text", "tool_use", "tool_use"]
    assert msg["content"][1]["input"] == {"a": 1}
    # Malformed arguments are preserved rather than dropped.
    assert msg["content"][2]["input"] == {"_raw_arguments": "{not json"}

    truncated = openai_to_anthropic_response(
        {"choices": [{"finish_reason": "length", "message": {"content": "abc"}}]}, "m"
    )
    assert truncated["stop_reason"] == "max_tokens"


def test_anthropic_sse_replay_follows_official_event_order() -> None:
    message = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "m",
        "content": [
            {"type": "text", "text": "x" * 100},
            {"type": "tool_use", "id": "toolu_1", "name": "f", "input": {"k": "v"}},
        ],
        "stop_reason": "tool_use",
        "stop_sequence": None,
        "usage": {"input_tokens": 5, "output_tokens": 9},
    }
    events = _parse_sse(anthropic_message_to_sse(message))
    names = [name for name, _ in events]
    assert names[0] == "message_start" and names[-2:] == ["message_delta", "message_stop"]
    assert names.count("content_block_start") == 2 and names.count("content_block_stop") == 2

    payloads = [json.loads(data) for _, data in events]
    text = "".join(
        p["delta"]["text"] for p in payloads if p["type"] == "content_block_delta" and p["delta"]["type"] == "text_delta"
    )
    assert text == "x" * 100
    tool_json = "".join(
        p["delta"]["partial_json"]
        for p in payloads
        if p["type"] == "content_block_delta" and p["delta"]["type"] == "input_json_delta"
    )
    assert json.loads(tool_json) == {"k": "v"}
    assert payloads[0]["message"]["content"] == [] and payloads[0]["message"]["usage"]["output_tokens"] == 0
    assert payloads[-2]["delta"]["stop_reason"] == "tool_use" and payloads[-2]["usage"]["output_tokens"] == 9


def test_openai_sse_replay_reassembles_and_terminates_with_done() -> None:
    completion = {
        "id": "chatcmpl-1",
        "model": "m",
        "choices": [{"message": {"role": "assistant", "content": "héllo wörld " * 10}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
    }
    events = _parse_sse(openai_completion_to_sse(completion, include_usage=True))
    assert events[-1][1] == "[DONE]"
    chunks = [json.loads(data) for _, data in events[:-1]]
    content = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])
    assert content == "héllo wörld " * 10
    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    assert [c["choices"][0]["finish_reason"] for c in chunks if c["choices"]][-1] == "stop"
    assert chunks[-1]["choices"] == [] and chunks[-1]["usage"]["total_tokens"] == 3


def test_mock_media_helpers_are_valid_and_deterministic() -> None:
    emb_a = mock_embeddings({"input": ["hello", "world"], "dimensions": 8}, "m")
    emb_b = mock_embeddings({"input": ["hello", "world"], "dimensions": 8}, "m")
    assert emb_a == emb_b
    vectors = [d["embedding"] for d in emb_a["data"]]
    assert len(vectors) == 2 and all(len(v) == 8 for v in vectors) and vectors[0] != vectors[1]
    assert abs(sum(x * x for x in vectors[0]) - 1.0) < 1e-3

    ranked = mock_rerank(
        {"query": "colab gpu notebook", "documents": ["cooking pasta", "a colab gpu notebook guide"], "top_n": 1}, "m"
    )
    assert ranked["results"] == [
        {"index": 1, "relevance_score": ranked["results"][0]["relevance_score"], "document": {"text": "a colab gpu notebook guide"}}
    ]
    assert ranked["results"][0]["relevance_score"] > 0

    wav = mock_wav("hello there")
    assert wav[:4] == b"RIFF" and wav[8:12] == b"WAVE"
    assert mock_png()[:8] == b"\x89PNG\r\n\x1a\n"


def test_token_estimate_ignores_inline_media() -> None:
    plain = estimate_tokens([{"role": "user", "content": "hello world, how are you today?"}])
    with_image = estimate_tokens(
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "hello world, how are you today?"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "A" * 50_000}},
                ],
            }
        ]
    )
    assert with_image - plain < 20
