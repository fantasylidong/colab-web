from __future__ import annotations

import json
from typing import Dict

import httpx
import pytest


async def _setup_two_accounts_and_conversations(
    client: httpx.AsyncClient,
    admin_headers: Dict[str, str],
) -> tuple[dict, dict, dict, dict]:
    def _adc(tag: str) -> str:
        return json.dumps(
            {
                "type": "authorized_user",
                "client_id": f"client-{tag}.apps.googleusercontent.com",
                "client_secret": f"secret-{tag}",
                "refresh_token": f"1//refresh-token-{tag}",
            }
        )

    acc_a = (
        await client.post(
            "/api/accounts/import-adc",
            headers=admin_headers,
            json={
                "name": "acct-alpha",
                "email": "alpha@colab.test",
                "tier": "pro_plus",
                "adc_json": _adc("alpha"),
            },
        )
    ).json()

    acc_b = (
        await client.post(
            "/api/accounts/import-adc",
            headers=admin_headers,
            json={
                "name": "acct-beta",
                "email": "beta@colab.test",
                "tier": "ultra",
                "adc_json": _adc("beta"),
            },
        )
    ).json()

    notebooks = {n["filename"]: n for n in (await client.get("/api/notebooks", headers=admin_headers)).json()}
    vllm_nb = notebooks["vLLM_H100_Coding_Station.ipynb"]
    llama_nb = notebooks["LlamaCPP_H100_GGUF_Station.ipynb"]

    conv_a = (
        await client.post(
            "/api/conversations",
            headers=admin_headers,
            json={
                "title": "Alpha Coding Workspace",
                "account_id": acc_a["id"],
                "notebook_id": vllm_nb["id"],
                "gpu_type": "H100",
                "mount_drive": False,
                "model_name": "qwen-alpha-coder",
                "auto_wake": True,
            },
        )
    ).json()

    conv_b = (
        await client.post(
            "/api/conversations",
            headers=admin_headers,
            json={
                "title": "Beta GGUF Workspace",
                "account_id": acc_b["id"],
                "notebook_id": llama_nb["id"],
                "gpu_type": "H100",
                "mount_drive": False,
                "model_name": "llama-beta-gguf",
                "auto_wake": True,
            },
        )
    ).json()

    return acc_a, acc_b, conv_a, conv_b


@pytest.mark.asyncio
async def test_virtual_api_key_strict_multi_account_gateway_routing(
    client: httpx.AsyncClient,
    admin_headers: Dict[str, str],
) -> None:
    acc_a, acc_b, conv_a, conv_b = await _setup_two_accounts_and_conversations(client, admin_headers)

    # Create Virtual API Key for Conversation A (Account A) and Conversation B (Account B)
    key_a_resp = await client.post(
        f"/api/conversations/{conv_a['id']}/api-keys",
        headers=admin_headers,
        json={"name": "VSCode Cline Key A"},
    )
    assert key_a_resp.status_code in (200, 201), key_a_resp.text
    key_a_data = key_a_resp.json()
    plain_key_a = key_a_data["plain_key"]
    assert plain_key_a and plain_key_a.startswith("cw_")
    assert key_a_data["account_id"] == acc_a["id"]

    # Listing keys must never expose plain_key again
    list_keys_a = await client.get(f"/api/conversations/{conv_a['id']}/api-keys", headers=admin_headers)
    assert list_keys_a.status_code == 200
    assert len(list_keys_a.json()) == 1
    assert list_keys_a.json()[0].get("plain_key") is None

    key_b_resp = await client.post(
        f"/api/conversations/{conv_b['id']}/api-keys",
        headers=admin_headers,
        json={"name": "Claude Code Key B"},
    )
    assert key_b_resp.status_code in (200, 201), key_b_resp.text
    key_b_data = key_b_resp.json()
    plain_key_b = key_b_data["plain_key"]
    assert plain_key_b and plain_key_b.startswith("cw_")
    assert key_b_data["account_id"] == acc_b["id"]

    # Unauthenticated / invalid keys rejected with 401
    for path in ("/gateway/v1/models", "/gateway/v1/chat/completions", "/gateway/v1/messages"):
        method = "GET" if path.endswith("/models") else "POST"
        payload = None if method == "GET" else {"model": "default", "messages": [{"role": "user", "content": "hi"}]}
        r_missing = await client.request(method, path, json=payload)
        assert r_missing.status_code == 401, f"{path} should reject missing key"
        r_bad = await client.request(
            method, path, headers={"Authorization": "Bearer cw_invalid_key_000"}, json=payload
        )
        assert r_bad.status_code == 401, f"{path} should reject invalid key"

    # 1. GET /gateway/v1/models with Key A vs Key B
    models_a = await client.get("/gateway/v1/models", headers={"Authorization": f"Bearer {plain_key_a}"})
    assert models_a.status_code == 200, models_a.text
    models_a_json = models_a.json()
    assert models_a_json["object"] == "list"
    assert any(m["id"] == "qwen-alpha-coder" for m in models_a_json["data"])

    models_b = await client.get("/gateway/v1/models", headers={"Authorization": f"Bearer {plain_key_b}"})
    assert models_b.status_code == 200, models_b.text
    models_b_json = models_b.json()
    assert models_b_json["object"] == "list"
    assert any(m["id"] == "llama-beta-gguf" for m in models_b_json["data"])

    # 2. POST /gateway/v1/chat/completions -> OpenAI format, strict account routing
    oai_a = await client.post(
        "/gateway/v1/chat/completions",
        headers={"Authorization": f"Bearer {plain_key_a}"},
        json={
            "model": "qwen-alpha-coder",
            "messages": [{"role": "user", "content": "Ping Alpha from Cline"}],
        },
    )
    assert oai_a.status_code == 200, oai_a.text
    assert oai_a.headers.get("X-Colab-Account") == "acct-alpha"
    assert oai_a.headers.get("X-Colab-Account-Id") == acc_a["id"]
    oai_a_json = oai_a.json()
    assert oai_a_json["x_colab_account"]["id"] == acc_a["id"]
    content_a = oai_a_json["choices"][0]["message"]["content"]
    assert "acct-alpha" in content_a or "alpha@colab.test" in content_a
    assert "acct-beta" not in content_a

    oai_b = await client.post(
        "/gateway/v1/chat/completions",
        headers={"Authorization": f"Bearer {plain_key_b}"},
        json={
            "model": "llama-beta-gguf",
            "messages": [{"role": "user", "content": "Ping Beta from Roo Code"}],
        },
    )
    assert oai_b.status_code == 200, oai_b.text
    assert oai_b.headers.get("X-Colab-Account") == "acct-beta"
    assert oai_b.headers.get("X-Colab-Account-Id") == acc_b["id"]
    oai_b_json = oai_b.json()
    assert oai_b_json["x_colab_account"]["id"] == acc_b["id"]
    content_b = oai_b_json["choices"][0]["message"]["content"]
    assert "acct-beta" in content_b or "beta@colab.test" in content_b
    assert "acct-alpha" not in content_b

    # Verify two distinct runtimes were launched, each bound to its own account
    runtimes = (await client.get("/api/runtimes", headers=admin_headers)).json()
    running_by_account = {rt["account_id"]: rt for rt in runtimes if rt["status"] == "running"}
    assert acc_a["id"] in running_by_account
    assert acc_b["id"] in running_by_account
    rt_a = running_by_account[acc_a["id"]]
    rt_b = running_by_account[acc_b["id"]]
    assert rt_a["id"] != rt_b["id"]

    # Reverse proxy enforces strict account isolation for Virtual API Keys
    proxy_ok = await client.get(
        f"/gateway/proxy/{rt_a['session_name']}/v1/models",
        headers={"Authorization": f"Bearer {plain_key_a}"},
    )
    assert proxy_ok.status_code == 200
    assert proxy_ok.json()["account_id"] == acc_a["id"]

    proxy_cross_account = await client.get(
        f"/gateway/proxy/{rt_b['session_name']}/v1/models",
        headers={"Authorization": f"Bearer {plain_key_a}"},
    )
    assert proxy_cross_account.status_code == 403

    # Admin JWT + X-Colab-Account header override routes directly to requested account
    admin_override = await client.get(
        "/gateway/v1/models",
        headers={**admin_headers, "X-Colab-Account": "acct-beta"},
    )
    assert admin_override.status_code == 200
    assert admin_override.headers.get("X-Colab-Account-Id") == acc_b["id"]

    # 3. POST /gateway/v1/messages -> Anthropic Messages format with x-api-key header
    anth_a = await client.post(
        "/gateway/v1/messages",
        headers={"x-api-key": plain_key_a, "anthropic-version": "2023-06-01"},
        json={
            "model": "qwen-alpha-coder",
            "max_tokens": 256,
            "messages": [{"role": "user", "content": "Ping Alpha from Claude Code"}],
        },
    )
    assert anth_a.status_code == 200, anth_a.text
    anth_a_json = anth_a.json()
    assert anth_a_json["type"] == "message"
    assert anth_a_json["role"] == "assistant"
    anth_a_text = anth_a_json["content"][0]["text"]
    assert "acct-alpha" in anth_a_text or "alpha@colab.test" in anth_a_text
    assert "acct-beta" not in anth_a_text

    anth_b = await client.post(
        "/gateway/v1/messages",
        headers={"x-api-key": plain_key_b, "anthropic-version": "2023-06-01"},
        json={
            "model": "llama-beta-gguf",
            "max_tokens": 256,
            "messages": [{"role": "user", "content": "Ping Beta from Claude Code"}],
        },
    )
    assert anth_b.status_code == 200, anth_b.text
    anth_b_json = anth_b.json()
    assert anth_b_json["type"] == "message"
    assert anth_b_json["role"] == "assistant"
    anth_b_text = anth_b_json["content"][0]["text"]
    assert "acct-beta" in anth_b_text or "beta@colab.test" in anth_b_text
    assert "acct-alpha" not in anth_b_text

    # 4. Revoke Key A and verify 401 across all gateway endpoints while Key B stays active
    revoke_resp = await client.delete(
        f"/api/conversations/{conv_a['id']}/api-keys/{key_a_data['id']}",
        headers=admin_headers,
    )
    assert revoke_resp.status_code in (200, 204), revoke_resp.text

    revoked_models = await client.get("/gateway/v1/models", headers={"Authorization": f"Bearer {plain_key_a}"})
    assert revoked_models.status_code == 401

    revoked_oai = await client.post(
        "/gateway/v1/chat/completions",
        headers={"Authorization": f"Bearer {plain_key_a}"},
        json={"model": "qwen-alpha-coder", "messages": [{"role": "user", "content": "Should fail"}]},
    )
    assert revoked_oai.status_code == 401

    revoked_anth = await client.post(
        "/gateway/v1/messages",
        headers={"x-api-key": plain_key_a},
        json={"model": "qwen-alpha-coder", "max_tokens": 64, "messages": [{"role": "user", "content": "Should fail"}]},
    )
    assert revoked_anth.status_code == 401

    # Key B still works cleanly
    still_ok = await client.get("/gateway/v1/models", headers={"Authorization": f"Bearer {plain_key_b}"})
    assert still_ok.status_code == 200
