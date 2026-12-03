from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import httpx
import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import ColabAccount
from app.security import decrypt_secret
from app.services.oauth_service import oauth_service


@pytest.mark.asyncio
async def test_multi_account_oauth_and_adc_flow(
    client: httpx.AsyncClient,
    admin_headers: Dict[str, str],
    db_session: AsyncSession,
    tmp_path: Path,
) -> None:
    # 1. Add Account 1 via OAuth remote authorization-code flow
    start_resp = await client.post(
        "/api/accounts/oauth/start",
        headers=admin_headers,
        json={
            "name": "colab-pro-alpha",
            "tier": "pro_plus",
            "monthly_cu_budget": 500.0,
            "notes": "Primary ComfyUI account",
        },
    )
    assert start_resp.status_code == 200, start_resp.text
    start_data = start_resp.json()
    assert start_data["flow_id"]
    assert "accounts.google.com" in start_data["auth_url"]
    assert "access_type=offline" in start_data["auth_url"]
    assert "prompt=consent" in start_data["auth_url"]
    assert start_data["redirect_uri"]

    complete_resp = await client.post(
        "/api/accounts/oauth/complete",
        headers=admin_headers,
        json={
            "flow_id": start_data["flow_id"],
            "code": "mock-auth-code-alpha-001",
        },
    )
    assert complete_resp.status_code in (200, 201), complete_resp.text
    acc_alpha = complete_resp.json()
    assert acc_alpha["name"] == "colab-pro-alpha"
    assert acc_alpha["tier"] == "pro_plus"
    assert acc_alpha["auth_mode"] == "oauth2"
    assert acc_alpha["status"] == "active"

    # 2. Add Account 2 via direct ADC JSON import
    raw_refresh_token = "1//very-secret-refresh-token-beta-98765"
    adc_payload = {
        "client_id": "764086051850-example.apps.googleusercontent.com",
        "client_secret": "mock-client-secret-xyz",
        "refresh_token": raw_refresh_token,
        "type": "authorized_user",
    }
    import_resp = await client.post(
        "/api/accounts/import-adc",
        headers=admin_headers,
        json={
            "name": "colab-ultra-beta",
            "email": "beta@colab.example",
            "tier": "ultra",
            "monthly_cu_budget": 1000.0,
            "notes": "H100 coding account",
            "adc_json": json.dumps(adc_payload),
        },
    )
    assert import_resp.status_code in (200, 201), import_resp.text
    acc_beta = import_resp.json()
    assert acc_beta["name"] == "colab-ultra-beta"
    assert acc_beta["email"] == "beta@colab.example"
    assert acc_beta["auth_mode"] == "adc"
    assert acc_beta["id"] != acc_alpha["id"]

    # Reject invalid ADC JSON
    bad_adc = await client.post(
        "/api/accounts/import-adc",
        headers=admin_headers,
        json={
            "name": "bad-account",
            "adc_json": '{"not_valid": true}',
        },
    )
    assert bad_adc.status_code in (400, 422)

    # 3. Verify DB stores encrypted credentials, never plaintext refresh_token
    rows = (await db_session.execute(select(ColabAccount))).scalars().all()
    assert len(rows) == 2
    by_name = {r.name: r for r in rows}

    beta_row = by_name["colab-ultra-beta"]
    assert beta_row.encrypted_credentials
    assert raw_refresh_token not in beta_row.encrypted_credentials
    assert "refresh_token" not in beta_row.encrypted_credentials
    decrypted_beta = json.loads(decrypt_secret(beta_row.encrypted_credentials))
    assert decrypted_beta["refresh_token"] == raw_refresh_token
    assert decrypted_beta["type"] == "authorized_user"

    # Verify isolated ADC file materialization works cleanly
    mat_dir = tmp_path / "ephemeral_adc"
    mat_dir.mkdir()
    adc_path = oauth_service.materialize_adc_file(beta_row, mat_dir)
    assert adc_path.exists()
    mat_data = json.loads(adc_path.read_text(encoding="utf-8"))
    assert mat_data["refresh_token"] == raw_refresh_token

    # 4. List accounts (never leaks encrypted_credentials or refresh_token)
    list_resp = await client.get("/api/accounts", headers=admin_headers)
    assert list_resp.status_code == 200
    listed = list_resp.json()
    assert len(listed) == 2
    assert {a["name"] for a in listed} == {"colab-pro-alpha", "colab-ultra-beta"}
    assert raw_refresh_token not in list_resp.text
    assert "encrypted_credentials" not in list_resp.text

    # 5. Verify endpoint
    verify_resp = await client.post(
        f"/api/accounts/{acc_beta['id']}/verify",
        headers=admin_headers,
    )
    assert verify_resp.status_code == 200, verify_resp.text
    verified = verify_resp.json()
    assert verified.get("ok", True) is True or verified.get("status") == "active"

    # 6. Update account metadata
    patch_resp = await client.patch(
        f"/api/accounts/{acc_alpha['id']}",
        headers=admin_headers,
        json={"tier": "ultra", "monthly_cu_budget": 1200.0, "notes": "Upgraded tier"},
    )
    assert patch_resp.status_code == 200, patch_resp.text
    patched = patch_resp.json()
    assert patched["tier"] == "ultra"
    assert patched["monthly_cu_budget"] == 1200.0
    assert patched["notes"] == "Upgraded tier"

    # 7. Delete account
    del_resp = await client.delete(
        f"/api/accounts/{acc_alpha['id']}",
        headers=admin_headers,
    )
    assert del_resp.status_code in (200, 204), del_resp.text

    list_after = await client.get("/api/accounts", headers=admin_headers)
    assert list_after.status_code == 200
    remaining = list_after.json()
    assert len(remaining) == 1
    assert remaining[0]["id"] == acc_beta["id"]


@pytest.mark.asyncio
async def test_oauth_flow_uses_pkce_end_to_end(test_settings) -> None:
    """Google answers `redirect_uri_mismatch` for this client + copy-paste redirect unless the
    authorization request carries a PKCE challenge, and the token exchange must present its verifier."""
    import base64
    import hashlib
    from urllib.parse import parse_qs, urlparse

    from app.schemas import OAuthStartRequest
    from app.services.oauth_service import OAuthService

    test_settings.colab_provider = "real"
    token_requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "oauth2.googleapis.com":
            token_requests.append(parse_qs(request.content.decode()))
            return httpx.Response(200, json={"refresh_token": "1//refresh", "access_token": "ya29.token"})
        return httpx.Response(200, json={"email": "pkce@example.com"})

    service = OAuthService(http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    started = service.start_flow(OAuthStartRequest(name="pkce-account", tier="pro"))

    query = parse_qs(urlparse(started.auth_url).query)
    assert query["code_challenge_method"] == ["S256"]
    assert query["token_usage"] == ["remote"] and query["prompt"] == ["consent"]
    challenge = query["code_challenge"][0]

    result = await service.complete_flow(started.flow_id, "4/0AbCdEf-auth-code")
    assert result["email"] == "pkce@example.com"
    assert result["credentials_dict"]["refresh_token"] == "1//refresh"

    sent = token_requests[0]
    assert sent["code"] == ["4/0AbCdEf-auth-code"] and sent["grant_type"] == ["authorization_code"]
    verifier = sent["code_verifier"][0]
    expected = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    assert expected == challenge  # the verifier really belongs to the challenge that was sent
    assert 43 <= len(verifier) <= 128  # RFC 7636 length bounds

    # Each login attempt gets its own challenge.
    again = service.start_flow(OAuthStartRequest(name="other", tier="pro"))
    assert parse_qs(urlparse(again.auth_url).query)["code_challenge"][0] != challenge
