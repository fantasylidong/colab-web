from __future__ import annotations

import httpx
import jwt
import pytest

from app.security import (
    create_access_token,
    decode_access_token,
    decrypt_secret,
    encrypt_secret,
    generate_virtual_api_key,
    hash_password,
    hash_virtual_api_key,
    mask_secret,
    verify_password,
)


def test_password_hashing_and_verification() -> None:
    pw = "S3cur3-C0lab-P@ss!"
    h1 = hash_password(pw)
    h2 = hash_password(pw)

    assert h1 != h2  # unique random salt per hash
    assert h1.startswith("pbkdf2_sha256$")
    assert verify_password(pw, h1) is True
    assert verify_password(pw, h2) is True
    assert verify_password("wrong-password", h1) is False
    assert verify_password(pw, "invalid-hash-format") is False


def test_fernet_encrypt_and_decrypt(test_settings) -> None:
    secret = '{"refresh_token": "1//super-secret-refresh-token"}'
    encrypted = encrypt_secret(secret)

    assert encrypted != secret
    assert "super-secret-refresh-token" not in encrypted
    assert decrypt_secret(encrypted) == secret

    assert encrypt_secret("") == ""
    assert decrypt_secret("") == ""

    with pytest.raises(ValueError):
        decrypt_secret("not-a-valid-fernet-token")


def test_jwt_encode_and_decode(test_settings) -> None:
    token = create_access_token("admin", extra_claims={"role": "owner"})
    decoded = decode_access_token(token)

    assert decoded["sub"] == "admin"
    assert decoded["role"] == "owner"
    assert decoded["exp"] > decoded["iat"]

    with pytest.raises(jwt.PyJWTError):
        decode_access_token(token + "corrupted")


def test_virtual_api_key_and_masking() -> None:
    plain, prefix, digest = generate_virtual_api_key()
    assert plain.startswith("cw_")
    assert prefix == plain[:11]
    assert hash_virtual_api_key(plain) == digest
    assert mask_secret("abcdefghijklmnop") == "abcd...mnop"
    assert mask_secret("short") == "*****"
    assert mask_secret("") == ""


@pytest.mark.asyncio
async def test_auth_lifecycle_and_protection(client: httpx.AsyncClient) -> None:
    # Health endpoint is always publicly reachable
    health = await client.get("/api/health")
    assert health.status_code == 200

    # Initial status requires first-time setup
    status_resp = await client.get("/api/auth/status")
    assert status_resp.status_code == 200
    status_data = status_resp.json()
    assert status_data["needs_setup"] is True
    assert status_data["authenticated"] is False
    assert status_data["provider_mode"] == "mock"

    # Protected endpoints must reject unauthenticated & bad-token requests
    for endpoint in ("/api/auth/me", "/api/accounts", "/api/runtimes", "/api/conversations"):
        unauth = await client.get(endpoint)
        assert unauth.status_code == 401, f"{endpoint} should reject missing token"
        bad = await client.get(endpoint, headers={"Authorization": "Bearer invalid.jwt.token"})
        assert bad.status_code == 401, f"{endpoint} should reject invalid token"

    # First-time setup
    setup_resp = await client.post(
        "/api/auth/setup",
        json={"username": "rootadmin", "password": "strongpassword123"},
    )
    assert setup_resp.status_code in (200, 201)
    setup_data = setup_resp.json()
    assert setup_data["username"] == "rootadmin"
    assert setup_data["token_type"] == "bearer"
    setup_token = setup_data["access_token"]
    assert setup_token

    # Second setup must be rejected once an admin exists
    dup_setup = await client.post(
        "/api/auth/setup",
        json={"username": "another", "password": "strongpassword123"},
    )
    assert dup_setup.status_code in (400, 403, 409)

    # Status without token vs with token
    status_unauth = await client.get("/api/auth/status")
    assert status_unauth.status_code == 200
    assert status_unauth.json()["needs_setup"] is False
    assert status_unauth.json()["authenticated"] is False

    status_auth = await client.get(
        "/api/auth/status",
        headers={"Authorization": f"Bearer {setup_token}"},
    )
    assert status_auth.status_code == 200
    assert status_auth.json()["needs_setup"] is False
    assert status_auth.json()["authenticated"] is True
    assert status_auth.json()["username"] == "rootadmin"

    # Login with wrong password fails
    bad_login = await client.post(
        "/api/auth/login",
        json={"username": "rootadmin", "password": "wrongpassword"},
    )
    assert bad_login.status_code == 401

    # Login with valid password succeeds
    login_resp = await client.post(
        "/api/auth/login",
        json={"username": "rootadmin", "password": "strongpassword123"},
    )
    assert login_resp.status_code == 200
    login_token = login_resp.json()["access_token"]
    assert login_resp.json()["username"] == "rootadmin"

    # /me returns authenticated admin profile
    me_resp = await client.get(
        "/api/auth/me",
        headers={"Authorization": f"Bearer {login_token}"},
    )
    assert me_resp.status_code == 200
    assert me_resp.json()["username"] == "rootadmin"

    # Non-existent /api/* and /gateway/* routes return 404 instead of SPA fallback
    missing_api = await client.get("/api/nonexistent-endpoint")
    assert missing_api.status_code == 404
    missing_gw = await client.get("/gateway/nonexistent-endpoint")
    assert missing_gw.status_code == 404


@pytest.mark.asyncio
async def test_frontend_static_spa_serving(client: httpx.AsyncClient, test_settings) -> None:
    index_file = test_settings.static_dir / "index.html"
    assert index_file.is_file(), f"Expected built frontend at {index_file}"

    root_resp = await client.get("/")
    assert root_resp.status_code == 200
    assert "text/html" in root_resp.headers.get("content-type", "")
    assert root_resp.text == index_file.read_text(encoding="utf-8")

    # Client-side SPA routes fall back to index.html
    spa_resp = await client.get("/conversations")
    assert spa_resp.status_code == 200
    assert "text/html" in spa_resp.headers.get("content-type", "")

    # Built JS/CSS assets under /assets are served directly
    assets_dir = test_settings.static_dir / "assets"
    if assets_dir.is_dir():
        asset_files = [p for p in assets_dir.iterdir() if p.is_file()]
        assert len(asset_files) > 0
        first_asset = asset_files[0]
        asset_resp = await client.get(f"/assets/{first_asset.name}")
        assert asset_resp.status_code == 200
        assert len(asset_resp.content) > 0


