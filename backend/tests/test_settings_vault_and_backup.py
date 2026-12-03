from __future__ import annotations

import asyncio
import json

import pytest
from httpx import AsyncClient
from sqlalchemy import select

from app.db import get_session_factory
from app.models import SavedSecret, VirtualApiKey


@pytest.mark.asyncio
async def test_saved_secrets_vault_and_auto_inject_and_last_config(
    client: AsyncClient,
    admin_headers: dict[str, str],
) -> None:
    # 1. Create a global auto-inject HF_TOKEN and a manual CIVITAI_API_KEY
    hf_plain = "hf_super_secret_reusable_token_9988"
    r1 = await client.post(
        "/api/settings/secrets",
        headers=admin_headers,
        json={
            "name": "主力 HF Token",
            "env_key": "hf_token",
            "category": "huggingface",
            "value": hf_plain,
            "auto_inject": True,
            "description": "模型下载复用",
        },
    )
    assert r1.status_code == 201, r1.text
    sec_hf = r1.json()
    assert sec_hf["env_key"] == "HF_TOKEN"
    assert sec_hf["auto_inject"] is True
    assert hf_plain not in sec_hf["value_preview"]

    r2 = await client.post(
        "/api/settings/secrets",
        headers=admin_headers,
        json={
            "name": "Civitai 密钥",
            "env_key": "CIVITAI_API_KEY",
            "category": "custom",
            "value": "civitai_key_776655",
            "auto_inject": False,
        },
    )
    assert r2.status_code == 201, r2.text
    sec_civ = r2.json()

    # Verify encrypted at rest in DB (no plaintext)
    async with get_session_factory()() as db:
        row = (
            await db.execute(select(SavedSecret).where(SavedSecret.id == sec_hf["id"]))
        ).scalar_one()
        assert hf_plain not in row.encrypted_value

    # Reveal endpoint returns exact plaintext
    rev = await client.post(
        f"/api/settings/secrets/{sec_hf['id']}/reveal", headers=admin_headers
    )
    assert rev.status_code == 200
    assert rev.json()["plain_value"] == hf_plain

    # Duplicate name returns 409; invalid env_key returns 400
    dup = await client.post(
        "/api/settings/secrets",
        headers=admin_headers,
        json={"name": "主力 HF Token", "env_key": "HF_TOKEN", "value": "hf_other"},
    )
    assert dup.status_code == 409
    bad_env = await client.post(
        "/api/settings/secrets",
        headers=admin_headers,
        json={"name": "非法名", "env_key": "123-BAD", "value": "abc"},
    )
    assert bad_env.status_code == 400

    # 2. Add a mock account and launch hello_gpu_test with remember_config=True & secret_ids=[sec_civ]
    start = await client.post(
        "/api/accounts/oauth/start",
        headers=admin_headers,
        json={"name": "vault-acc", "tier": "pro_plus"},
    )
    acc = (
        await client.post(
            "/api/accounts/oauth/complete",
            headers=admin_headers,
            json={"flow_id": start.json()["flow_id"], "code": "mock-vault-acc"},
        )
    ).json()

    launch = await client.post(
        "/api/runtimes/launch",
        headers=admin_headers,
        json={
            "account_id": acc["id"],
            "notebook_id": "hello_gpu_test",
            "gpu_type": "L4",
            "mount_drive": False,
            "idle_timeout_minutes": 45,
            "params": {"GREETING": "Reused Greeting"},
            "secret_ids": [sec_civ["id"]],
            "remember_config": True,
        },
    )
    assert launch.status_code in (200, 201), launch.text
    rt_id = launch.json()["id"]

    # Wait briefly for mock lifecycle to finish
    for _ in range(30):
        st = (await client.get(f"/api/runtimes/{rt_id}", headers=admin_headers)).json()
        if st["status"] == "running":
            break
        await asyncio.sleep(0.1)

    # Verify remembered last launch config for hello_gpu_test
    last_cfgs = (
        await client.get("/api/settings/notebook-configs", headers=admin_headers)
    ).json()
    assert "hello_gpu_test" in last_cfgs
    saved = last_cfgs["hello_gpu_test"]
    assert saved["account_id"] == acc["id"]
    assert saved["gpu_type"] == "L4"
    assert saved["idle_timeout_minutes"] == 45
    assert saved["params"]["GREETING"] == "Reused Greeting"
    assert saved["secret_ids"] == [sec_civ["id"]]

    # Stop runtime cleanly
    await client.post(f"/api/runtimes/{rt_id}/stop", headers=admin_headers)


@pytest.mark.asyncio
async def test_virtual_api_key_reveal_and_portable_encrypted_backup_roundtrip(
    client: AsyncClient,
    admin_headers: dict[str, str],
) -> None:
    # Seed account, cloudflare config, secret, preset, conversation + virtual API key
    s_flow = (
        await client.post(
            "/api/accounts/oauth/start",
            headers=admin_headers,
            json={"name": "backup-acc", "tier": "ultra", "monthly_cu_budget": 1000},
        )
    ).json()
    acc = (
        await client.post(
            "/api/accounts/oauth/complete",
            headers=admin_headers,
            json={"flow_id": s_flow["flow_id"], "code": "mock-backup-code"},
        )
    ).json()

    cf_put = await client.put(
        "/api/cloudflare/config",
        headers=admin_headers,
        json={
            "enabled": True,
            "api_token": "cf_secret_token_for_backup_xyz",
            "account_id": "acc_cf_001",
            "zone_id": "zone_cf_002",
            "base_domain": "gpu.example.com",
            "default_mode": "direct_tunnel",
            "control_plane_subdomain": "hub",
        },
    )
    assert cf_put.status_code == 200

    sec = (
        await client.post(
            "/api/settings/secrets",
            headers=admin_headers,
            json={
                "name": "备份测试 HF",
                "env_key": "HF_TOKEN",
                "category": "huggingface",
                "value": "hf_backup_value_4242",
                "auto_inject": True,
            },
        )
    ).json()

    preset = (
        await client.post(
            "/api/presets",
            headers=admin_headers,
            json={
                "name": "备份预设",
                "notebook_id": "hello_gpu_test",
                "gpu_type": "H100",
                "params": {"GREETING": "From Preset"},
                "env_secrets": {"CUSTOM_VAR": "preset_secret"},
            },
        )
    ).json()

    conv = (
        await client.post(
            "/api/conversations",
            headers=admin_headers,
            json={
                "title": "备份编程对话",
                "account_id": acc["id"],
                "notebook_id": "hello_gpu_test",
                "gpu_type": "H100",
                "subdomain": "code",
                "auto_wake": True,
            },
        )
    ).json()

    # Create Virtual API Key and verify it can be revealed later
    vkey_resp = await client.post(
        f"/api/conversations/{conv['id']}/api-keys",
        headers=admin_headers,
        json={"name": "reusable-cline-key"},
    )
    assert vkey_resp.status_code == 201
    vkey = vkey_resp.json()
    assert vkey["can_reveal"] is True
    created_plain = vkey["plain_key"]
    assert created_plain and created_plain.startswith("cw_")

    # Verify DB encrypted_key does not contain plaintext
    async with get_session_factory()() as db:
        row = (
            await db.execute(select(VirtualApiKey).where(VirtualApiKey.id == vkey["id"]))
        ).scalar_one()
        assert created_plain not in row.encrypted_key

    # Reveal endpoint returns exact key
    rev = await client.post(
        f"/api/conversations/{conv['id']}/api-keys/{vkey['id']}/reveal",
        headers=admin_headers,
    )
    assert rev.status_code == 200
    assert rev.json()["plain_key"] == created_plain

    # Export portable encrypted backup
    exp = await client.post(
        "/api/settings/backup/export",
        headers=admin_headers,
        json={"passphrase": "MyStrongPass#2026"},
    )
    assert exp.status_code == 200, exp.text
    exp_data = exp.json()
    assert exp_data["summary"] == {
        "accounts": 1,
        "cloudflare": 1,
        "secrets": 1,
        "presets": 1,
        "conversations": 1,
    }
    bundle_str = json.dumps(exp_data["bundle"])
    assert "cf_secret_token_for_backup_xyz" not in bundle_str
    assert "hf_backup_value_4242" not in bundle_str

    # Wrong passphrase is rejected with 400
    bad_imp = await client.post(
        "/api/settings/backup/import",
        headers=admin_headers,
        json={"passphrase": "WrongPassword999", "bundle": exp_data["bundle"]},
    )
    assert bad_imp.status_code == 400

    # Delete conversation, account, secret, preset, and wipe CF domain to simulate clean machine
    assert (await client.delete(f"/api/conversations/{conv['id']}", headers=admin_headers)).status_code == 200
    assert (await client.delete(f"/api/accounts/{acc['id']}", headers=admin_headers)).status_code == 200
    assert (await client.delete(f"/api/settings/secrets/{sec['id']}", headers=admin_headers)).status_code == 200
    assert (await client.delete(f"/api/presets/{preset['id']}", headers=admin_headers)).status_code == 200

    # Import backup with overwrite strategy and confirm full restoration
    imp = await client.post(
        "/api/settings/backup/import",
        headers=admin_headers,
        json={
            "passphrase": "MyStrongPass#2026",
            "bundle": exp_data["bundle"],
            "conflict_strategy": "overwrite",
        },
    )
    assert imp.status_code == 200, imp.text
    imp_res = imp.json()
    assert imp_res["imported"]["accounts"] == 1
    assert imp_res["imported"]["secrets"] == 1
    assert imp_res["imported"]["presets"] == 1
    assert imp_res["imported"]["conversations"] == 1
    assert imp_res["updated"]["cloudflare"] == 1

    # Verify restored secret decrypts to exact original value
    restored_secrets = (
        await client.get("/api/settings/secrets", headers=admin_headers)
    ).json()
    assert len(restored_secrets) == 1
    rev_sec = (
        await client.post(
            f"/api/settings/secrets/{restored_secrets[0]['id']}/reveal",
            headers=admin_headers,
        )
    ).json()
    assert rev_sec["plain_value"] == "hf_backup_value_4242"

    # Verify restored conversation re-linked to restored account
    restored_convs = (await client.get("/api/conversations", headers=admin_headers)).json()
    assert len(restored_convs) == 1
    assert restored_convs[0]["title"] == "备份编程对话"
    assert restored_convs[0]["account_name"] == "backup-acc"

    # Verify .env export (masked vs plaintext)
    env_masked = (
        await client.post(
            "/api/settings/export-env",
            headers=admin_headers,
            json={"include_secrets": False},
        )
    ).json()
    assert env_masked["masked"] is True
    assert "cf_secret_token_for_backup_xyz" not in env_masked["content"]
    assert "CF_BASE_DOMAIN=gpu.example.com" in env_masked["content"]

    env_plain = (
        await client.post(
            "/api/settings/export-env",
            headers=admin_headers,
            json={"include_secrets": True},
        )
    ).json()
    assert env_plain["masked"] is False
    assert "CF_API_TOKEN=cf_secret_token_for_backup_xyz" in env_plain["content"]
    assert "HF_TOKEN=hf_backup_value_4242" in env_plain["content"]
