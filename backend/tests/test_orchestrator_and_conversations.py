from __future__ import annotations

import asyncio
import json
from typing import Dict

import httpx
import pytest


async def _create_mock_accounts(
    client: httpx.AsyncClient,
    admin_headers: Dict[str, str],
) -> tuple[dict, dict]:
    # Account A via OAuth mock flow
    start_a = await client.post(
        "/api/accounts/oauth/start",
        headers=admin_headers,
        json={"name": "account-a", "tier": "pro_plus", "monthly_cu_budget": 500.0},
    )
    assert start_a.status_code == 200, start_a.text
    acc_a_resp = await client.post(
        "/api/accounts/oauth/complete",
        headers=admin_headers,
        json={"flow_id": start_a.json()["flow_id"], "code": "mock-code-account-a"},
    )
    assert acc_a_resp.status_code in (200, 201), acc_a_resp.text

    # Account B via ADC import
    adc_b = json.dumps(
        {
            "type": "authorized_user",
            "client_id": "client-b.apps.googleusercontent.com",
            "client_secret": "secret-b",
            "refresh_token": "1//mock-refresh-token-account-b",
        }
    )
    acc_b_resp = await client.post(
        "/api/accounts/import-adc",
        headers=admin_headers,
        json={
            "name": "account-b",
            "email": "account-b@colab.test",
            "tier": "ultra",
            "monthly_cu_budget": 1000.0,
            "adc_json": adc_b,
        },
    )
    assert acc_b_resp.status_code in (200, 201), acc_b_resp.text
    return acc_a_resp.json(), acc_b_resp.json()


async def _poll_runtime_status(
    client: httpx.AsyncClient,
    headers: Dict[str, str],
    runtime_id: str,
    target_statuses: set[str],
    timeout: float = 10.0,
) -> dict:
    deadline = asyncio.get_running_loop().time() + timeout
    last_data: dict = {}
    while asyncio.get_running_loop().time() < deadline:
        resp = await client.get(f"/api/runtimes/{runtime_id}", headers=headers)
        assert resp.status_code == 200, resp.text
        last_data = resp.json()
        if last_data["status"] in target_statuses:
            return last_data
        if last_data["status"] == "error":
            pytest.fail(f"Runtime {runtime_id} entered error state: {last_data.get('error_message')}")
        await asyncio.sleep(0.05)
    pytest.fail(
        f"Timed out waiting for runtime {runtime_id} to reach {target_statuses}; last status={last_data.get('status')}"
    )


@pytest.mark.asyncio
async def test_multi_account_runtime_drivemount_and_conversation_autowake(
    client: httpx.AsyncClient,
    admin_headers: Dict[str, str],
) -> None:
    acc_a, acc_b = await _create_mock_accounts(client, admin_headers)

    # Discover notebook IDs for ComfyUI and vLLM
    nb_resp = await client.get("/api/notebooks", headers=admin_headers)
    assert nb_resp.status_code == 200
    nb_by_file = {n["filename"]: n for n in nb_resp.json()}
    comfy_nb = nb_by_file["ComfyUI_PRO6000_Video_Studio.ipynb"]
    vllm_nb = nb_by_file["vLLM_H100_Coding_Station.ipynb"]

    # 1. Launch Runtime 1 on Account A with mount_drive=True
    launch_resp = await client.post(
        "/api/runtimes/launch",
        headers=admin_headers,
        json={
            "account_id": acc_a["id"],
            "notebook_id": comfy_nb["id"],
            "gpu_type": "G4",
            "mount_drive": True,
            "idle_timeout_minutes": 25,
        },
    )
    assert launch_resp.status_code in (200, 201), launch_resp.text
    rt1 = launch_resp.json()
    rt1_id = rt1["id"]
    assert rt1["account_id"] == acc_a["id"]
    assert rt1["mount_drive"] is True

    # Verify status hits waiting_drive_auth with a valid Google OAuth Drive URL
    waiting = await _poll_runtime_status(client, admin_headers, rt1_id, {"waiting_drive_auth"})
    assert waiting["drive_auth_url"].startswith("https://accounts.google.com/")

    # Submit Drive authorization code
    code_resp = await client.post(
        f"/api/runtimes/{rt1_id}/drivemount-code",
        headers=admin_headers,
        json={"code": "4/mock-drive-auth-code-999"},
    )
    assert code_resp.status_code == 200, code_resp.text

    # Verify runtime transitions to running
    running = await _poll_runtime_status(client, admin_headers, rt1_id, {"running"})
    assert running["status"] == "running"
    assert running["started_at"] is not None

    # Inspect logs and GPU metrics
    logs_resp = await client.get(f"/api/runtimes/{rt1_id}/logs", headers=admin_headers)
    assert logs_resp.status_code == 200
    logs_data = logs_resp.json()
    assert logs_data["runtime_id"] == rt1_id
    assert len(logs_data["lines"]) > 0

    metrics_resp = await client.get(f"/api/runtimes/{rt1_id}/metrics", headers=admin_headers)
    assert metrics_resp.status_code == 200
    metrics = metrics_resp.json()
    assert metrics["runtime_id"] == rt1_id
    assert metrics["gpu_name"]
    assert metrics["vram_total_mb"] is not None and metrics["vram_total_mb"] > 0

    # Let a small amount of wall time elapse so CU calculation is strictly measurable
    await asyncio.sleep(0.05)

    # Stop Runtime 1 and verify CU consumption recorded (> 0 for active runtime)
    stop_resp = await client.post(f"/api/runtimes/{rt1_id}/stop", headers=admin_headers)
    assert stop_resp.status_code == 200, stop_resp.text
    stopped = stop_resp.json()
    assert stopped["status"] == "stopped"
    assert stopped["stopped_at"] is not None
    assert stopped["estimated_cu_consumed"] > 0.0

    accounts_after_stop = (await client.get("/api/accounts", headers=admin_headers)).json()
    acc_a_after = next(a for a in accounts_after_stop if a["id"] == acc_a["id"])
    assert acc_a_after["estimated_cu_used"] > 0.0
    assert acc_a_after["estimated_cu_used"] == pytest.approx(stopped["estimated_cu_consumed"])

    # 2. Create Conversation 1 bound to Account A (ComfyUI) and Conversation 2 bound to Account B (vLLM, auto_wake=True)
    conv1_resp = await client.post(
        "/api/conversations",
        headers=admin_headers,
        json={
            "title": "ComfyUI Video Studio on A",
            "account_id": acc_a["id"],
            "notebook_id": comfy_nb["id"],
            "gpu_type": "G4",
            "mount_drive": True,
            "auto_wake": False,
        },
    )
    assert conv1_resp.status_code in (200, 201), conv1_resp.text
    conv1 = conv1_resp.json()
    assert conv1["account_id"] == acc_a["id"]

    conv2_resp = await client.post(
        "/api/conversations",
        headers=admin_headers,
        json={
            "title": "vLLM Coding Station on B",
            "account_id": acc_b["id"],
            "notebook_id": vllm_nb["id"],
            "gpu_type": "H100",
            "mount_drive": False,
            "model_name": "Qwen/Qwen3-Coder-30B-A3B-Instruct",
            "auto_wake": True,
        },
    )
    assert conv2_resp.status_code in (200, 201), conv2_resp.text
    conv2 = conv2_resp.json()
    assert conv2["account_id"] == acc_b["id"]
    assert conv2["runtime_status"] == "stopped"

    # 3. Chat in Conversation 2 while stopped -> verify auto-wake launches runtime on Account B!
    chat_resp = await client.post(
        f"/api/conversations/{conv2['id']}/chat",
        headers=admin_headers,
        json={"message": "Which Colab account and GPU are serving me?"},
    )
    assert chat_resp.status_code == 200, chat_resp.text
    chat_data = chat_resp.json()
    assert chat_data["auto_woke"] is True
    assert chat_data["account_id"] == acc_b["id"]
    assert chat_data["runtime_id"]

    # Confirm the auto-woken runtime belongs strictly to Account B and is running
    rt_b_resp = await client.get(f"/api/runtimes/{chat_data['runtime_id']}", headers=admin_headers)
    assert rt_b_resp.status_code == 200
    rt_b = rt_b_resp.json()
    assert rt_b["account_id"] == acc_b["id"]
    assert rt_b["status"] == "running"

    # Assistant reply must prove Account B served it (not Account A)
    reply_text = chat_data["assistant_message"]["content"]
    assert chat_data["assistant_message"]["account_id"] == acc_b["id"]
    assert "account-b" in reply_text or "account-b@colab.test" in reply_text
    assert "account-a" not in reply_text

    # Messages persisted in history
    msgs_resp = await client.get(f"/api/conversations/{conv2['id']}/messages", headers=admin_headers)
    assert msgs_resp.status_code == 200
    msgs = msgs_resp.json()
    assert len(msgs) == 2
    assert msgs[0]["role"] == "user"
    assert msgs[1]["role"] == "assistant"
    assert msgs[1]["account_id"] == acc_b["id"]

    # Follow-up message reuses already running runtime without auto-waking again
    chat2_resp = await client.post(
        f"/api/conversations/{conv2['id']}/chat",
        headers=admin_headers,
        json={"message": "Second message"},
    )
    assert chat2_resp.status_code == 200
    assert chat2_resp.json()["auto_woke"] is False
    assert chat2_resp.json()["runtime_id"] == chat_data["runtime_id"]

    # Deleting an account that still has a bound conversation must fail with 409 Conflict
    del_bound = await client.delete(f"/api/accounts/{acc_b['id']}", headers=admin_headers)
    assert del_bound.status_code == 409

    # Stop Conversation 2 runtime cleanly
    stop_conv2 = await client.post(f"/api/conversations/{conv2['id']}/stop", headers=admin_headers)
    assert stop_conv2.status_code == 200


@pytest.mark.asyncio
async def test_idle_watchdog_stops_expired_runtime(
    client: httpx.AsyncClient,
    admin_headers: Dict[str, str],
    db_session,
) -> None:
    from datetime import timedelta

    from app.models import RuntimeInstance, utcnow
    from app.services.orchestrator import orchestrator

    acc_a, _ = await _create_mock_accounts(client, admin_headers)
    nb_resp = await client.get("/api/notebooks", headers=admin_headers)
    hello_nb = next(n for n in nb_resp.json() if n["filename"] == "hello_gpu_test.ipynb")

    launch = await client.post(
        "/api/runtimes/launch",
        headers=admin_headers,
        json={
            "account_id": acc_a["id"],
            "notebook_id": hello_nb["id"],
            "gpu_type": "T4",
            "mount_drive": False,
            "idle_timeout_minutes": 10,
        },
    )
    assert launch.status_code == 201
    rt_id = launch.json()["id"]
    await _poll_runtime_status(client, admin_headers, rt_id, {"running"})

    # Age last_activity_at beyond the 10-minute idle threshold
    rt_row = await db_session.get(RuntimeInstance, rt_id)
    assert rt_row is not None
    rt_row.last_activity_at = utcnow() - timedelta(minutes=15)
    await db_session.commit()

    stopped_count = await orchestrator.check_idle_runtimes()
    assert stopped_count == 1

    rt_after = (await client.get(f"/api/runtimes/{rt_id}", headers=admin_headers)).json()
    assert rt_after["status"] == "stopped"
    assert rt_after["estimated_cu_consumed"] > 0.0

