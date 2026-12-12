from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from httpx import AsyncClient
from sqlalchemy import select

from app.db import get_session_factory
from app.models import AgentApiKey, RuntimeInstance
from app.services.comfyui_service import (
    DEFAULT_MOCK_WORKFLOW_GRAPH,
    comfyui_service,
    patch_comfyui_workflow,
)


def _mcp_req(req_id: int, method: str, params: dict | None = None) -> dict:
    body: dict = {"jsonrpc": "2.0", "id": req_id, "method": method}
    if params is not None:
        body["params"] = params
    return body


@pytest.mark.asyncio
async def test_mcp_server_end_to_end_multi_account_actions_and_comfyui(
    client: AsyncClient,
    admin_headers: dict[str, str],
) -> None:
    # 1. Seed a Colab account
    start = (
        await client.post(
            "/api/accounts/oauth/start",
            headers=admin_headers,
            json={"name": "ultra-ai", "tier": "ultra", "monthly_cu_budget": 1200},
        )
    ).json()
    acc = (
        await client.post(
            "/api/accounts/oauth/complete",
            headers=admin_headers,
            json={"flow_id": start["flow_id"], "code": "mock-ultra-ai"},
        )
    ).json()

    # 2. Issue a full-scope Agent Control Key + a read-only Agent Key
    full_resp = await client.post(
        "/api/agent/keys",
        headers=admin_headers,
        json={"name": "antigravity-full", "scopes": ["read", "control", "exec", "comfyui"]},
    )
    assert full_resp.status_code == 201, full_resp.text
    full_key_data = full_resp.json()
    full_plain = full_key_data["plain_key"]
    assert full_plain.startswith("cwa_")
    assert full_key_data["can_reveal"] is True

    # Confirm encrypted at rest & reveal works
    async with get_session_factory()() as db:
        row = (
            await db.execute(select(AgentApiKey).where(AgentApiKey.id == full_key_data["id"]))
        ).scalar_one()
        assert full_plain not in row.encrypted_key

    rev = await client.post(
        f"/api/agent/keys/{full_key_data['id']}/reveal", headers=admin_headers
    )
    assert rev.status_code == 200
    assert rev.json()["plain_key"] == full_plain

    ro_resp = await client.post(
        "/api/agent/keys",
        headers=admin_headers,
        json={"name": "observer-readonly", "scopes": ["read"]},
    )
    assert ro_resp.status_code == 201
    ro_headers = {"Authorization": f"Bearer {ro_resp.json()['plain_key']}"}
    mcp_headers = {"Authorization": f"Bearer {full_plain}"}

    # 3. MCP initialize, notification, ping, tools/list, resources
    info = await client.get("/mcp")
    assert info.status_code == 200
    assert info.json()["tool_count"] == 25

    init_r = await client.post(
        "/mcp",
        headers=mcp_headers,
        json=_mcp_req(1, "initialize", {"protocolVersion": "2025-03-26"}),
    )
    assert init_r.status_code == 200, init_r.text
    assert init_r.json()["result"]["serverInfo"]["name"] == "colab-web-mcp"
    assert "Mcp-Session-Id" in init_r.headers

    notif_r = await client.post(
        "/mcp",
        headers=mcp_headers,
        json={"jsonrpc": "2.0", "method": "notifications/initialized"},
    )
    assert notif_r.status_code == 202

    tools_full = (
        await client.post("/mcp", headers=mcp_headers, json=_mcp_req(2, "tools/list"))
    ).json()["result"]["tools"]
    tool_names = {t["name"] for t in tools_full}
    assert len(tools_full) == 25
    assert {
        "colab_launch_notebook",
        "colab_exec_action",
        "colab_exec_code",
        "comfyui_list_workflows",
        "comfyui_queue_workflow",
        "comfyui_get_result",
        "comfyui_interrupt",
    }.issubset(tool_names)

    # Read-only key only sees read-scoped tools and is blocked from control calls
    from app.routers.mcp_server import MCP_TOOL_SCOPE_MAP

    tools_ro = (
        await client.post("/mcp", headers=ro_headers, json=_mcp_req(3, "tools/list"))
    ).json()["result"]["tools"]
    assert len(tools_ro) >= 10
    assert all(MCP_TOOL_SCOPE_MAP[t["name"]] == "read" for t in tools_ro)

    denied = (
        await client.post(
            "/mcp",
            headers=ro_headers,
            json=_mcp_req(
                4,
                "tools/call",
                {
                    "name": "colab_launch_notebook",
                    "arguments": {"account": "ultra-ai", "notebook_id": "hello_gpu_test"},
                },
            ),
        )
    ).json()["result"]
    assert denied["isError"] is True
    assert "Permission denied" in denied["content"][0]["text"]

    # Resources read
    res_list = (
        await client.post("/mcp", headers=mcp_headers, json=_mcp_req(5, "resources/list"))
    ).json()["result"]["resources"]
    assert any(r["uri"] == "colab://notebooks" for r in res_list)
    res_read = (
        await client.post(
            "/mcp",
            headers=mcp_headers,
            json=_mcp_req(6, "resources/read", {"uri": "colab://accounts"}),
        )
    ).json()["result"]["contents"]
    assert "ultra-ai" in res_read[0]["text"]

    # 4. Inspect ComfyUI notebook schema & semantic actions via MCP
    schema_call = (
        await client.post(
            "/mcp",
            headers=mcp_headers,
            json=_mcp_req(
                7,
                "tools/call",
                {
                    "name": "colab_get_notebook_schema",
                    "arguments": {
                        "notebook_id": "ComfyUI_PRO6000_Video_Studio",
                        "param_filter": "WAN",
                    },
                },
            ),
        )
    ).json()["result"]
    assert schema_call["isError"] is False
    schema_data = schema_call["structuredContent"]
    action_names = {a["name"] for a in schema_data["actions"]}
    assert {"download_custom_lora", "save_plugin_snapshot", "inspect_drive_storage"}.issubset(
        action_names
    )
    assert len(schema_data["params"]) >= 1

    # 5. Launch ComfyUI on account by NAME ('ultra-ai') with mount_drive=True
    launch_call = (
        await client.post(
            "/mcp",
            headers=mcp_headers,
            json=_mcp_req(
                8,
                "tools/call",
                {
                    "name": "colab_launch_notebook",
                    "arguments": {
                        "account": "ultra-ai",
                        "notebook_id": "ComfyUI_PRO6000_Video_Studio",
                        "gpu_type": "G4",
                        "auto_retry_on_busy": True,
                        "max_queue_minutes": 1,
                        "mount_drive": True,
                    },
                },
            ),
        )
    ).json()["result"]
    assert launch_call["isError"] is False
    rt_id = launch_call["structuredContent"]["runtime_id"]

    milestones = launch_call["structuredContent"]["milestones_path"]
    assert milestones == f"/api/agent/runtimes/{rt_id}/milestones"
    assert (await client.get(milestones)).status_code == 401
    feed = await asyncio.wait_for(client.get(milestones, headers=ro_headers), 5)
    assert feed.status_code == 200 and feed.headers["content-type"].startswith("text/event-stream")
    messages = [json.loads(line[6:]) for line in feed.text.splitlines() if line.startswith("data: ")]
    assert [m["event"] for m in messages] == ["allocated", "waiting_drive_auth"]
    assert all(set(m) == {"event", "runtime_id", "status", "gpu_type"} and m["gpu_type"] == "G4" for m in messages)
    async with get_session_factory()() as db:
        assert (await db.get(RuntimeInstance, rt_id)).allocated_at is not None

    # The allocation feed closed for the actionable Drive consent step.
    status_data = {}
    for _ in range(40):
        st_call = (
            await client.post(
                "/mcp",
                headers=mcp_headers,
                json=_mcp_req(
                    9,
                    "tools/call",
                    {"name": "colab_get_runtime_status", "arguments": {"runtime_id": rt_id}},
                ),
            )
        ).json()["result"]
        status_data = st_call["structuredContent"]
        if status_data["status"] == "waiting_drive_auth":
            break
        await asyncio.sleep(0.05)
    assert status_data["status"] == "waiting_drive_auth"
    assert status_data["drive_auth_url"].startswith("https://accounts.google.com/")

    # Submit Drive code via MCP and wait until running
    drive_call = (
        await client.post(
            "/mcp",
            headers=mcp_headers,
            json=_mcp_req(
                10,
                "tools/call",
                {
                    "name": "colab_submit_drive_code",
                    "arguments": {"runtime_id": rt_id, "code": "mock-drive-mcp-ok"},
                },
            ),
        )
    ).json()["result"]
    assert drive_call["isError"] is False

    for _ in range(40):
        st_call = (
            await client.post(
                "/mcp",
                headers=mcp_headers,
                json=_mcp_req(
                    11,
                    "tools/call",
                    {"name": "colab_get_runtime_status", "arguments": {"runtime_id": rt_id}},
                ),
            )
        ).json()["result"]
        status_data = st_call["structuredContent"]
        if status_data["status"] == "running":
            break
        await asyncio.sleep(0.05)
    assert status_data["status"] == "running"
    assert any(ev["event"] == "service_ready" for ev in status_data["events"])

    # 6. Run semantic action (download_custom_lora) & ad-hoc code with custom @@COLAB_WEB_EVENT
    act_call = (
        await client.post(
            "/mcp",
            headers=mcp_headers,
            json=_mcp_req(
                12,
                "tools/call",
                {
                    "name": "colab_exec_action",
                    "arguments": {
                        "runtime_id": rt_id,
                        "action": "download_custom_lora",
                        "params": {"HF_REPO_ID": "demo/my-lora", "HF_FILE_PATH": "style.safetensors"},
                    },
                },
            ),
        )
    ).json()["result"]
    assert act_call["isError"] is False
    assert act_call["structuredContent"]["ok"] is True
    assert act_call["structuredContent"]["cells"] == [5]

    code_call = (
        await client.post(
            "/mcp",
            headers=mcp_headers,
            json=_mcp_req(
                13,
                "tools/call",
                {
                    "name": "colab_exec_code",
                    "arguments": {
                        "runtime_id": rt_id,
                        "code": 'print(\'@@COLAB_WEB_EVENT:{"event":"custom_done","data":{"ok":true}}\')',
                    },
                },
            ),
        )
    ).json()["result"]
    assert code_call["isError"] is False
    assert code_call["structuredContent"]["ok"] is True
    assert any(e["event"] == "custom_done" for e in code_call["structuredContent"]["events"])

    # 7. ComfyUI Workflow Bridge end-to-end via MCP
    wfs_call = (
        await client.post(
            "/mcp",
            headers=mcp_headers,
            json=_mcp_req(
                14,
                "tools/call",
                {"name": "comfyui_list_workflows", "arguments": {"runtime_id": rt_id}},
            ),
        )
    ).json()["result"]
    assert wfs_call["isError"] is False
    assert len(wfs_call["structuredContent"]["workflows"]) >= 4

    q_call = (
        await client.post(
            "/mcp",
            headers=mcp_headers,
            json=_mcp_req(
                15,
                "tools/call",
                {
                    "name": "comfyui_queue_workflow",
                    "arguments": {
                        "runtime_id": rt_id,
                        "workflow_name": "08_MiniMaxH3_T2V_AudioVideo.json",
                        "positive_prompt": "赛博朋克雨夜航拍镜头",
                        "negative_prompt": "模糊, 水印",
                        "seed": 20261203,
                        "steps": 18,
                    },
                },
            ),
        )
    ).json()["result"]
    assert q_call["isError"] is False
    prompt_id = q_call["structuredContent"]["prompt_id"]
    assert prompt_id
    assert len(q_call["structuredContent"]["patched_fields"]) >= 4

    res_call = (
        await client.post(
            "/mcp",
            headers=mcp_headers,
            json=_mcp_req(
                16,
                "tools/call",
                {
                    "name": "comfyui_get_result",
                    "arguments": {"runtime_id": rt_id, "prompt_id": prompt_id},
                },
            ),
        )
    ).json()["result"]
    assert res_call["isError"] is False
    job_data = res_call["structuredContent"]
    assert job_data["status"] == "completed"
    assert len(job_data["outputs"]) == 1
    assert job_data["outputs"][0]["filename"].endswith(".mp4")
    assert "/view?" in job_data["outputs"][0]["view_url"]

    # Interrupt & stop via MCP
    int_call = (
        await client.post(
            "/mcp",
            headers=mcp_headers,
            json=_mcp_req(
                17,
                "tools/call",
                {"name": "comfyui_interrupt", "arguments": {"runtime_id": rt_id}},
            ),
        )
    ).json()["result"]
    assert int_call["isError"] is False

    stop_call = (
        await client.post(
            "/mcp",
            headers=mcp_headers,
            json=_mcp_req(
                18,
                "tools/call",
                {"name": "colab_stop_runtime", "arguments": {"runtime_id": rt_id}},
            ),
        )
    ).json()["result"]
    assert stop_call["isError"] is False
    assert stop_call["structuredContent"]["status"] == "stopped"

    # 8. Revoke Agent Key -> rejected with 401
    del_r = await client.delete(
        f"/api/agent/keys/{full_key_data['id']}", headers=admin_headers
    )
    assert del_r.status_code == 200
    after_revoke = await client.post(
        "/mcp", headers=mcp_headers, json=_mcp_req(19, "ping")
    )
    assert after_revoke.status_code == 401


@pytest.mark.asyncio
async def test_comfyui_http_bridge_and_workflow_patcher(
    client: AsyncClient,
    admin_headers: dict[str, str],
) -> None:
    # Verify semantic + dot-path workflow patching
    patched, changes = patch_comfyui_workflow(
        DEFAULT_MOCK_WORKFLOW_GRAPH,
        positive_prompt="golden hour mountain drone shot",
        negative_prompt="artifacts, jitter",
        seed=777,
        steps=16,
        width=1024,
        height=576,
        frames=97,
        node_overrides={"4.inputs.cfg": 7.2},
    )
    assert patched["1"]["inputs"]["text"] == "golden hour mountain drone shot"
    assert patched["2"]["inputs"]["text"] == "artifacts, jitter"
    assert patched["3"]["inputs"]["width"] == 1024
    assert patched["3"]["inputs"]["height"] == 576
    assert patched["3"]["inputs"]["length"] == 97
    assert patched["4"]["inputs"]["seed"] == 777
    assert patched["4"]["inputs"]["steps"] == 16
    assert patched["4"]["inputs"]["cfg"] == 7.2
    assert len(changes) >= 8

    # Test real HTTP call path via httpx.MockTransport
    seen_requests: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append((request.method, str(request.url)))
        path = request.url.path
        if path == "/queue":
            return httpx.Response(200, json={"queue_running": [["job1"]], "queue_pending": []})
        if path == "/system_stats":
            return httpx.Response(
                200,
                json={
                    "devices": [
                        {
                            "name": "NVIDIA RTX PRO 6000",
                            "vram_free": 70 * 1024 * 1024 * 1024,
                            "vram_total": 96 * 1024 * 1024 * 1024,
                        }
                    ]
                },
            )
        if path == "/prompt":
            body = json.loads(request.content.decode("utf-8"))
            assert body["prompt"]["1"]["inputs"]["text"] == "test http prompt"
            return httpx.Response(200, json={"prompt_id": "real-p-123", "number": 5})
        if path == "/history/real-p-123":
            return httpx.Response(
                200,
                json={
                    "real-p-123": {
                        "status": {"status_str": "success", "completed": True, "messages": []},
                        "outputs": {
                            "9": {
                                "videos": [
                                    {
                                        "filename": "output_2k.mp4",
                                        "subfolder": "renders",
                                        "type": "output",
                                    }
                                ]
                            }
                        },
                    }
                },
            )
        if path == "/interrupt":
            return httpx.Response(200, json={})
        return httpx.Response(404, json={"error": "not found"})

    # Create a mock running runtime in DB
    start = (
        await client.post(
            "/api/accounts/oauth/start",
            headers=admin_headers,
            json={"name": "comfy-http-acc", "tier": "pro_plus"},
        )
    ).json()
    acc = (
        await client.post(
            "/api/accounts/oauth/complete",
            headers=admin_headers,
            json={"flow_id": start["flow_id"], "code": "mock-http-acc"},
        )
    ).json()

    async with get_session_factory()() as db:
        rt = RuntimeInstance(
            session_name="cw-comfy-http-test",
            account_id=acc["id"],
            notebook_id="ComfyUI_PRO6000_Video_Studio",
            gpu_type="G4",
            status="running",
            service_type="comfyui",
            remote_port=8188,
            local_upstream_url="http://127.0.0.1:8188",
            public_url="https://comfy.example.com",
        )
        db.add(rt)
        await db.commit()
        rt_id = rt.id

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    comfyui_service.set_http_client(mock_http)
    try:
        q_status = (
            await client.get(
                f"/api/agent/runtimes/{rt_id}/comfyui/queue", headers=admin_headers
            )
        ).json()
        assert q_status["queue_running"] == 1
        assert q_status["gpu_name"] == "NVIDIA RTX PRO 6000"
        assert q_status["vram_total_mb"] == 96 * 1024

        queued = (
            await client.post(
                f"/api/agent/runtimes/{rt_id}/comfyui/queue",
                headers=admin_headers,
                json={
                    "workflow_json": DEFAULT_MOCK_WORKFLOW_GRAPH,
                    "positive_prompt": "test http prompt",
                    "seed": 99,
                },
            )
        ).json()
        assert queued["prompt_id"] == "real-p-123"
        assert queued["queue_number"] == 5

        hist = (
            await client.get(
                f"/api/agent/runtimes/{rt_id}/comfyui/history/real-p-123",
                headers=admin_headers,
            )
        ).json()
        assert hist["status"] == "completed"
        assert hist["outputs"][0]["filename"] == "output_2k.mp4"
        assert hist["outputs"][0]["view_url"].startswith("https://comfy.example.com/view?")

        inter = await client.post(
            f"/api/agent/runtimes/{rt_id}/comfyui/interrupt", headers=admin_headers
        )
        assert inter.status_code == 200
        assert ("POST", "http://127.0.0.1:8188/interrupt") in seen_requests
    finally:
        comfyui_service.set_http_client(None)
        await mock_http.aclose()
