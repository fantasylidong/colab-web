from __future__ import annotations

import base64
import io
import zipfile

import pytest
from httpx import AsyncClient

from app.services.orchestrator import resolve_gpu_candidates
from app.services.studio_service import (
    align_h3_dimension,
    align_h3_frames,
    align_seedvr2_batch_frames,
    parse_mixed_prompts,
)


def test_gpu_strategy_and_engine_constraint_helpers() -> None:
    # Strict never downgrades
    assert resolve_gpu_candidates("G4", strategy="strict", min_vram_gb=16) == ["G4"]
    # Fallback respects min_vram_gb floor (40GB excludes L4 24GB & T4 16GB)
    cands = resolve_gpu_candidates("G4", strategy="fallback", min_vram_gb=40)
    assert cands == ["G4", "H100", "A100"]

    # MiniMax H3 32-multiple & 5+17k frames
    assert align_h3_dimension(1270) == 1280
    assert align_h3_dimension(730) == 736
    assert align_h3_frames(100) == 107  # 5 + 17*6 = 107
    assert align_h3_frames(124) == 124  # 5 + 17*7 = 124

    # SeedVR2 4k+1 batch frames
    assert align_seedvr2_batch_frames(10) == 13
    assert align_seedvr2_batch_frames(13) == 13

    # Mixed storyboard parser: headings + WebUI params + LoRA tag
    raw = """### 镜头 1 · 霓虹雨夜
正向: neon cyberpunk alley in rain <lora:h3_turbo:0.9>
负向: blurry, watermark
Size: 1280x736, Steps: 8, CFG: 5.0, Shift: 4.5, Seed: 4242, Frames: 124

### 镜头 2 · 天台对峙
Positive: rooftop duel under lightning
Negative: lowres
Size: 896x1344, Steps: 28, CFG: 3.5"""
    parsed = parse_mixed_prompts(raw)
    assert len(parsed.shots) == 2
    assert parsed.shots[0].title == "镜头 1 · 霓虹雨夜"
    assert parsed.shots[0].width == 1280 and parsed.shots[0].height == 736
    assert parsed.shots[0].steps == 8 and parsed.shots[0].seed == 4242
    assert parsed.shots[0].loras[0].name == "h3_turbo"
    assert parsed.shots[1].width == 896 and parsed.shots[1].height == 1344

    # Markdown table parser
    table_md = """| 镜号 | 画面描述 | 负向 | 尺寸 |
| --- | --- | --- | --- |
| S1 | 晨雾松林水墨画 | watermark | 1024x1024 |
| S2 | 古风侠客特写 | blurry | 832x1248 |"""
    tp = parse_mixed_prompts(table_md)
    assert len(tp.shots) == 2
    assert tp.shots[0].width == 1024
    assert tp.shots[1].negative_prompt == "blurry"


@pytest.mark.asyncio
async def test_studio_workflows_snapshot_tasks_offline_gallery_zip_and_image_gateway(
    client: AsyncClient,
    admin_headers: dict[str, str],
) -> None:
    # 1. Verify 10 built-in workflows and default project seeded
    wfs = (await client.get("/api/studio/workflows", headers=admin_headers)).json()
    assert len(wfs) >= 10
    slugs = {w["slug"] for w in wfs}
    assert {"minimax-h3-fl2va-t2v", "moss-image-sft", "sdxl-inpaint", "seedvr2-upscale"}.issubset(
        slugs
    )

    projs = (await client.get("/api/studio/projects", headers=admin_headers)).json()
    assert any(p["name"] == "默认项目" for p in projs)

    # Create a custom project folder
    proj_resp = await client.post(
        "/api/studio/projects",
        headers=admin_headers,
        json={"name": "赛博短片第一集", "description": "PRO 6000 测试分镜"},
    )
    assert proj_resp.status_code == 201
    custom_proj = proj_resp.json()

    # Import custom workflow JSON & verify delete works for non-builtin
    wf_imp = await client.post(
        "/api/studio/workflows",
        headers=admin_headers,
        json={
            "slug": "custom-test-flow",
            "name": "自定义测试流",
            "category": "custom",
            "engine_family": "generic",
            "workflow_json": {"1": {"class_type": "CLIPTextEncode", "inputs": {"text": ""}}},
        },
    )
    assert wf_imp.status_code == 201
    assert (
        await client.delete(
            f"/api/studio/workflows/{wf_imp.json()['id']}", headers=admin_headers
        )
    ).status_code == 200

    # 2. Submit a MiniMax H3 snapshot task with non-aligned dims & frames -> verify auto alignment + gallery archive
    task_resp = await client.post(
        "/api/studio/tasks",
        headers=admin_headers,
        json={
            "workflow_slug": "minimax-h3-fl2va-t2v",
            "project_id": custom_proj["id"],
            "prompt": "cyberpunk rain street with neon lights",
            "width": 1270,
            "height": 730,
            "frames": 100,
            "steps": 8,
            "loras": [{"name": "style_v1.safetensors", "strength_model": 0.8, "strength_clip": 0.8, "enabled": True}],
        },
    )
    assert task_resp.status_code == 201, task_resp.text
    task = task_resp.json()
    assert task["status"] == "completed"
    assert task["params_snapshot"]["width"] == 1280
    assert task["params_snapshot"]["height"] == 736
    assert task["params_snapshot"]["frames"] == 107
    assert any("32 倍数" in n for n in task["alignment_notes"])
    assert any("5+17k" in n for n in task["alignment_notes"])
    assert len(task["asset_ids"]) == 1

    # 3. Verify MOSS Base shift guardrail warning
    moss_task = (
        await client.post(
            "/api/studio/tasks",
            headers=admin_headers,
            json={
                "workflow_slug": "moss-image-sft",
                "prompt": "ink wash anime poster",
                "moss_variant": "base",
                "shift": 3.5,
                "width": 890,
                "height": 1340,
            },
        )
    ).json()
    assert any("shift >= 4.3" in n for n in moss_task["alignment_notes"])

    # 4. Upload a mask image into offline gallery, favorite, bulk-move, serve media & export ZIP
    up_resp = await client.post(
        "/api/studio/gallery/upload",
        headers=admin_headers,
        files={"file": ("mask_hand.png", b"\x89PNG\r\n\x1a\nfake-mask-bytes", "image/png")},
        data={"project_id": custom_proj["id"], "kind": "mask", "prompt": "hand repair mask"},
    )
    assert up_resp.status_code == 201, up_resp.text
    mask_asset = up_resp.json()

    # Serve media via ?token= query param
    token = admin_headers["Authorization"].split(" ", 1)[1]
    media_r = await client.get(f"/api/studio/gallery/{task['asset_ids'][0]}/media?token={token}")
    assert media_r.status_code == 200
    assert b"<svg" in media_r.content

    # Favorite & search in offline gallery
    fav = await client.patch(
        f"/api/studio/gallery/{task['asset_ids'][0]}",
        headers=admin_headers,
        json={"is_favorite": True},
    )
    assert fav.status_code == 200 and fav.json()["is_favorite"] is True

    fav_list = (
        await client.get(
            "/api/studio/gallery?favorites_only=true&search=cyberpunk", headers=admin_headers
        )
    ).json()
    assert len(fav_list) == 1

    # Multi-select ZIP export with JSON metadata sidecars
    zip_r = await client.post(
        "/api/studio/gallery/zip",
        headers=admin_headers,
        json={"asset_ids": [task["asset_ids"][0], mask_asset["id"]], "include_metadata_json": True},
    )
    assert zip_r.status_code == 200
    zf = zipfile.ZipFile(io.BytesIO(zip_r.content))
    names = zf.namelist()
    assert any(n.endswith(".svg") for n in names)
    assert any(n.endswith(".json") for n in names)

    # 5. OpenAI SDK compatible POST /gateway/v1/images/generations routed via cw_ Virtual API Key
    s1 = (
        await client.post(
            "/api/accounts/oauth/start",
            headers=admin_headers,
            json={"name": "studio-gw-acc", "tier": "ultra"},
        )
    ).json()
    acc = (
        await client.post(
            "/api/accounts/oauth/complete",
            headers=admin_headers,
            json={"flow_id": s1["flow_id"], "code": "mock-studio-gw"},
        )
    ).json()

    conv = (
        await client.post(
            "/api/conversations",
            headers=admin_headers,
            json={
                "title": "画图专用对话",
                "account_id": acc["id"],
                "notebook_id": "ComfyUI_PRO6000_Video_Studio",
                "gpu_type": "G4",
                "mount_drive": False,
            },
        )
    ).json()
    vkey = (
        await client.post(
            f"/api/conversations/{conv['id']}/api-keys",
            headers=admin_headers,
            json={"name": "openai-image-key"},
        )
    ).json()["plain_key"]

    img_r = await client.post(
        "/gateway/v1/images/generations",
        headers={"Authorization": f"Bearer {vkey}"},
        json={
            "model": "moss-sft",
            "prompt": "1girl, ink wash editorial poster, lantern courtyard",
            "size": "832x1248",
            "response_format": "b64_json",
            "project": "角色设定",
            "comfy": {"workflow_id": "moss-image-sft", "steps": 28, "cfg": 3.5, "shift": 3.5},
        },
    )
    assert img_r.status_code == 200, img_r.text
    img_data = img_r.json()
    assert img_data["x_colab_account"]["name"] == "studio-gw-acc"
    assert len(img_data["data"]) == 1
    decoded = base64.b64decode(img_data["data"][0]["b64_json"])
    assert b"<svg" in decoded

    # 6. Verify decoupled drive_account_id & GPU queue cancel endpoint
    s2 = (
        await client.post(
            "/api/accounts/oauth/start",
            headers=admin_headers,
            json={"name": "drive-30tb-acc", "tier": "ultra"},
        )
    ).json()
    drive_acc = (
        await client.post(
            "/api/accounts/oauth/complete",
            headers=admin_headers,
            json={"flow_id": s2["flow_id"], "code": "mock-drive-30tb"},
        )
    ).json()

    rt_launch = await client.post(
        "/api/runtimes/launch",
        headers=admin_headers,
        json={
            "account_id": acc["id"],
            "drive_account_id": drive_acc["id"],
            "notebook_id": "hello_gpu_test",
            "gpu_type": "G4",
            "gpu_strategy": "fallback",
            "min_vram_gb": 40,
            "mount_drive": False,
        },
    )
    assert rt_launch.status_code == 201, rt_launch.text
    rt_body = rt_launch.json()
    assert rt_body["drive_account_id"] == drive_acc["id"]
    assert rt_body["gpu_strategy"] == "fallback"
    assert rt_body["min_vram_gb"] == 40

    cancel_r = await client.post(
        f"/api/runtimes/{rt_body['id']}/cancel-queue", headers=admin_headers
    )
    assert cancel_r.status_code == 200

    # 7. Verify Studio MCP tools via /mcp
    ak = (
        await client.post(
            "/api/agent/keys",
            headers=admin_headers,
            json={"name": "studio-mcp-key", "scopes": ["read", "control", "exec", "comfyui"]},
        )
    ).json()["plain_key"]
    mcp_h = {"Authorization": f"Bearer {ak}"}
    mcp_submit = (
        await client.post(
            "/mcp",
            headers=mcp_h,
            json={
                "jsonrpc": "2.0",
                "id": 101,
                "method": "tools/call",
                "params": {
                    "name": "studio_submit_task",
                    "arguments": {
                        "workflow_slug": "seedvr2-upscale",
                        "prompt": "upscale 2k portrait",
                        "seedvr2_preset": "low_vram",
                    },
                },
            },
        )
    ).json()["result"]
    assert mcp_submit["isError"] is False
    assert mcp_submit["structuredContent"]["status"] == "completed"
    assert mcp_submit["structuredContent"]["params_snapshot"]["blocks_to_swap"] == 16
