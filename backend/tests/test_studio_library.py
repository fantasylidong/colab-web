"""Bundled Studio workflows: loading, mapping-driven parameters, LoRA chaining and MiniMax H3 media."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, List

import httpx
import pytest

from app.models import StudioTask, StudioWorkflow
from app.services.comfy_graph import graph_is_executable
from app.services.comfyui_service import comfyui_service
from app.services.studio_library import (
    H3_GUIDE_NODE,
    WorkflowBuildError,
    adapt_to_installed_nodes,
    apply_h3_frame_interpolation,
    apply_param_mapping,
    chain_extra_loras,
    keyframe_indices,
    load_bundled_workflows,
    parse_mapping,
    required_models,
    wire_h3_media,
    wire_ltx_first_frame,
)
from app.services.studio_service import apply_loras_to_graph, studio_service

from .test_studio_task_lifecycle import FakeComfyUI, _comfy_runtime

BUNDLED = {meta["slug"]: meta for meta in load_bundled_workflows()}


def graph_of(slug: str) -> Dict[str, Any]:
    return copy.deepcopy(BUNDLED[slug]["bundled_graph"])


async def frozen_graph(db_session, task_id: str) -> Dict[str, Any]:
    task = await db_session.get(StudioTask, task_id)
    await db_session.refresh(task)
    return json.loads(task.frozen_graph_json)


# ---------- the files themselves ----------


def test_every_bundled_workflow_is_runnable_and_fully_mapped() -> None:
    assert len(BUNDLED) >= 91
    for slug, meta in BUNDLED.items():
        graph, mapping = meta["bundled_graph"], meta["param_mapping"]
        assert graph_is_executable(graph), slug
        assert mapping, slug
        if meta["source"] != "colab-web":
            assert {"prompt", "seed", "width", "height", "steps"} <= set(mapping), slug
        classes = {n["class_type"] for n in graph.values()}
        if "KSampler" in classes and meta["engine_family"] != 'video_post':
            assert {"steps", "seed", "cfg"} <= mapping.keys(), slug
        if "LoadAudio" in classes:
            assert "audio" in mapping, slug
        if "LoadVideo" in classes and meta["source"] == "colab-web":
            assert "source_video" in mapping, slug
        for targets in mapping.values():
            for target in targets:
                node_id, input_name = target.split(".", 1)
                assert node_id in graph, f"{slug}: {target}"
                # Media loaders and the H3 frame count are inputs of the node they name.
                assert input_name in graph[node_id]["inputs"], f"{slug}: {target}"
        if "SaveGLB" in classes:
            assert meta["category"] == "model"
        elif "SaveVideo" in classes or "VHS_VideoCombine" in classes:
            assert meta["category"] == "video", slug
        elif "SaveAudioAdvanced" in classes:
            assert meta["category"] == "audio", slug
        else:
            assert meta["category"] == "image", slug
        for key in ("width", "height", "steps", "frames"):
            if key in mapping:
                assert meta["default_params"].get(key), (slug, key)
        assert required_models(graph), slug

    assert BUNDLED["h3-fl2va-keyframes-8step-bf16"]["param_mapping"]["frames"] == ["20.length"]
    assert BUNDLED["moss-sft"]["default_params"]["moss_variant"] == "sft"
    assert BUNDLED["moss-base"]["default_params"]["moss_variant"] == "base"
    # The LoRA presets omit "shift" from their mapping; it still reaches the model-sampling node.
    assert BUNDLED["moss-civitai-3415950"]["param_mapping"]["shift"] == ["2.shift"]
    # A slot shipped switched off gets a usable weight for when it is turned on.
    assert BUNDLED["pack-anima-seedvr2"]["lora_slots"] == [
        {"node_id": "6", "name": "anima_hsr_cg.safetensors", "strength_model": 0.8, "strength_clip": 0.8, "enabled": False}
    ]


def test_mapping_shapes_and_values() -> None:
    graph = {"5": {"inputs": {"text": "a"}}, "8": {"inputs": {"seed": 1, "denoise": 1}}, "9": {"inputs": {"seed": 2}}}
    mapping = parse_mapping(
        {
            "prompt": "5.text",
            "seed": ["8.seed", {"node": 9, "input": "seed"}],
            "denoise": {"node": "8", "input": "denoise"},
            "gone": "77.value",
            "broken": 12,
        },
        graph,
    )
    assert mapping == {"prompt": ["5.text"], "seed": ["8.seed", "9.seed"], "denoise": ["8.denoise"]}

    changes = apply_param_mapping(graph, mapping, {"prompt": "b", "seed": 41.0, "denoise": 0.6, "steps": 9})
    assert graph["5"]["inputs"]["text"] == "b"
    assert graph["8"]["inputs"] == {"seed": 41, "denoise": 0.6}  # a baked integer 1 does not truncate 0.6
    assert graph["9"]["inputs"]["seed"] == 41 and len(changes) == 4
    # Empty values keep what the workflow ships with.
    apply_param_mapping(graph, mapping, {"prompt": "", "seed": None})
    assert graph["5"]["inputs"]["text"] == "b" and graph["8"]["inputs"]["seed"] == 41


# ---------- tasks on bundled workflows ----------


@pytest.mark.asyncio
async def test_two_pass_workflow_only_writes_the_inputs_it_maps(
    client: httpx.AsyncClient, admin_headers: Dict[str, str], db_session
) -> None:
    workflows = {w["slug"]: w for w in (await client.get("/api/studio/workflows", headers=admin_headers)).json()}
    dual = workflows["krea2-moss-dual"]
    assert dual["is_builtin"] and dual["graph_source"] == "api" and dual["engine_family"] == "moss"
    assert dual["param_mapping"]["seed"] == ["11.seed", "30.seed"]
    assert {"folder": "diffusion_models", "name": "krea2_turbo_fp8.safetensors"} in dual["required_models"]

    resp = await client.post(
        "/api/studio/tasks",
        headers=admin_headers,
        json={
            "workflow_slug": "krea2-moss-dual",
            "prompt": "a lighthouse in a storm",
            "negative_prompt": "blurry",
            "width": 1024,
            "height": 1536,
            "steps": 40,
            "cfg": 3.4,
            "shift": 5.5,
            "denoise": 0.5,
            "seed": 1234,
            "frames": 81,
            "moss_variant": "sft",
            "node_overrides": {"32.filename_prefix": "Studio/override"},
        },
    )
    assert resp.status_code == 201, resp.text
    task = resp.json()
    graph = await frozen_graph(db_session, task["id"])

    # Second (MOSS) pass takes the requested sampling; the Krea2 turbo pass keeps its own 8 steps / CFG 1.
    assert graph["30"]["inputs"]["steps"] == 40 and graph["30"]["inputs"]["cfg"] == 3.4
    assert graph["30"]["inputs"]["denoise"] == 0.5
    assert graph["11"]["inputs"]["steps"] == 8 and graph["11"]["inputs"]["cfg"] == 1.0
    assert graph["11"]["inputs"]["denoise"] == 1.0
    assert graph["11"]["inputs"]["seed"] == graph["30"]["inputs"]["seed"] == 1234
    assert graph["8"]["inputs"]["text"] == graph["27"]["inputs"]["text"] == "a lighthouse in a storm"
    assert graph["28"]["inputs"]["text"] == "blurry"
    assert (graph["10"]["inputs"]["width"], graph["10"]["inputs"]["height"]) == (1024, 1536)
    assert graph["22"]["inputs"]["shift"] == 5.5
    assert graph["32"]["inputs"]["filename_prefix"] == "Studio/override"

    # The graph loads the Base model, so the request cannot switch the variant; a frame count means
    # nothing to an image workflow and is not recorded as if it had been applied.
    snapshot = task["params_snapshot"]
    assert snapshot["moss_variant"] == "base" and "frames" not in snapshot
    assert any("固定使用 MOSS BASE" in note for note in task["alignment_notes"])
    assert not any(key.startswith("_") for key in snapshot)


@pytest.mark.asyncio
async def test_h3_workflow_aligns_frames_and_ignores_parameters_it_has_no_input_for(
    client: httpx.AsyncClient, admin_headers: Dict[str, str], db_session
) -> None:
    resp = await client.post(
        "/api/studio/tasks",
        headers=admin_headers,
        json={
            "workflow_slug": "h3-fl2va-continue-8step-bf16",
            "prompt": "the camera keeps gliding forward",
            "negative_prompt": "static",
            "width": 550,
            "height": 950,
            "frames": 100,
            "steps": 12,
            "cfg": 6.0,
            "seed": 9,
        },
    )
    task = resp.json()
    graph = await frozen_graph(db_session, task["id"])
    h3 = graph["20"]["inputs"]
    assert (h3["width"], h3["height"], h3["length"]) == (544, 960, 107)
    assert h3["prompt"] == "the camera keeps gliding forward"
    assert graph["22"]["inputs"]["steps"] == 12 and graph["23"]["inputs"]["noise_seed"] == 9
    # ImageFromBatch.length is how many tail frames to take, not the clip length.
    assert graph["3"]["inputs"]["length"] == 5
    assert "cfg" not in task["params_snapshot"]
    assert any("没有负向提示词输入" in note for note in task["alignment_notes"])


# ---------- LoRA slots ----------


def test_extra_loras_are_chained_into_the_model_path() -> None:
    lora = {"name": "style.safetensors", "strength_model": 0.7, "strength_clip": 0.6, "enabled": True}

    # No LoRA node yet: chained after the model-sampling node, and the sampler reads the chain's end.
    moss, changes = apply_loras_to_graph(graph_of("moss-base"), [lora])
    assert moss["extra_lora_1"] == {
        "class_type": "LoraLoaderModelOnly",
        "_meta": {"title": "Extra LoRA · style.safetensors"},
        "inputs": {"model": ["2", 0], "lora_name": "style.safetensors", "strength_model": 0.7},
    }
    assert moss["9"]["inputs"]["model"] == ["extra_lora_1", 0] and changes == ["extra_lora_1.lora(style.safetensors@0.70)"]

    # A checkpoint graph with a full LoRA loader: model and CLIP both continue through the new node.
    sdxl, _ = apply_loras_to_graph(graph_of("hsr-style-1852115"), [lora, {**lora, "name": "second.safetensors"}])
    assert sdxl["extra_lora_1"]["inputs"] == {
        "model": ["2", 0],
        "clip": ["2", 1],
        "lora_name": "style.safetensors",
        "strength_model": 0.7,
        "strength_clip": 0.6,
    }
    assert sdxl["extra_lora_2"]["inputs"]["model"] == ["extra_lora_1", 0]
    assert sdxl["6"]["inputs"]["model"] == ["extra_lora_2", 0]
    assert sdxl["3"]["inputs"]["clip"] == sdxl["4"]["inputs"]["clip"] == ["extra_lora_2", 1]

    # Two-pass graph: style LoRAs belong on the MOSS repaint branch, not on the Krea2 composition pass.
    dual = graph_of("krea2-moss-dual")
    assert chain_extra_loras(dual, [lora]) == ["extra_lora_1"]
    assert dual["30"]["inputs"]["model"] == ["extra_lora_1", 0] and dual["11"]["inputs"]["model"] == ["1", 0]

    # A slot is found by node id or by the file it already loads; switching it off zeroes its weight.
    h3 = graph_of("h3-studio-fast8-mystic-v5")
    patched, _ = apply_loras_to_graph(
        h3,
        [
            {"node_id": "11", "name": "other_turbo.safetensors", "strength_model": 0.9, "enabled": True},
            {"name": "MysticXXX_MMH3-V5-ref2va.safetensors", "strength_model": 0.8, "enabled": False},
        ],
    )
    assert patched["11"]["inputs"] == {"model": ["10", 0], "lora_name": "other_turbo.safetensors", "strength_model": 0.9}
    assert patched["40"]["inputs"]["strength_model"] == 0.0 and "extra_lora_1" not in patched

    # The offline preview graph has no model chain: the LoRA is still recorded on a node of its own.
    preview, _ = apply_loras_to_graph({"4": {"class_type": "KSampler", "inputs": {"seed": 1}}}, [lora])
    assert preview["lora_chain_1"]["inputs"]["lora_name"] == "style.safetensors"


# ---------- MiniMax H3 media ----------


def test_keyframe_indices() -> None:
    assert keyframe_indices(0, 124) == []
    assert keyframe_indices(1, 124) == [0]
    assert keyframe_indices(2, 124) == [0, 123]
    assert keyframe_indices(4, 124) == [0, 41, 82, 123]
    # Continuation: the first frames belong to the previous clip's tail.
    assert keyframe_indices(1, 124, continue_frames=5) == [123]
    assert keyframe_indices(3, 124, continue_frames=22) == [41, 82, 123]
    assert keyframe_indices(3, 9, continue_frames=5) == [5, 6, 8]


def test_h3_reference_images() -> None:
    graph = graph_of("h3-studio-fast8-mystic-v5")
    notes = wire_h3_media(graph, ["a.png", "b.png", "c.png"])
    inputs = graph["20"]["inputs"]
    refs = [graph[inputs[f"ref_images.ref_image_{i}"][0]]["inputs"]["image"] for i in range(3)]
    assert refs == ["a.png", "b.png", "c.png"] and "ref_images.ref_image_3" not in inputs
    assert "1" not in graph  # the placeholder loader is gone
    assert notes == ["H3 已按顺序接入 3 张参考图"]

    # No image: the reference inputs are removed and the clip is generated from the prompt alone.
    graph = graph_of("h3-full-mystic-v5-reference")
    assert wire_h3_media(graph, []) == ["未提供参考图：H3 按纯文生视频执行"]
    assert not any(key.startswith("ref_images") for key in graph["8"]["inputs"]) and "18" not in graph

    # At most nine are used.
    graph = graph_of("h3-studio-fast8-mystic-v5")
    notes = wire_h3_media(graph, [f"{i}.png" for i in range(11)])
    assert "ref_images.ref_image_8" in graph["20"]["inputs"] and "ref_images.ref_image_9" not in graph["20"]["inputs"]
    assert "其余 2 张已忽略" in notes[0]


def test_h3_keyframes_are_anchored_along_the_timeline() -> None:
    def guides(graph: Dict[str, Any]) -> List[Dict[str, Any]]:
        return [n["inputs"] for n in graph.values() if n["class_type"] == H3_GUIDE_NODE]

    one = graph_of("h3-fl2va-keyframes-8step-bf16")
    wire_h3_media(one, ["first.png"])
    assert one[one["20"]["inputs"]["first_frame"][0]]["inputs"]["image"] == "first.png"
    assert "last_frame" not in one["20"]["inputs"] and not guides(one) and "2" not in one

    two = graph_of("h3-fl2va-keyframes-8step-bf16")
    wire_h3_media(two, ["first.png", "last.png"])
    assert two[two["20"]["inputs"]["last_frame"][0]]["inputs"]["image"] == "last.png" and not guides(two)

    four = graph_of("h3-fl2va-keyframes-8step-bf16")
    notes = wire_h3_media(four, ["k0.png", "k1.png", "k2.png", "k3.png"])
    assert notes == ["H3 关键帧已锚定到帧号 0、41、82、123"]
    assert four[four["20"]["inputs"]["first_frame"][0]]["inputs"]["image"] == "k0.png"
    assert four[four["20"]["inputs"]["last_frame"][0]]["inputs"]["image"] == "k3.png"
    middle = sorted(guides(four), key=lambda g: g["frame_idx"])
    assert [g["frame_idx"] for g in middle] == [41, 82]
    assert middle[0]["positive"] == ["20", 0] and middle[1]["positive"][0].startswith("h3_guide_20_1")
    assert middle[0]["vae"] == ["13", 0] and middle[0]["latent"] == ["20", 1]
    # The guider now reads the conditioning at the end of the guide chain.
    assert four["24"]["inputs"]["conditioning"][0].startswith("h3_guide_20_2")

    # Wiring is repeatable: a second dispatch rebuilds the guides instead of stacking new ones.
    wire_h3_media(four, ["k0.png", "k1.png", "k3.png"])
    assert [g["frame_idx"] for g in guides(four)] == [62]
    assert sum(1 for n in four.values() if n["class_type"] == "LoadImage") == 3

    none = graph_of("h3-fl2va-keyframes-8step-bf16")
    assert wire_h3_media(none, []) == ["未提供关键帧：H3 按纯文生视频执行"]
    assert "first_frame" not in none["20"]["inputs"] and "1" not in none and "2" not in none


def test_h3_tail_continuation() -> None:
    graph = graph_of("h3-fl2va-continue-8step-bf16")
    with pytest.raises(WorkflowBuildError, match="需要上一段视频"):
        wire_h3_media(copy.deepcopy(graph), ["target.png"])
    with pytest.raises(WorkflowBuildError, match="17k\\+5"):
        wire_h3_media(copy.deepcopy(graph), [], "prev.mp4", continue_frames=10)

    notes = wire_h3_media(graph, ["target.png"], "prev.mp4", continue_frames=22)
    assert graph["1"]["inputs"]["file"] == "prev.mp4"
    assert graph["3"]["inputs"] == {"image": ["2", 0], "batch_index": -22, "length": 22}
    assert graph["4"]["inputs"]["start_index"] == -0.9167 and graph["4"]["inputs"]["duration"] == 0.9167
    # Frame 0 stays with the tail guide; the single target image closes the clip.
    assert "first_frame" not in graph["20"]["inputs"]
    assert graph[graph["20"]["inputs"]["last_frame"][0]]["inputs"]["image"] == "target.png"
    assert graph["30"]["inputs"]["frame_idx"] == 0 and graph["24"]["inputs"]["conditioning"] == ["30", 0]
    assert "末尾 22 帧" in notes[0] and notes[1] == "H3 关键帧已锚定到帧号 123"

    # Without target images the baked tail length applies and only the video is connected.
    plain = graph_of("h3-fl2va-continue-8step-bf16")
    assert len(wire_h3_media(plain, [], "prev.mp4")) == 1
    assert plain["3"]["inputs"]["length"] == 5


def test_h3_frame_interpolation_and_installed_node_adaptation() -> None:
    graph = graph_of("h3-studio-fast8-mystic-v5")
    notes = apply_h3_frame_interpolation(graph, 60)
    rife = next(n for n in graph.values() if n["class_type"] == "RIFE VFI")
    assert rife["inputs"]["frames"] == ["26", 0] and rife["inputs"]["multiplier"] == 2
    assert graph["28"]["inputs"]["fps"] == 48.0 and graph[graph["28"]["inputs"]["images"][0]]["class_type"] == "ImageBatch"
    assert "60fps" in notes[0] and len(notes) == 2
    size = len(graph)
    assert apply_h3_frame_interpolation(graph, 48) == [] and len(graph) == size  # applied once only
    assert apply_h3_frame_interpolation(graph_of("moss-base"), 48) == []

    crf_schema = [
        "COMFY_DYNAMICCOMBO_V3",
        {
            "options": [
                {
                    "key": "mp4",
                    "inputs": {
                        "required": {
                            "codec": [
                                "COMFY_DYNAMICCOMBO_V3",
                                {
                                    "options": [
                                        {
                                            "key": "h264",
                                            "inputs": {
                                                "required": {
                                                    "encoding": [
                                                        "COMFY_DYNAMICCOMBO_V3",
                                                        {
                                                            "options": [
                                                                {
                                                                    "key": "re-encode",
                                                                    "inputs": {"required": {"crf": ["FLOAT", {}]}},
                                                                }
                                                            ]
                                                        },
                                                    ]
                                                }
                                            },
                                        }
                                    ]
                                },
                            ]
                        }
                    },
                }
            ]
        },
    ]
    h3 = graph_of("h3-studio-fast8-mystic-v5")
    info = {n["class_type"]: {"input": {"required": {}}} for n in h3.values()}
    info["SaveVideo"] = {"input": {"required": {"format": crf_schema}}}
    assert adapt_to_installed_nodes(h3, info, crf=12, check_missing=True) == ["视频按 H.264 CRF 12 重新编码导出"]
    assert h3["29"]["inputs"]["format.codec.encoding.crf"] == 12.0 and h3["29"]["inputs"]["format"] == "mp4"
    # An older ComfyUI without that option leaves SaveVideo alone.
    old = graph_of("h3-studio-fast8-mystic-v5")
    assert adapt_to_installed_nodes(old, {n["class_type"]: {} for n in old.values()}, crf=12) == []
    assert old["29"]["inputs"]["format"] == "auto"

    # SeedVR2 nodes get exactly the scalar inputs the installed version declares.
    pack = graph_of("pack-illustrious-seedvr2")
    info = {n["class_type"]: {"input": {"required": {}}} for n in pack.values()}
    info["SeedVR2VideoUpscaler"] = {
        "input": {
            "required": {"seed": ["INT", {}], "resolution": ["INT", {}], "new_knob": ["INT", {"default": 3}]},
            "optional": {"image": ["IMAGE"], "dit": ["X"], "vae": ["Y"]},
        }
    }
    adapt_to_installed_nodes(pack, info)
    upscaler = pack["12"]["inputs"]
    assert upscaler["new_knob"] == 3 and upscaler["resolution"] == 1280 and "color_correction" not in upscaler

    with pytest.raises(WorkflowBuildError, match="MiniMaxH3ReferenceToVideo"):
        adapt_to_installed_nodes(graph_of("h3-studio-fast8-mystic-v5"), {"KSampler": {}}, check_missing=True)


# ---------- dispatch to a real ComfyUI ----------


@pytest.fixture
def fake_comfy():
    fake = FakeComfyUI({}, {})
    comfyui_service.set_http_client(fake.client)
    comfyui_service._object_info_cache.clear()
    yield fake
    comfyui_service.set_http_client(None)
    comfyui_service._object_info_cache.clear()


@pytest.mark.asyncio
async def test_bundled_h3_workflow_dispatch_uploads_keyframes_and_checks_nodes(
    client: httpx.AsyncClient, admin_headers: Dict[str, str], db_session, test_settings, fake_comfy: FakeComfyUI
) -> None:
    runtime = await _comfy_runtime(client, admin_headers, db_session)
    test_settings.colab_provider = "real"

    async def upload(name: str, mime: str = "image/png") -> str:
        resp = await client.post(
            "/api/studio/gallery/upload", headers=admin_headers, files={"file": (name, b"fake bytes", mime)}
        )
        return resp.json()["id"]

    first, last = await upload("first.png"), await upload("last.png")
    body = {
        "workflow_slug": "h3-fl2va-keyframes-8step-bf16",
        "prompt": "she turns and walks toward the window",
        "runtime_id": runtime.id,
        "reference_asset_ids": [first, last],
        "rife_fps": 48,
    }

    # The machine lacks the MiniMax H3 node pack: the task says so instead of queueing a broken graph.
    fake_comfy.object_info = {"KSampler": {}}
    failed = (await client.post("/api/studio/tasks", headers=admin_headers, json=body)).json()
    assert failed["status"] == "failed" and "MiniMaxH3ImageToVideo" in failed["error_message"]
    assert fake_comfy.prompts == []

    graph = BUNDLED["h3-fl2va-keyframes-8step-bf16"]["bundled_graph"]
    fake_comfy.object_info = {
        n["class_type"]: {"input": {"required": {}}} for n in graph.values()
    } | {"RIFE VFI": {}, "ImageBatch": {}, "ImageFromBatch": {}}
    comfyui_service._object_info_cache.clear()
    done = (await client.post("/api/studio/tasks", headers=admin_headers, json=body)).json()
    assert done["status"] == "completed", done["error_message"]

    sent = fake_comfy.prompts[-1]
    h3 = sent["20"]["inputs"]
    assert h3["prompt"] == "she turns and walks toward the window"
    assert sent[h3["first_frame"][0]]["inputs"]["image"] == f"{first}_first.png"
    assert sent[h3["last_frame"][0]]["inputs"]["image"] == f"{last}_last.png"
    assert fake_comfy.uploads[-2:] == [f"{first}_first.png", f"{last}_last.png"]
    assert any(n["class_type"] == "RIFE VFI" for n in sent.values()) and sent["28"]["inputs"]["fps"] == 48.0
    assert any("关键帧已锚定到帧号 0、123" in note for note in done["alignment_notes"])

    # A continuation without the previous clip fails with what to do about it.
    orphan = (
        await client.post(
            "/api/studio/tasks",
            headers=admin_headers,
            json={"workflow_slug": "h3-fl2va-continue-8step-bf16", "prompt": "go on", "runtime_id": runtime.id},
        )
    ).json()
    assert orphan["status"] == "failed" and "需要上一段视频" in orphan["error_message"]


# ---------- library maintenance ----------


@pytest.mark.asyncio
async def test_existing_database_gains_bundled_workflows_and_keeps_user_graphs(
    client: httpx.AsyncClient, admin_headers: Dict[str, str], db_session, test_settings, tmp_path: Path
) -> None:
    from sqlalchemy import delete, select

    await studio_service.ensure_seeded(db_session)
    # A database first seeded by an older version has none of the bundled workflows.
    await db_session.execute(delete(StudioWorkflow).where(StudioWorkflow.bundled_digest != ""))
    await db_session.commit()
    await studio_service.sync_builtin_workflows(db_session)
    slugs = set((await db_session.execute(select(StudioWorkflow.slug))).scalars().all())
    assert set(BUNDLED) <= slugs

    workflows = {w["slug"]: w for w in (await client.get("/api/studio/workflows", headers=admin_headers)).json()}
    base, sft = workflows["moss-base"], workflows["moss-sft"]

    # The user replaces one graph with their own; the mapping (node ids of the old graph) goes with it.
    custom = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "mine.safetensors"}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "x", "clip": ["1", 1]}},
    }
    replaced = await client.put(
        f"/api/studio/workflows/{base['id']}/graph", headers=admin_headers, json={"workflow_json": custom}
    )
    assert replaced.json()["param_mapping"] == {} and replaced.json()["workflow_json"] == custom

    # The bundled files change (a new upstream release was synced in).
    library = tmp_path / "studio_workflows"
    library.mkdir()
    for slug in ("moss-base", "moss-sft"):
        record = json.loads((test_settings.studio_workflows_dir / f"{slug}.json").read_text(encoding="utf-8"))
        record["workflow"]["9"]["inputs"]["steps"] = 44
        record["name"] += " v2"
        (library / f"{slug}.json").write_text(json.dumps(record), encoding="utf-8")
    test_settings.studio_workflows_dir = library
    await studio_service.sync_builtin_workflows(db_session)

    workflows = {w["slug"]: w for w in (await client.get("/api/studio/workflows", headers=admin_headers)).json()}
    assert workflows["moss-sft"]["workflow_json"]["9"]["inputs"]["steps"] == 44  # untouched copy follows the files
    assert workflows["moss-sft"]["name"].endswith(" v2") and workflows["moss-sft"]["default_params"]["steps"] == 44
    assert workflows["moss-base"]["workflow_json"] == custom  # the user's graph is left alone
    assert sft["id"] == workflows["moss-sft"]["id"]

    # Sending an empty graph puts the shipped graph and mapping back.
    restored = await client.put(
        f"/api/studio/workflows/{base['id']}/graph", headers=admin_headers, json={"workflow_json": {}}
    )
    assert restored.json()["workflow_json"]["9"]["inputs"]["steps"] == 44
    assert restored.json()["param_mapping"]["steps"] == ["9.steps"]
    # Built-ins stay undeletable.
    assert (await client.delete(f"/api/studio/workflows/{base['id']}", headers=admin_headers)).status_code == 400


@pytest.mark.asyncio
async def test_importing_a_workflow_with_its_own_mapping(
    client: httpx.AsyncClient, admin_headers: Dict[str, str], db_session
) -> None:
    graph = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "sdxl.safetensors"}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "first", "clip": ["1", 1]}},
        "3": {"class_type": "KSampler", "inputs": {"seed": 1, "steps": 4, "model": ["1", 0], "positive": ["2", 0]}},
        "4": {"class_type": "KSampler", "inputs": {"seed": 1, "steps": 20, "model": ["1", 0], "latent_image": ["3", 0]}},
    }
    body = {"slug": "my-two-pass", "name": "两段采样", "workflow_json": graph}

    bad = await client.post(
        "/api/studio/workflows", headers=admin_headers, json={**body, "param_mapping": {"steps": "9.steps"}}
    )
    assert bad.status_code == 400 and "steps" in bad.json()["detail"]
    no_graph = await client.post(
        "/api/studio/workflows",
        headers=admin_headers,
        json={**body, "workflow_json": {}, "param_mapping": {"steps": "4.steps"}},
    )
    assert no_graph.status_code == 400

    created = await client.post(
        "/api/studio/workflows",
        headers=admin_headers,
        json={**body, "param_mapping": {"prompt": "2.text", "steps": {"node": 4, "input": "steps"}, "seed": ["3.seed", "4.seed"]}},
    )
    assert created.status_code == 201, created.text
    assert created.json()["param_mapping"] == {"prompt": ["2.text"], "steps": ["4.steps"], "seed": ["3.seed", "4.seed"]}
    assert created.json()["required_models"] == [{"folder": "checkpoints", "name": "sdxl.safetensors"}]

    task = (
        await client.post(
            "/api/studio/tasks",
            headers=admin_headers,
            json={"workflow_slug": "my-two-pass", "prompt": "a fox", "steps": 30, "seed": 5},
        )
    ).json()
    sent = await frozen_graph(db_session, task["id"])
    assert sent["4"]["inputs"]["steps"] == 30 and sent["3"]["inputs"]["steps"] == 4
    assert sent["3"]["inputs"]["seed"] == sent["4"]["inputs"]["seed"] == 5 and sent["2"]["inputs"]["text"] == "a fox"


# ---------- LTX-2.5 ----------


def test_ltx_workflows_are_two_pass_audio_video_graphs() -> None:
    for prec in ("bf16", "int8"):
        for mode in ("t2v", "i2v"):
            meta = BUNDLED[f"ltx25-{mode}-distilled-{prec}"]
            graph = meta["bundled_graph"]
            assert meta["engine_family"] == "ltx25" and meta["category"] == "video"
            assert meta["default_params"] == {"width": 1280, "height": 704, "frames": 121, "sampler": "euler_ancestral", "fps": 24}
            assert {"LTX-2.5", "音画同步", "2x 放大", "Colab Web", prec.upper()} <= set(meta["tags"])
            assert "Drawing Studio" not in meta["tags"]
            assert ("image" in meta["param_mapping"]) == (mode == "i2v")
            folders = {(m["folder"], m["name"]) for m in required_models(graph)}
            assert ("latent_upscale_models", "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors") in folders
            assert any(f == "diffusion_models" and prec in n for f, n in folders)
            # The first pass samples at half the output size; the upscaler brings it back.
            assert graph["14"]["inputs"]["width"] == ["12", 1] and graph["12"]["inputs"]["values.a"] == ["10", 0]
            # Both passes condition on the first frame in image-to-video.
            assert (graph["20"]["inputs"]["video_latent"][0], graph["30"]["inputs"]["video_latent"][0]) == (
                ("19", "28") if mode == "i2v" else ("14", "27")
            )


def test_ltx_first_frame_wiring() -> None:
    graph = graph_of("ltx25-i2v-distilled-bf16")
    notes = wire_ltx_first_frame(graph, ["a.png", "b.png"])
    assert graph["16"]["inputs"]["image"] == "a.png"
    assert any("其余 1 张" in note for note in notes)
    with pytest.raises(WorkflowBuildError, match="首帧"):
        wire_ltx_first_frame(graph_of("ltx25-i2v-distilled-bf16"), [])
    text = graph_of("ltx25-t2v-distilled-bf16")
    assert wire_ltx_first_frame(text, []) == [] and text == graph_of("ltx25-t2v-distilled-bf16")


@pytest.mark.asyncio
async def test_ltx_task_aligns_size_and_frames(client: httpx.AsyncClient, admin_headers: Dict[str, str], db_session) -> None:
    resp = await client.post(
        "/api/studio/tasks",
        headers=admin_headers,
        json={
            "workflow_slug": "ltx25-t2v-distilled-int8",
            "prompt": "waves crash on a black sand beach, gulls cry",
            "negative_prompt": "blurry",
            "width": 1000,
            "height": 560,
            "frames": 100,
            "steps": 30,
            "cfg": 4.0,
            "seed": 7,
        },
    )
    task = resp.json()
    graph = await frozen_graph(db_session, task["id"])
    assert (graph["10"]["inputs"]["value"], graph["11"]["inputs"]["value"]) == (1024, 576)
    assert graph["14"]["inputs"]["length"] == 105 and graph["15"]["inputs"]["frames_number"] == 105
    assert graph["6"]["inputs"]["text"] == "waves crash on a black sand beach, gulls cry"
    assert graph["7"]["inputs"]["text"] == "blurry" and graph["21"]["inputs"]["noise_seed"] == 7
    assert graph["24"]["inputs"]["sigmas"].startswith("1.0, 0.99375")  # steps cannot change the schedule
    assert "steps" not in task["params_snapshot"] and "cfg" not in task["params_snapshot"]
    assert any("8k+1" in note for note in task["alignment_notes"])


@pytest.mark.asyncio
async def test_bundled_ltx_i2v_dispatch_uploads_the_first_frame(
    client: httpx.AsyncClient, admin_headers: Dict[str, str], db_session, test_settings, fake_comfy: FakeComfyUI
) -> None:
    runtime = await _comfy_runtime(client, admin_headers, db_session)
    test_settings.colab_provider = "real"
    graph = BUNDLED["ltx25-i2v-distilled-bf16"]["bundled_graph"]
    fake_comfy.object_info = {n["class_type"]: {"input": {"required": {}}} for n in graph.values()}
    comfyui_service._object_info_cache.clear()

    body = {"workflow_slug": "ltx25-i2v-distilled-bf16", "prompt": "she smiles", "runtime_id": runtime.id}
    missing = (await client.post("/api/studio/tasks", headers=admin_headers, json=body)).json()
    assert missing["status"] == "failed" and "首帧" in missing["error_message"]

    upload = await client.post(
        "/api/studio/gallery/upload", headers=admin_headers, files={"file": ("face.png", b"fake bytes", "image/png")}
    )
    image_id = upload.json()["id"]
    done = (
        await client.post(
            "/api/studio/tasks", headers=admin_headers, json={**body, "reference_asset_ids": [image_id]}
        )
    ).json()
    assert done["status"] == "completed", done["error_message"]
    sent = fake_comfy.prompts[-1]
    assert sent["16"]["inputs"]["image"] == f"{image_id}_face.png"
    assert any("首帧" in note for note in done["alignment_notes"])


def test_sync_keeps_workflows_written_for_colab_web(tmp_path: Path) -> None:
    import shutil
    import subprocess
    import sys

    here = Path(__file__).resolve().parents[2] / "templates" / "studio_workflows"
    work = tmp_path / "studio_workflows"
    work.mkdir()
    shutil.copy(here / "sync.py", work / "sync.py")
    shutil.copy(here / "ltx25-t2v-distilled-bf16.json", work / "ltx25-t2v-distilled-bf16.json")
    (work / "old-upstream.json").write_text(json.dumps({"id": "old-upstream", "workflow": {}}), encoding="utf-8")
    upstream = tmp_path / "upstream" / "workflows"
    upstream.mkdir(parents=True)
    (upstream / "new.json").write_text(
        json.dumps({"id": "new", "workflow": {"1": {"class_type": "KSampler", "inputs": {}}}}), encoding="utf-8"
    )
    subprocess.run([sys.executable, str(work / "sync.py"), str(upstream.parent)], check=True, capture_output=True)
    assert sorted(p.name for p in work.glob("*.json")) == ["ltx25-t2v-distilled-bf16.json", "new.json"]
