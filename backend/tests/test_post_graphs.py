"""Invariants of the bundled native ComfyUI video postprocessors (no GPU required)."""
import json
from pathlib import Path

import pytest

from app.services.comfy_graph import graph_is_executable
from app.services.studio_library import apply_param_mapping, parse_mapping


WORKFLOWS = Path(__file__).resolve().parents[2] / "templates" / "studio_workflows"
INTERPOLATION = ("rife", "film")
UPSCALE = ("seedvr2-3b-int8", "relayvsr-x2", "relayvsr-x4")


def record(slug):
    return json.loads((WORKFLOWS / f"post-{slug}.json").read_text(encoding="utf-8"))


def link(graph, class_type, port=0):
    (node_id,) = [key for key, node in graph.items() if node["class_type"] == class_type]
    return [node_id, port]


def inputs(graph, class_type):
    return graph[link(graph, class_type)[0]]["inputs"]


@pytest.mark.parametrize("slug", (*UPSCALE, *INTERPOLATION, "sam3", "depth-anything-3"))
def test_native_post_graph_uses_one_trimmed_source_and_saves_video(slug):
    data = record(slug)
    graph = data["workflow"]
    assert graph_is_executable(graph)
    assert data["engine_family"] == "video_post"
    mapping = parse_mapping(data["mapping"], graph)
    src = link(graph, "LoadVideo")[0]
    assert mapping["source_video"] == [src + ".file"]
    apply_param_mapping(graph, mapping, {"start_sec": 0.75, "duration_sec": 2.5, "source_video": "unused.mp4"})
    assert graph[src]["inputs"]["file"] != "unused.mp4"  # supplied only after the runtime upload
    assert inputs(graph, "Video Slice") == {
        "video": [src, 0], "start_time": 0.75, "duration": 2.5, "strict_duration": False,
    }
    assert inputs(graph, "GetVideoComponents")["video"] == link(graph, "Video Slice")
    video = inputs(graph, "CreateVideo")
    assert video["audio"] == link(graph, "GetVideoComponents", 1)
    if slug not in INTERPOLATION:
        assert video["fps"] == link(graph, "GetVideoComponents", 2)
    save = inputs(graph, "SaveVideo")
    assert (save["video"], save["format"], save["format.codec"]) == (link(graph, "CreateVideo"), "mp4", "h264")

    # A disabled subgraph, dangling port or stray model loader should not survive bundling.
    seen = set()
    weights = set()

    def visit(key, ancestors):
        assert key not in ancestors
        if key in seen:
            return
        seen.add(key)
        for value in graph[key]["inputs"].values():
            if isinstance(value, list):
                parent, port = value
                assert isinstance(port, int) and port >= 0
                visit(parent, ancestors | {key})
            elif isinstance(value, str) and value.endswith(".safetensors"):
                weights.add(value)

    visit(link(graph, "SaveVideo")[0], set())
    assert seen == set(graph)
    assert weights == {Path(path).name for path in data["downloads"]}
    for path, url in data["downloads"].items():
        assert url.startswith("https://huggingface.co/Comfy-Org/") and url.endswith("/resolve/main/" + path)


@pytest.mark.parametrize("slug", INTERPOLATION)
def test_interpolation_preserves_duration_at_multiplied_fps(slug):
    data = record(slug)
    graph = data["workflow"]
    apply_param_mapping(graph, parse_mapping(data["mapping"]), {"multiplier": 3})
    factor = link(graph, "PrimitiveInt")
    assert graph[factor[0]]["inputs"]["value"] == 3
    assert inputs(graph, "FrameInterpolate")["multiplier"] == factor
    create = inputs(graph, "CreateVideo")
    assert graph[create["fps"][0]]["inputs"] == {
        "expression": "a * b", "values.a": link(graph, "GetVideoComponents", 2), "values.b": factor,
    }
    # FrameInterpolate returns (N-1)*M+1 frames. Hold the last for M-1 more to give exactly N*M.
    assert create["images"] == link(graph, "BatchImagesNode")
    assert inputs(graph, "BatchImagesNode") == {
        "images.image0": link(graph, "FrameInterpolate"), "images.image1": link(graph, "RepeatImageBatch"),
    }
    tail = inputs(graph, "RepeatImageBatch")
    assert tail["image"] == link(graph, "ImageFromBatch")
    assert inputs(graph, "ImageFromBatch")["batch_index"] == -1
    amount, port = tail["amount"]
    assert port == 1 and graph[amount]["inputs"] == {"expression": "a - 1", "values.a": factor}


@pytest.mark.parametrize("factor", ("x2", "x4"))
def test_relayvsr_checkpoint_pair_is_not_interchangeable(factor):
    graph = record("relayvsr-" + factor)["workflow"]
    assert inputs(graph, "UNETLoader")["unet_name"].startswith(f"relayvsr_{factor}_")
    assert inputs(graph, "VAELoader")["vae_name"] == f"relayvsr_flash_vae_{factor}_fp32.safetensors"
    assert inputs(graph, "VSRDecode")["images"] == inputs(graph, "RelayVSRConditioning")["images"]
    assert inputs(graph, "KSampler")["steps"] == 1


def test_seedvr2_chunks_before_sampling_and_merges_before_decode():
    data = record("seedvr2-3b-int8")
    graph = data["workflow"]
    apply_param_mapping(graph, parse_mapping(data["mapping"]), {"scale_by": 1.5})
    assert inputs(graph, "ResizeImageMaskNode")["resize_type.multiplier"] == 1.5
    chunk = link(graph, "SeedVR2TemporalChunk")
    assert inputs(graph, "SeedVR2Conditioning")["vae_conditioning"] == inputs(graph, "KSampler")["latent_image"] == chunk
    assert inputs(graph, "SeedVR2TemporalMerge") == {
        "latents": link(graph, "KSampler"), "temporal_overlap": link(graph, "SeedVR2TemporalChunk", 1),
    }
    assert inputs(graph, "VAEDecode")["samples"] == link(graph, "SeedVR2TemporalMerge")


def test_sam3_outputs_one_union_mask_per_frame_not_a_preview():
    data = record("sam3")
    graph = data["workflow"]
    apply_param_mapping(graph, parse_mapping(data["mapping"]), {"prompt": "bicycle"})
    assert inputs(graph, "CLIPTextEncode")["text"] == "bicycle"
    assert inputs(graph, "SAM3_Detect")["individual_masks"] is False
    assert inputs(graph, "MaskToImage")["mask"] == link(graph, "SAM3_Detect")
    assert inputs(graph, "CreateVideo")["images"] == link(graph, "MaskToImage")
