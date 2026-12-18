"""Contract checks for the first-party LTX extensions; no network, runtime or notebook required."""
import json
from pathlib import Path
import runpy
from urllib.parse import urlparse

import pytest

from app.services.comfy_graph import graph_is_executable
from app.services.studio_library import apply_param_mapping, parse_mapping


BUNDLES = Path(__file__).resolve().parents[2] / "templates" / "studio_workflows"
GENERATOR = runpy.run_path(str(BUNDLES / "build_ltx.py"))
INPUTS = {
    "t2v-single": set(), "i2v-single": {"image"}, "flf2v": {"image", "last_image"},
    "a2v": {"audio"}, "ai2v": {"audio", "image"}, "t2a": set(),
    "motion-track": {"image"}, "ingredients": {"image"}, "union-control": {"source_video"},
    "inpaint": {"source_video", "mask_video"}, "outpaint": {"source_video"},
}


def load(mode, precision="int8"):
    return json.loads((BUNDLES / f"ltx25-{mode}-{precision}.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("precision", ["int8", "bf16"])
@pytest.mark.parametrize("mode", INPUTS)
def test_ltx_graph_contract(mode, precision):
    record = load(mode, precision)
    assert record == GENERATOR["build"](mode, precision)
    graph = record["workflow"]
    assert graph_is_executable(graph)
    assert record["source"] == "colab-web"
    assert record["engine_family"] == "ltx25"
    assert record["category"] == ("audio" if mode == "t2a" else "video")
    mapping = parse_mapping(record["mapping"], graph)
    assert mapping.keys() == record["mapping"].keys()
    assert {"seed", "prompt", "negative_prompt"} <= mapping.keys()
    assert not ({"steps", "cfg"} & mapping.keys())
    assert mapping.keys() & set().union(*INPUTS.values()) == INPUTS[mode]
    assert ("frames" in mapping) == ("source_video" not in INPUTS[mode])
    assert precision in graph["1"]["inputs"]["unet_name"]
    assert precision in graph["2"]["inputs"]["clip_name"]
    for targets in mapping.values():
        for target in targets:
            key, name = target.split(".", 1)
            assert not isinstance(graph[key]["inputs"][name], list), f"mapping would disconnect {target}"

    # No cycles, disconnected branches, extraneous downloads or imaginary output sockets.
    ports = {
        "LTXVAddGuide": 3, "LTXVCropGuides": 3, "LTXAddVideoICLoRAGuide": 3,
        "LTXAddVideoICLoRAGuideAdvanced": 3, "LTXICLoRALoaderModelOnly": 2,
        "LTXVSeparateAVLatent": 2, "LTXVConditioning": 2, "SamplerCustomAdvanced": 2,
        "GetVideoComponents": 5, "GetImageSize": 3, "ComfyMathExpression": 3,
        "ImagePadForOutpaintTargetSize": 2,
    }
    seen = set()

    def walk(key, stack):
        assert key not in stack, f"cycle at {key}"
        if key in seen:
            return
        for value in graph[key]["inputs"].values():
            if isinstance(value, list):
                source, index = value
                assert 0 <= index < ports.get(graph[source]["class_type"], 1)
                walk(source, stack | {key})
        seen.add(key)

    assert graph["40"]["class_type"] == ("SaveAudioAdvanced" if mode == "t2a" else "SaveVideo")
    walk("40", set())
    assert seen == graph.keys()
    for path, url in record.get("downloads", {}).items():
        source = urlparse(url)
        assert source.scheme == "https" and source.hostname == "huggingface.co"
        assert path == "loras/" + graph["46"]["inputs"]["lora_name"]
        assert source.path.endswith("/resolve/main/" + path.split("/")[1])
        assert graph["22"]["inputs"]["model"] == ["46", 0]
    if mode not in ("a2v", "ai2v"):
        assert not any(n["class_type"] == "LatentUpscaleModelLoader" for n in graph.values())


def test_bookend_guide_chain_and_crop():
    graph = load("flf2v")["workflow"]
    assert [graph[i]["inputs"]["frame_idx"] for i in ("44", "45")] == [0, -1]
    assert graph["45"]["inputs"]["latent"] == ["44", 2]
    assert graph["20"]["inputs"]["video_latent"] == ["45", 2]
    assert graph["49"]["class_type"] == "LTXVCropGuides"
    assert graph["37"]["inputs"]["samples"] == ["49", 2]


@pytest.mark.parametrize("mode", ["a2v", "ai2v", "inpaint", "outpaint"])
def test_frozen_audio_is_muxed_without_regeneration(mode):
    graph = load(mode)["workflow"]
    assert graph["55"]["inputs"]["value"] == 0
    assert graph["56"]["class_type"] == "SetLatentNoiseMask"
    assert graph["20"]["inputs"]["audio_latent"] == graph["30"]["inputs"]["audio_latent"] == ["56", 0]
    assert graph["39"]["inputs"]["audio"] == graph["54"]["inputs"]["audio"]
    if mode in ("a2v", "ai2v"):
        assert graph["44"]["inputs"]["duration"] == ["43", 0]
        assert graph["43"]["inputs"]["values.a"] == graph["14"]["inputs"]["length"]
    else:
        assert graph["39"]["inputs"]["fps"] == ["62", 2]
        assert graph["89"]["inputs"]["audio2"] == ["62", 1]
        assert graph["86"]["class_type"] == graph["82"]["class_type"] == "LTXVLaplacianPyramidBlend"


def test_studio_edits_source_and_mask_together():
    record = load("inpaint")
    graph = record["workflow"]
    apply_param_mapping(graph, parse_mapping(record["mapping"]), {"start_sec": 1.5, "duration_sec": 3.25})
    for key in ("61", "71"):
        assert graph[key]["inputs"]["start_time"] == 1.5
        assert graph[key]["inputs"]["duration"] == 3.25
    assert graph["64"]["inputs"]["length"] == graph["74"]["inputs"]["length"] == ["65", 1]


def test_control_points_and_frame_samples_are_linked():
    record = load("motion-track")
    graph = record["workflow"]
    tracks = json.dumps([[{"x": 22, "y": 40}, {"x": 80, "y": 80}]])
    apply_param_mapping(graph, parse_mapping(record["mapping"]), {"tracks": tracks, "frames": 57})
    assert graph["44"]["inputs"]["points_store"] == tracks
    assert graph["44"]["inputs"]["points_to_sample"] == graph["14"]["inputs"]["length"] == 57
    assert graph["45"]["inputs"]["tracks"] == ["44", 0]
    assert graph["47"]["inputs"]["image"] == ["45", 0]
