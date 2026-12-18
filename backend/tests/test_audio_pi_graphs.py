"""Contract tests for the local music, sound effects and accelerated H3 graphs."""
from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from app.services.comfy_graph import graph_is_executable
from app.services.studio_library import apply_param_mapping, parse_mapping, wire_h3_media


ROOT = Path(__file__).resolve().parents[2] / "templates" / "studio_workflows"
ACE = "audio-ace-step-15-turbo"
MMA = "audio-mmaudio-44k-video"
POSE = "h3pose-fun-union-4step-int8"
PI = {steps: f"pih3-15-dwd-{steps}step-int8" for steps in (2, 4)}


def _record(slug):
    return json.loads((ROOT / f"{slug}.json").read_text(encoding="utf-8"))


def _inputs(graph, class_type):
    (node,) = [n for n in graph.values() if n["class_type"] == class_type]
    return node["inputs"]


@pytest.mark.parametrize("slug", [ACE, MMA, POSE, *PI.values()])
def test_active_graph_has_no_unused_branches_or_weights(slug):
    record = _record(slug)
    graph = record["workflow"]
    assert record["source"] == "colab-web" and record["id"] == slug
    assert graph_is_executable(graph)
    output = "SaveAudioAdvanced" if slug == ACE else "SaveVideo"
    (root,) = [nid for nid, node in graph.items() if node["class_type"] == output]
    visited = set()

    def visit(nid, path):
        assert nid not in path, f"cycle at {nid}"
        if nid not in visited:
            for value in graph[nid]["inputs"].values():
                if isinstance(value, list):
                    upstream, index = value
                    assert isinstance(index, int) and index >= 0
                    visit(upstream, path | {nid})
            visited.add(nid)

    visit(root, set())
    assert visited == graph.keys()
    weights = {
        v for node in graph.values() for v in node["inputs"].values()
        if isinstance(v, str) and v.endswith(".safetensors")
    }
    assert {Path(path).name for path in record["downloads"]} == weights
    for path, url in record["downloads"].items():
        parts = urlsplit(url)
        assert parts.scheme == "https" and parts.netloc == "huggingface.co"
        assert "/resolve/main/" in parts.path and parts.path.endswith("/" + Path(path).name)


def test_ace_seed_duration_and_lyrics_follow_the_request():
    record = _record(ACE)
    graph = record["workflow"]
    apply_param_mapping(graph, parse_mapping(record["mapping"]), {
        "prompt": "light orchestral", "lyrics": "山间的风", "duration_sec": 12.5, "bpm": 110, "seed": 73,
    })
    encoder = _inputs(graph, "TextEncodeAceStepAudio1.5")
    assert encoder["duration"] == _inputs(graph, "EmptyAceStep1.5LatentAudio")["seconds"] == 12.5
    assert encoder["seed"] == _inputs(graph, "KSampler")["seed"] == 73
    assert (encoder["tags"], encoder["lyrics"], encoder["bpm"]) == ("light orchestral", "山间的风", 110)
    assert _inputs(graph, "SaveAudioAdvanced")["format"] == "flac"


def test_mmaudio_conditions_at_25_fps_but_keeps_source_frames_and_rate():
    record = _record(MMA)
    graph = record["workflow"]
    mapping = parse_mapping(record["mapping"])
    assert mapping["source_video"] == ["1.file", "7.video"]
    apply_param_mapping(graph, mapping, {"start_sec": 2.5, "duration_sec": 4.5})
    trim = _inputs(graph, "Video Slice")
    conditioning = _inputs(graph, "VHS_LoadVideoFFmpeg")
    assert trim["start_time"] == conditioning["start_time"] == 2.5
    assert trim["duration"] == 4.5 and conditioning["force_rate"] == 25
    sampler = _inputs(graph, "MMAudioSampler")
    assert sampler["images"] == ["7", 0] and sampler["duration"] == ["5", 0]
    assert graph["5"]["inputs"]["values.b"] == ["3", 2]
    output = _inputs(graph, "CreateVideo")
    assert output["images"] == ["3", 0] and output["fps"] == ["3", 2] and output["audio"] == ["10", 0]


@pytest.mark.parametrize("steps", [2, 4])
def test_dwd_adapter_and_schedule_are_an_indivisible_pair(steps):
    record = _record(PI[steps])
    graph = record["workflow"]
    assert "steps" not in record["mapping"]
    scheduler = _inputs(graph, "pi-Flow Scheduler")
    assert scheduler["steps"] == steps and scheduler["max_raw_t"] == 1.0
    assert scheduler["final_step_size_scale"] == 0.5
    assert f"1_5_{steps}step_dwd_" in _inputs(graph, "Load LakonLab Adapter")["adapter_name"]
    assert _inputs(graph, "DWD Decode")["samples"] == _inputs(graph, "VAEDecodeAudio")["samples"]
    assert all(n["class_type"] != "VAEDecode" for n in graph.values())
    wire_h3_media(graph, ["first.png", "last.png"])
    inputs = _inputs(graph, "MiniMaxH3ImageToVideo")
    for role, filename in (("first_frame", "first.png"), ("last_frame", "last.png")):
        assert graph[inputs[role][0]]["inputs"]["image"] == filename


def test_pose_control_uses_trimmed_input_and_updates_both_frame_counts():
    record = _record(POSE)
    graph = record["workflow"]
    assert record["mapping"]["source_video"] == "8.file"
    apply_param_mapping(graph, parse_mapping(record["mapping"]), {"frames": 175, "start_sec": 1.25})
    assert _inputs(graph, "MiniMaxH3ReferenceToVideo")["length"] == _inputs(graph, "PrimitiveInt")["value"] == 175
    assert _inputs(graph, "Video Slice")["start_time"] == 1.25
    assert _inputs(graph, "ComfyMathExpression")["expression"] == "a / 24"
    control = _inputs(graph, "MiniMaxH3FunControlNetApply")
    assert graph[control["control_video"][0]]["class_type"] == "SDPoseDrawKeypoints"
    assert _inputs(graph, "BasicGuider")["model"] == _inputs(graph, "BasicScheduler")["model"]
