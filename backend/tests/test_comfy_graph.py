"""UI (editor) workflow -> API prompt conversion and semantic patching.

The synthetic workflows below reproduce the structures found in current official ComfyUI templates:
subgraphs whose promoted widget values live on the instance node, older "proxy widget" subgraphs
whose values stay on the inner nodes, inputs wired from the parent graph, bypassed and muted nodes,
auto-growing inputs, seed control widgets, and legacy Reroute / PrimitiveNode helpers.
"""
from __future__ import annotations

import copy
from typing import Any, Dict, List

import pytest

from app.services.comfy_graph import (
    WorkflowConversionError,
    convert_ui_workflow,
    graph_is_executable,
    is_ui_workflow,
    patch_prompt_graph,
)

COMBO = ["a", "b"]


def _spec(required: Dict[str, Any], optional: Dict[str, Any] | None = None) -> Dict[str, Any]:
    return {"input": {"required": required, "optional": optional or {}}}


OBJECT_INFO: Dict[str, Any] = {
    "ResolutionSelector": _spec({"aspect_ratio": [COMBO], "megapixels": ["FLOAT", {}], "multiple": ["INT", {}]}),
    "LoadImage": _spec({"image": [COMBO, {"image_upload": True}]}),
    "SaveVideo": _spec({"video": ["VIDEO"], "filename_prefix": ["STRING", {}], "format": [COMBO], "codec": [COMBO]}),
    "CLIPLoader": _spec({"clip_name": [COMBO], "type": [COMBO]}, {"device": [COMBO]}),
    "CLIPTextEncode": _spec({"text": ["STRING", {"multiline": True}], "clip": ["CLIP"]}),
    "EmptyHunyuanLatentVideo": _spec(
        {"width": ["INT", {}], "height": ["INT", {}], "length": ["INT", {}], "batch_size": ["INT", {}]}
    ),
    "KSampler": _spec(
        {
            "model": ["MODEL"],
            "seed": ["INT", {"control_after_generate": True}],
            "steps": ["INT", {}],
            "cfg": ["FLOAT", {}],
            "sampler_name": [COMBO],
            "scheduler": [COMBO],
            "positive": ["CONDITIONING"],
            "negative": ["CONDITIONING"],
            "latent_image": ["LATENT"],
            "denoise": ["FLOAT", {}],
        }
    ),
    "PrimitiveFloat": _spec({"value": ["FLOAT", {}]}),
    "PrimitiveInt": _spec({"value": ["INT", {"control_after_generate": True}]}),
    "PrimitiveStringMultiline": _spec({"value": ["STRING", {"multiline": True}]}),
    "PrimitiveBoolean": _spec({"value": ["BOOLEAN", {}]}),
    "ComfySwitchNode": _spec({"switch": ["BOOLEAN", {}], "on_false": ["COMFY_MATCHTYPE_V3"], "on_true": ["COMFY_MATCHTYPE_V3"]}),
    "ComfyMathExpression": _spec({"expression": ["STRING", {}], "values": ["COMFY_AUTOGROW_V3", {}]}),
    "LoraLoaderModelOnly": _spec({"model": ["MODEL"], "lora_name": [COMBO], "strength_model": ["FLOAT", {}]}),
    "UNETLoader": _spec({"unet_name": [COMBO], "weight_dtype": [COMBO]}),
    "CreateVideo": _spec({"images": ["IMAGE"], "fps": ["FLOAT", {}]}, {"audio": ["AUDIO"]}),
    "PreviewImage": _spec({"images": ["IMAGE"]}),
}


def _sock(name: str, type_: str, link: Any = None, widget: bool = False) -> Dict[str, Any]:
    entry: Dict[str, Any] = {"name": name, "type": type_, "link": link}
    if widget:
        entry["widget"] = {"name": name}
    return entry


def _link(link_id: int, origin: int, origin_slot: int, target: int, target_slot: int, type_: str) -> Dict[str, Any]:
    return {
        "id": link_id,
        "origin_id": origin,
        "origin_slot": origin_slot,
        "target_id": target,
        "target_slot": target_slot,
        "type": type_,
    }


def build_workflow() -> Dict[str, Any]:
    """Root graph -> subgraph instance (#10) -> SaveVideo, in the current template layout."""
    subgraph = {
        "id": "sg-1",
        "name": "Text to Video",
        "inputs": [
            {"name": "first_frame", "type": "IMAGE", "linkIds": [16]},
            {"name": "prompt", "type": "STRING", "linkIds": [2]},
            {"name": "width", "type": "INT", "linkIds": [4]},
            {"name": "height", "type": "INT", "linkIds": [5]},
            {"name": "value", "type": "FLOAT", "linkIds": [12], "label": "duration"},
            {"name": "noise_seed", "type": "INT", "linkIds": [11]},
        ],
        "outputs": [{"name": "VIDEO", "type": "VIDEO", "linkIds": [17]}],
        "nodes": [
            {"id": 5, "type": "CLIPLoader", "inputs": [], "widgets_values": ["clip.safetensors", "wan", "default"]},
            {
                "id": 6,
                "type": "CLIPTextEncode",
                "title": "CLIP Text Encode (Positive Prompt)",
                "inputs": [_sock("clip", "CLIP", 1), _sock("text", "STRING", 2, widget=True)],
                "widgets_values": ["inner prompt"],
            },
            {
                "id": 7,
                "type": "CLIPTextEncode",
                "title": "CLIP Text Encode (Negative Prompt)",
                "inputs": [_sock("clip", "CLIP", 3)],
                "widgets_values": ["inner negative"],
            },
            {
                "id": 8,
                "type": "EmptyHunyuanLatentVideo",
                "inputs": [
                    _sock("width", "INT", 4, widget=True),
                    _sock("height", "INT", 5, widget=True),
                    _sock("length", "INT", 6, widget=True),
                ],
                "widgets_values": [640, 640, 81, 1],
            },
            {
                "id": 9,
                "type": "KSampler",
                "inputs": [
                    _sock("model", "MODEL", 7),
                    _sock("positive", "CONDITIONING", 8),
                    _sock("negative", "CONDITIONING", 9),
                    _sock("latent_image", "LATENT", 10),
                    _sock("seed", "INT", 11, widget=True),
                ],
                # seed, <control_after_generate>, steps, cfg, sampler_name, scheduler, denoise
                "widgets_values": [5, "randomize", 20, 6.0, "euler", "simple", 1.0],
            },
            {
                "id": 11,
                "type": "PrimitiveFloat",
                "title": "Float (Duration)",
                "inputs": [_sock("value", "FLOAT", 12, widget=True)],
                "widgets_values": [5],
            },
            {
                "id": 12,
                "type": "ComfyMathExpression",
                "inputs": [_sock("values.a", "FLOAT,INT", 13), _sock("values.b", "FLOAT,INT", None)],
                "outputs": [{"name": "FLOAT", "type": "FLOAT"}, {"name": "INT", "type": "INT"}],
                "widgets_values": ["a * 16 + 1"],
            },
            {
                "id": 13,
                "type": "LoraLoaderModelOnly",
                "mode": 4,  # bypassed: MODEL passes straight through
                "inputs": [_sock("model", "MODEL", 14), _sock("lora_name", "COMBO", None, widget=True)],
                "outputs": [{"name": "MODEL", "type": "MODEL"}],
                "widgets_values": ["turbo.safetensors", 1.0],
            },
            {"id": 14, "type": "UNETLoader", "inputs": [], "widgets_values": ["unet.safetensors", "default"]},
            {
                "id": 15,
                "type": "CreateVideo",
                "inputs": [_sock("images", "IMAGE", 15), _sock("audio", "AUDIO", None)],
                "widgets_values": [16],
            },
            {"id": 16, "type": "PreviewImage", "inputs": [_sock("images", "IMAGE", 16)], "widgets_values": []},
        ],
        "links": [
            _link(1, 5, 0, 6, 0, "CLIP"),
            _link(2, -10, 1, 6, 1, "STRING"),
            _link(3, 5, 0, 7, 0, "CLIP"),
            _link(4, -10, 2, 8, 0, "INT"),
            _link(5, -10, 3, 8, 1, "INT"),
            _link(6, 12, 1, 8, 2, "INT"),
            _link(7, 13, 0, 9, 0, "MODEL"),
            _link(8, 6, 0, 9, 1, "CONDITIONING"),
            _link(9, 7, 0, 9, 2, "CONDITIONING"),
            _link(10, 8, 0, 9, 3, "LATENT"),
            _link(11, -10, 5, 9, 4, "INT"),
            _link(12, -10, 4, 11, 0, "FLOAT"),
            _link(13, 11, 0, 12, 0, "FLOAT"),
            _link(14, 14, 0, 13, 0, "MODEL"),
            _link(15, 9, 0, 15, 0, "IMAGE"),
            _link(16, -10, 0, 16, 0, "IMAGE"),
            _link(17, 15, 0, -20, 0, "VIDEO"),
        ],
    }
    return {
        "version": 0.4,
        "nodes": [
            {"id": 1, "type": "ResolutionSelector", "inputs": [], "widgets_values": ["16:9", 0.4, 32]},
            {"id": 2, "type": "LoadImage", "inputs": [], "widgets_values": ["default.png", "image"]},
            {
                "id": 10,
                "type": "sg-1",
                "inputs": [
                    _sock("first_frame", "IMAGE", 102),
                    _sock("width", "INT", 100, widget=True),
                    _sock("height", "INT", 101, widget=True),
                    _sock("value", "FLOAT", None, widget=True),
                ],
                # One value per widget-typed subgraph input, in order: prompt, width, height, value, noise_seed
                "widgets_values": ["instance prompt", 640, 640, 3, 99],
            },
            {
                "id": 20,
                "type": "SaveVideo",
                "inputs": [_sock("video", "VIDEO", 106), _sock("filename_prefix", "STRING", 105, widget=True)],
                "widgets_values": ["video/ComfyUI", "auto", "auto"],
            },
            {
                "id": 21,
                "type": "SaveVideo",
                "mode": 2,  # muted
                "inputs": [_sock("video", "VIDEO", 104)],
                "widgets_values": ["video/muted", "auto", "auto"],
            },
            {"id": 30, "type": "MarkdownNote", "inputs": [], "widgets_values": ["read me"]},
            {"id": 50, "type": "PrimitiveNode", "inputs": [], "widgets_values": ["video/custom_prefix", "fixed"]},
            {"id": 51, "type": "Reroute", "inputs": [_sock("", "*", 103)]},
        ],
        # Root links use the array form.
        "links": [
            [100, 1, 0, 10, 1, "INT"],
            [101, 1, 1, 10, 2, "INT"],
            [102, 2, 0, 10, 0, "IMAGE"],
            [103, 10, 0, 51, 0, "VIDEO"],
            [104, 10, 0, 21, 0, "VIDEO"],
            [105, 50, 0, 20, 1, "STRING"],
            [106, 51, 0, 20, 0, "VIDEO"],
        ],
        "definitions": {"subgraphs": [subgraph]},
    }


def test_format_detection() -> None:
    workflow = build_workflow()
    assert is_ui_workflow(workflow) is True
    assert graph_is_executable(workflow) is False  # editor format is not directly executable
    assert is_ui_workflow({"1": {"class_type": "KSampler", "inputs": {}}}) is False


def test_subgraph_workflow_converts_to_a_wired_api_prompt() -> None:
    result = convert_ui_workflow(build_workflow(), OBJECT_INFO)
    prompt = result.prompt
    assert result.warnings == []
    assert graph_is_executable(prompt)

    # Editor-only, muted and bypassed nodes never reach the server.
    assert set(prompt) == {
        "1", "2", "20",
        "10:5", "10:6", "10:7", "10:8", "10:9", "10:11", "10:12", "10:14", "10:15", "10:16",
    }

    # Promoted widget values come from the subgraph *instance*, not the inner node defaults.
    assert prompt["10:6"]["inputs"] == {"text": "instance prompt", "clip": ["10:5", 0]}
    assert prompt["10:11"]["inputs"] == {"value": 3}
    # ...except where the instance has no promoted widget: the inner value stays.
    assert prompt["10:7"]["inputs"]["text"] == "inner negative"

    # Inputs wired in the parent graph resolve across the subgraph boundary.
    assert prompt["10:8"]["inputs"] == {
        "width": ["1", 0],
        "height": ["1", 1],
        "length": ["10:12", 1],
        "batch_size": 1,
    }
    assert prompt["10:16"]["inputs"] == {"images": ["2", 0]}

    sampler = prompt["10:9"]["inputs"]
    assert sampler["model"] == ["10:14", 0]  # through the bypassed LoRA loader
    assert sampler["seed"] == 99  # instance widget; the "randomize" control value is skipped
    assert (sampler["steps"], sampler["cfg"], sampler["sampler_name"], sampler["scheduler"], sampler["denoise"]) == (
        20, 6.0, "euler", "simple", 1.0,
    )
    assert sampler["positive"] == ["10:6", 0] and sampler["negative"] == ["10:7", 0]

    # Auto-growing sockets keep their dotted names; unconnected ones are omitted.
    assert prompt["10:12"]["inputs"] == {"expression": "a * 16 + 1", "values.a": ["10:11", 0]}

    # Subgraph output -> Reroute -> SaveVideo; legacy PrimitiveNode supplies the linked widget value.
    assert prompt["20"]["inputs"] == {
        "video": ["10:15", 0],
        "filename_prefix": "video/custom_prefix",
        "format": "auto",
        "codec": "auto",
    }
    # Upload companion widget ("image") is not mistaken for an input.
    assert prompt["2"]["inputs"] == {"image": "default.png"}
    assert prompt["10:6"]["_meta"]["title"] == "CLIP Text Encode (Positive Prompt)"


def test_proxy_widget_subgraph_keeps_inner_values() -> None:
    """Older layout: the instance stores no values and the inner nodes own them."""
    workflow = build_workflow()
    instance = next(n for n in workflow["nodes"] if n["id"] == 10)
    instance["widgets_values"] = []
    instance["properties"] = {"proxyWidgets": [["6", "text"], ["9", "seed"], ["11", "value"]]}

    prompt = convert_ui_workflow(workflow, OBJECT_INFO).prompt
    assert prompt["10:6"]["inputs"]["text"] == "inner prompt"
    assert prompt["10:9"]["inputs"]["seed"] == 5
    assert prompt["10:11"]["inputs"]["value"] == 5
    # Parent wiring still wins over inner defaults.
    assert prompt["10:8"]["inputs"]["width"] == ["1", 0]


def test_mismatched_instance_values_fall_back_with_a_warning() -> None:
    workflow = build_workflow()
    next(n for n in workflow["nodes"] if n["id"] == 10)["widgets_values"] = ["only one value"]
    result = convert_ui_workflow(workflow, OBJECT_INFO)
    assert result.prompt["10:6"]["inputs"]["text"] == "inner prompt"
    assert len(result.warnings) == 1 and "不一致" in result.warnings[0]


def test_missing_node_types_are_reported_together() -> None:
    object_info = {k: v for k, v in OBJECT_INFO.items() if k not in ("ComfyMathExpression", "ResolutionSelector")}
    with pytest.raises(WorkflowConversionError) as excinfo:
        convert_ui_workflow(build_workflow(), object_info)
    assert "ComfyMathExpression" in str(excinfo.value) and "ResolutionSelector" in str(excinfo.value)

    with pytest.raises(WorkflowConversionError):
        convert_ui_workflow({"1": {"class_type": "KSampler"}}, OBJECT_INFO)  # not editor format
    with pytest.raises(WorkflowConversionError):
        convert_ui_workflow(build_workflow(), {})  # no node definitions available


def test_dict_style_widget_values_and_force_input() -> None:
    object_info = {
        "VideoCombine": _spec(
            {
                "images": ["IMAGE"],
                "frame_rate": ["FLOAT", {}],
                "filename_prefix": ["STRING", {}],
                "trigger": ["INT", {"forceInput": True}],  # socket only: consumes no widget value
                "format": [COMBO],
            }
        ),
        "Source": _spec({"count": ["INT", {}]}),
    }
    workflow = {
        "nodes": [
            {"id": 1, "type": "Source", "inputs": [], "widgets_values": [4]},
            {
                "id": 2,
                "type": "VideoCombine",
                "inputs": [_sock("images", "IMAGE", 9), _sock("trigger", "INT", None)],
                "widgets_values": {"frame_rate": 24, "filename_prefix": "clip", "format": "video/h264-mp4", "videopreview": {}},
            },
            {
                "id": 3,
                "type": "VideoCombine",
                "inputs": [_sock("images", "IMAGE", 9)],
                "widgets_values": [30, "listed", "video/webm"],
            },
        ],
        "links": [[9, 1, 0, 2, 0, "IMAGE"], [9, 1, 0, 3, 0, "IMAGE"]],
    }
    prompt = convert_ui_workflow(workflow, object_info).prompt
    assert prompt["2"]["inputs"] == {
        "images": ["1", 0],
        "frame_rate": 24,
        "filename_prefix": "clip",
        "format": "video/h264-mp4",
    }
    assert prompt["3"]["inputs"] == {
        "images": ["1", 0],
        "frame_rate": 30,
        "filename_prefix": "listed",
        "format": "video/webm",
    }


def _converted() -> Dict[str, Any]:
    return convert_ui_workflow(build_workflow(), OBJECT_INFO).prompt


def test_patching_follows_wiring_roles_and_replaces_selector_links() -> None:
    graph = _converted()
    # Strip the titles: positive/negative must be recognised from what the nodes feed.
    for node in graph.values():
        node["_meta"]["title"] = node["class_type"]

    patched, changes = patch_prompt_graph(
        graph,
        positive_prompt="a red fox in snow",
        negative_prompt="blurry",
        seed=4242,
        steps=12,
        width=832,
        height=480,
        frames=49,
    )
    assert patched["10:6"]["inputs"]["text"] == "a red fox in snow"
    assert patched["10:7"]["inputs"]["text"] == "blurry"
    assert patched["10:9"]["inputs"]["seed"] == 4242
    assert patched["10:9"]["inputs"]["steps"] == 12
    # Width/height came from a selector node and the frame count from a maths node: the explicit
    # request replaces those links on the node that consumes them.
    assert patched["10:8"]["inputs"] == {"width": 832, "height": 480, "length": 49, "batch_size": 1}
    assert graph["10:8"]["inputs"]["width"] == ["1", 0]  # input graph is not mutated
    assert any("replaced link" in c for c in changes)


def test_patching_updates_primitive_constants_and_leaves_switched_steps_alone() -> None:
    graph: Dict[str, Any] = {
        "1": {"class_type": "PrimitiveStringMultiline", "inputs": {"value": "old prompt"}},
        "2": {"class_type": "PrimitiveBoolean", "inputs": {"value": False}},
        "3": {"class_type": "ComfySwitchNode", "inputs": {"switch": ["2", 0], "on_false": ["1", 0], "on_true": ["1", 0]}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": ["3", 0], "clip": ["9", 0]}},
        "5": {"class_type": "PrimitiveInt", "inputs": {"value": 1280}},
        "6": {"class_type": "PrimitiveInt", "inputs": {"value": 20}},
        "7": {"class_type": "PrimitiveInt", "inputs": {"value": 4}},
        "8": {"class_type": "ComfySwitchNode", "inputs": {"switch": ["2", 0], "on_false": ["6", 0], "on_true": ["7", 0]}},
        "9": {"class_type": "CLIPLoader", "inputs": {"clip_name": "c"}},
        "10": {"class_type": "EmptyLatent", "inputs": {"width": ["5", 0], "height": 720}},
        "11": {"class_type": "ResizeNode", "inputs": {"width": ["5", 0]}},
        "12": {"class_type": "BasicScheduler", "inputs": {"steps": ["8", 0]}},
        "13": {"class_type": "RandomNoise", "inputs": {"noise_seed": 1}},
        "14": {"class_type": "Guider", "inputs": {"positive": ["4", 0]}},
        "15": {"class_type": "VideoModel", "inputs": {"prompt": "inline prompt", "negative_prompt": "old neg"}},
    }
    original = copy.deepcopy(graph)
    patched, changes = patch_prompt_graph(
        graph, positive_prompt="new prompt", negative_prompt="new neg", seed=7, steps=30, width=832, height=480
    )
    assert graph == original

    # The text input is fed (through a switch) by a string constant: the constant is updated.
    assert patched["1"]["inputs"]["value"] == "new prompt"
    assert patched["4"]["inputs"]["text"] == ["3", 0]
    assert patched["2"]["inputs"]["value"] is False  # booleans are never mistaken for text/number sources
    # A dedicated negative_prompt field is used for the negative text.
    assert patched["15"]["inputs"]["negative_prompt"] == "new neg"

    # A width constant shared by two consumers is updated once, at the source.
    assert patched["5"]["inputs"]["value"] == 832
    assert patched["10"]["inputs"] == {"width": ["5", 0], "height": 480}
    assert patched["11"]["inputs"]["width"] == ["5", 0]

    # Steps selected by a switch belong to the workflow's own logic and are left untouched.
    assert patched["12"]["inputs"]["steps"] == ["8", 0]
    assert patched["6"]["inputs"]["value"] == 20 and patched["7"]["inputs"]["value"] == 4
    assert not any("steps" in c for c in changes)

    assert patched["13"]["inputs"]["noise_seed"] == 7  # seed nodes that are not samplers


def test_node_overrides_address_subgraph_nodes() -> None:
    patched, changes = patch_prompt_graph(
        _converted(),
        node_overrides={"10:9.inputs.cfg": 3.5, "10:11.value": 8, "missing.inputs.x": 1},
    )
    assert patched["10:9"]["inputs"]["cfg"] == 3.5
    assert patched["10:11"]["inputs"]["value"] == 8
    assert changes == ["10:9.inputs.cfg", "10:11.inputs.value"]


def test_dynamic_combo_inputs_follow_the_selected_option() -> None:
    """A dynamic combo stores its selected key, then that option's own widgets, in order."""
    object_info = {
        "TextGenerate": _spec(
            {
                "prompt": ["STRING", {"multiline": True}],
                "sampling_mode": [
                    "COMFY_DYNAMICCOMBO_V3",
                    {
                        "options": [
                            {
                                "key": "on",
                                "inputs": {
                                    "required": {
                                        "temperature": ["FLOAT", {}],
                                        "seed": ["INT", {"control_after_generate": True}],
                                    }
                                },
                            },
                            {"key": "off", "inputs": {"required": {}}},
                        ]
                    },
                ],
                "max_length": ["INT", {}],
            }
        ),
        "Number": _spec({"value": ["INT", {}]}),
    }
    on = {
        "nodes": [
            {"id": 1, "type": "Number", "inputs": [], "widgets_values": [77]},
            {
                "id": 2,
                "type": "TextGenerate",
                "inputs": [_sock("sampling_mode.seed", "INT", 5, widget=True)],
                "widgets_values": ["describe a cat", "on", 0.7, 123, "randomize", 256],
            },
        ],
        "links": [[5, 1, 0, 2, 0, "INT"]],
    }
    prompt = convert_ui_workflow(on, object_info).prompt
    assert prompt["2"]["inputs"] == {
        "prompt": "describe a cat",
        "sampling_mode": "on",
        "sampling_mode.temperature": 0.7,
        "sampling_mode.seed": ["1", 0],  # nested inputs can be wired too
        "max_length": 256,  # ...and the widgets after the combo stay aligned
    }

    off = {
        "nodes": [{"id": 2, "type": "TextGenerate", "inputs": [], "widgets_values": ["describe a cat", "off", 256]}],
        "links": [],
    }
    assert convert_ui_workflow(off, object_info).prompt["2"]["inputs"] == {
        "prompt": "describe a cat",
        "sampling_mode": "off",
        "max_length": 256,
    }


def test_extra_inputs_only_touch_plain_values() -> None:
    graph = {
        "1": {"class_type": "PrimitiveFloat", "inputs": {"value": 1.0}},
        "2": {"class_type": "KSampler", "inputs": {"cfg": 7.0, "denoise": 1.0, "sampler_name": "euler"}},
        "3": {"class_type": "CFGGuider", "inputs": {"cfg": ["1", 0]}},
    }
    patched, changes = patch_prompt_graph(
        graph, extra_inputs={"cfg": 4.5, "denoise": 0.6, "sampler_name": None, "scheduler": "karras"}
    )
    assert patched["2"]["inputs"] == {"cfg": 4.5, "denoise": 0.6, "sampler_name": "euler"}
    assert patched["3"]["inputs"]["cfg"] == ["1", 0]  # linked: the workflow decides
    assert changes == ["2.inputs.cfg", "2.inputs.denoise"]
