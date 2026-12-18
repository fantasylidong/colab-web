"""Bundled Studio workflows, and graph building driven by an explicit parameter mapping.

Most files under ``templates/studio_workflows`` come from Drawing Studio
(https://github.com/TizenryA/drawing-studio-release, AGPL-3.0; refreshed with ``sync.py`` there).
Each one holds a runnable API-format node graph plus a ``mapping`` that names the node inputs every
parameter controls, e.g. ``{"steps": "30.steps", "seed": ["11.seed", "30.seed"]}``.

A mapping is authoritative: only the inputs it names are written. Guessing by input name (what
``comfy_graph.patch_prompt_graph`` does for graphs without a mapping) would corrupt these graphs -
a two-pass workflow has two samplers with different step counts, and an ``ImageFromBatch.length``
is not a frame count.
"""
from __future__ import annotations

import copy
import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from ..config import get_settings

logger = logging.getLogger(__name__)

H3_REF_NODE = "MiniMaxH3ReferenceToVideo"
H3_I2V_NODE = "MiniMaxH3ImageToVideo"
H3_GUIDE_NODE = "MiniMaxH3AddGuide"
H3_VIDEO_NODES = (H3_REF_NODE, H3_I2V_NODE)
H3_MAX_IMAGES = 9
LTX_FIRST_FRAME_NODE = "LTXVImgToVideoInplace"

# Parameters whose mapping targets are media loaders; they are wired when a task is dispatched
# (the files have to be uploaded to the ComfyUI machine first), not when the snapshot is taken.
MEDIA_KINDS = {"image": "image", "last_image": "image", "source_video": "video", "mask_video": "video", "audio": "audio"}
MEDIA_PARAMS = tuple(MEDIA_KINDS)
EXTRA_FIELDS = ("start_sec", "duration_sec", "scale_by", "multiplier", "bpm", "lyrics", "mask_prompt", "tracks")

_INT_PARAMS = {"seed", "steps", "width", "height", "frames", "batch_size"}
_FLOAT_PARAMS = {"cfg", "shift", "denoise"}
_DEFAULT_PARAM_KEYS = ("width", "height", "frames", "steps", "cfg", "shift", "sampler", "scheduler", "denoise", *EXTRA_FIELDS)

_LORA_NODES = ("LoraLoader", "LoraLoaderModelOnly")
_VIDEO_OUTPUT_NODES = {"SaveVideo", "CreateVideo", "VHS_VideoCombine"}

# Loader inputs that name a model file -> the ComfyUI models/ sub-folder it is read from.
MODEL_LOADER_INPUTS: Dict[str, Dict[str, str]] = {
    "FrameInterpolationModelLoader": {"model_name": "frame_interpolation"},
    "LoadMoGeModel": {"model_name": "geometry_estimation"},
    "LoadDA3Model": {"model_name": "geometry_estimation"},
    "LoadBackgroundRemovalModel": {"bg_removal_name": "background_removal"},
    "ImageOnlyCheckpointLoader": {"ckpt_name": "checkpoints"},
    "AudioEncoderLoader": {"audio_encoder_name": "audio_encoders"},
    "CLIPVisionLoader": {"clip_name": "clip_vision"},
    "OpticalFlowLoader": {"model_name": "optical_flow"},
    "LTXICLoRALoaderModelOnly": {"lora_name": "loras"},
    "Load LakonLab Adapter": {"adapter_name": "loras"},
    "ModelPatchLoader": {"name": "model_patches"},
    "MMAudioModelLoader": {"mmaudio_model": "mmaudio"},
    "MMAudioFeatureUtilsLoader": {k: "mmaudio" for k in ("vae_model", "synchformer_model", "clip_model")},
    "CheckpointLoaderSimple": {"ckpt_name": "checkpoints"},
    "UNETLoader": {"unet_name": "diffusion_models"},
    "CLIPLoader": {"clip_name": "text_encoders"},
    "DualCLIPLoader": {"clip_name1": "text_encoders", "clip_name2": "text_encoders"},
    "TripleCLIPLoader": {
        "clip_name1": "text_encoders",
        "clip_name2": "text_encoders",
        "clip_name3": "text_encoders",
    },
    "LoraLoader": {"lora_name": "loras"},
    "LoraLoaderModelOnly": {"lora_name": "loras"},
    "VAELoader": {"vae_name": "vae"},
    "UpscaleModelLoader": {"model_name": "upscale_models"},
    "ControlNetLoader": {"control_net_name": "controlnet"},
    "SeedVR2LoadDiTModel": {"model": "SEEDVR2"},
    "SeedVR2LoadVAEModel": {"model": "SEEDVR2"},
    "MinimaxH3LatentUpscaler3DRefineHandoff": {"model_name": "latent_upscale_models"},
    "RIFE VFI": {"ckpt_name": "vfi_models"},
    "LatentUpscaleModelLoader": {"model_name": "latent_upscale_models"},
}

_ENGINE_LABELS = {
    "minimax_h3": "MiniMax H3",
    "ltx25": "LTX-2.5",
    "moss": "MOSS",
    "anima": "Anima",
    "sdxl": "Illustrious / SDXL",
}


class WorkflowBuildError(ValueError):
    """The task's inputs cannot be turned into a runnable graph (message is shown to the user)."""


# --------------------------------------------------------------------------------------
# Small graph helpers
# --------------------------------------------------------------------------------------


def _nodes(graph: Dict[str, Any]) -> Iterable[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
    for node_id, node in graph.items():
        if isinstance(node, dict) and isinstance(node.get("inputs"), dict):
            yield str(node_id), node, node["inputs"]


def _is_link(value: Any) -> bool:
    return isinstance(value, list) and len(value) == 2 and isinstance(value[1], int)


def _class_ids(graph: Dict[str, Any], *class_types: str) -> List[str]:
    return [node_id for node_id, node, _ in _nodes(graph) if node.get("class_type") in class_types]


def _fresh_id(graph: Dict[str, Any], wanted: str) -> str:
    ident = wanted
    while ident in graph:
        ident += "_"
    return ident


def _drop_unused(graph: Dict[str, Any], node_ids: Iterable[str], class_type: str) -> None:
    """Delete the given nodes of one class that nothing links to any more."""
    used = {str(v[0]) for _, _, inputs in _nodes(graph) for v in inputs.values() if _is_link(v)}
    for node_id in set(node_ids) - used:
        if isinstance(graph.get(node_id), dict) and graph[node_id].get("class_type") == class_type:
            del graph[node_id]


def h3_video_nodes(graph: Dict[str, Any]) -> List[str]:
    return _class_ids(graph, *H3_VIDEO_NODES)


def required_models(graph: Any) -> List[Dict[str, str]]:
    """Model files an API-format graph loads: ``[{"folder": "loras", "name": "x.safetensors"}]``."""
    found: List[Dict[str, str]] = []
    if not isinstance(graph, dict):
        return found
    for _, node, inputs in _nodes(graph):
        for input_name, folder in MODEL_LOADER_INPUTS.get(str(node.get("class_type")), {}).items():
            value = inputs.get(input_name)
            entry = {"folder": folder, "name": value}
            if isinstance(value, str) and value and entry not in found:
                found.append(entry)
    return found


# --------------------------------------------------------------------------------------
# Parameter mapping
# --------------------------------------------------------------------------------------


def parse_mapping(raw: Any, graph: Optional[Dict[str, Any]] = None) -> Dict[str, List[str]]:
    """Normalise a mapping to ``{param: ["<node_id>.<input>", ...]}``.

    Accepts the shapes Drawing Studio writes: ``"5.text"``, ``{"node": "5", "input": "text"}``, or a
    list of either. With ``graph`` given, targets whose node is not in it are dropped.
    """
    mapping: Dict[str, List[str]] = {}
    if not isinstance(raw, dict):
        return mapping
    for param, value in raw.items():
        targets: List[str] = []
        for target in value if isinstance(value, list) else [value]:
            if isinstance(target, dict) and target.get("node") is not None and target.get("input"):
                node_id, input_name = str(target["node"]), str(target["input"])
            elif isinstance(target, str) and "." in target:
                node_id, input_name = target.split(".", 1)
            else:
                continue
            if graph is not None and not isinstance(graph.get(node_id), dict):
                continue
            targets.append(f"{node_id}.{input_name}")
        if targets:
            mapping[str(param)] = targets
    return mapping


def _coerce(param: str, value: Any) -> Any:
    if param in _INT_PARAMS:
        return int(round(float(value)))
    if param in _FLOAT_PARAMS:
        return float(value)
    return value


def apply_param_mapping(graph: Dict[str, Any], mapping: Dict[str, List[str]], values: Dict[str, Any]) -> List[str]:
    """Write ``values`` onto the node inputs the mapping names (in place). Returns what changed."""
    changes: List[str] = []
    for param, targets in mapping.items():
        value = values.get(param)
        if param in MEDIA_PARAMS or value is None or value == "":
            continue
        try:
            value = _coerce(param, value)
        except (TypeError, ValueError):
            continue
        for target in targets:
            node_id, input_name = target.split(".", 1)
            node = graph.get(node_id)
            if isinstance(node, dict) and isinstance(node.get("inputs"), dict):
                node["inputs"][input_name] = copy.deepcopy(value)
                changes.append(f"{node_id}.inputs.{input_name} ({param})")
    return changes


def _baked_value(graph: Dict[str, Any], targets: List[str]) -> Any:
    for target in targets:
        node_id, input_name = target.split(".", 1)
        value = ((graph.get(node_id) or {}).get("inputs") or {}).get(input_name)
        if value is not None and not isinstance(value, (list, dict)):
            return value
    return None


# --------------------------------------------------------------------------------------
# LoRA slots
# --------------------------------------------------------------------------------------


def lora_slots(graph: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The LoRA loader nodes of a graph as Studio LoRA slots."""
    slots: List[Dict[str, Any]] = []
    for node_id, node, inputs in _nodes(graph):
        if node.get("class_type") not in _LORA_NODES or not isinstance(inputs.get("lora_name"), str):
            continue
        strength = float(inputs.get("strength_model", 1.0) or 0.0)
        enabled = strength != 0.0
        if not enabled:
            strength = 0.8  # a slot shipped switched off: this is the weight it gets when turned on
        slots.append(
            {
                "node_id": node_id,
                "name": inputs["lora_name"],
                "strength_model": strength,
                "strength_clip": float(inputs.get("strength_clip") or strength),
                "enabled": enabled,
            }
        )
    return slots


def _feeds_moss(graph: Dict[str, Any], node_id: str) -> bool:
    """Whether a node sits on a MOSS model branch (walks ``model`` links upstream)."""
    seen: set = set()
    current = node_id
    while current in graph and current not in seen:
        seen.add(current)
        node = graph[current]
        inputs = node.get("inputs") or {}
        if node.get("class_type") == "ModelSamplingAuraFlow":
            return True
        if node.get("class_type") == "UNETLoader" and "moss" in str(inputs.get("unet_name", "")).lower():
            return True
        link = inputs.get("model")
        if not _is_link(link):
            return False
        current = str(link[0])
    return False


def chain_extra_loras(graph: Dict[str, Any], loras: List[Dict[str, Any]]) -> List[str]:
    """Insert LoRAs that have no slot of their own into the model chain (in place).

    They go after the last existing LoRA loader, or straight after the model loader when the graph
    has none; everything that read that node's model (and CLIP) output is re-pointed at the end of
    the new chain. Returns the ids of the inserted nodes - empty when the graph has no model chain
    to attach to.
    """
    slots = {node_id: node for node_id, node, _ in _nodes(graph) if node.get("class_type") in _LORA_NODES}
    anchor_id: Optional[str] = None
    full_loader = False
    if slots:
        feeds_another = {
            str(node["inputs"]["model"][0]) for node in slots.values() if _is_link(node["inputs"].get("model"))
        }
        tails = [node_id for node_id in slots if node_id not in feeds_another] or list(slots)
        # A two-pass graph has one tail per branch: style LoRAs belong on the MOSS repaint branch.
        moss_tails = [tail for tail in tails if _feeds_moss(graph, tail)]
        anchor_id = (moss_tails or tails)[-1]
        full_loader = graph[anchor_id]["class_type"] == "LoraLoader"
    else:
        for class_type in ("ModelSamplingAuraFlow", "ModelSamplingSD3", "UNETLoader", "CheckpointLoaderSimple"):
            hits = _class_ids(graph, class_type)
            if hits:
                anchor_id = hits[-1]
                full_loader = class_type == "CheckpointLoaderSimple"
                break
    if anchor_id is None:
        return []

    existing = list(graph.keys())
    previous = anchor_id
    inserted: List[str] = []
    for lora in loras:
        new_id = _fresh_id(graph, f"extra_lora_{len(inserted) + 1}")
        inputs: Dict[str, Any] = {
            "model": [previous, 0],
            "lora_name": str(lora["name"]),
            "strength_model": float(lora.get("strength_model", 1.0)),
        }
        if full_loader:
            inputs["clip"] = [previous, 1]
            inputs["strength_clip"] = float(lora.get("strength_clip", inputs["strength_model"]))
        graph[new_id] = {
            "class_type": "LoraLoader" if full_loader else "LoraLoaderModelOnly",
            "_meta": {"title": f"Extra LoRA · {lora['name']}"},
            "inputs": inputs,
        }
        inserted.append(new_id)
        previous = new_id

    for node_id in existing:
        node_inputs = (graph[node_id] or {}).get("inputs") or {}
        for key, value in list(node_inputs.items()):
            if _is_link(value) and str(value[0]) == anchor_id and (value[1] == 0 or (value[1] == 1 and full_loader)):
                node_inputs[key] = [previous, value[1]]
    return inserted


# --------------------------------------------------------------------------------------
# MiniMax H3: reference images, keyframes, tail continuation
# --------------------------------------------------------------------------------------


def keyframe_indices(count: int, length: int, *, continue_frames: int = 0) -> List[int]:
    """Frame numbers the keyframes are anchored to, spread evenly over the clip.

    Normal mode pins the first image to frame 0 and the last to the final frame. With
    ``continue_frames`` the opening frames belong to the previous clip's tail, so the images are
    spread over what follows and the last one still lands on the final frame.
    """
    if count <= 0:
        return []
    last = length - 1
    if not continue_frames:
        return [0] if count == 1 else [round(i * last / (count - 1)) for i in range(count)]
    if count == 1:
        return [last]
    indices = [round((i + 1) * last / count) for i in range(count)]
    floor = min(last, continue_frames)
    for i in range(count):
        indices[i] = max(indices[i], floor)
        floor = min(last, indices[i] + 1)
    indices[-1] = last
    return indices


def _wire_h3_reference_images(graph: Dict[str, Any], node_id: str, images: List[str]) -> None:
    inputs = graph[node_id]["inputs"]
    old_loaders = set()
    for key in [k for k in inputs if k == "ref_images" or k.startswith("ref_images.ref_image_")]:
        if _is_link(inputs[key]):
            old_loaders.add(str(inputs[key][0]))
        del inputs[key]
    for index, image in enumerate(images):
        load_id = _fresh_id(graph, f"h3_ref_{node_id}_{index}")
        graph[load_id] = {
            "class_type": "LoadImage",
            "_meta": {"title": f"H3 Reference #{index + 1}"},
            "inputs": {"image": image},
        }
        inputs[f"ref_images.ref_image_{index}"] = [load_id, 0]
    _drop_unused(graph, old_loaders, "LoadImage")


def _wire_h3_keyframes(
    graph: Dict[str, Any], node_id: str, images: List[str], *, continue_frames: int
) -> List[int]:
    inputs = graph[node_id]["inputs"]
    length = int(inputs.get("length") or 124)
    old_loaders = set()
    # In continuation mode frame 0 belongs to the previous clip's tail guide: leave first_frame alone.
    for key in ("last_frame",) if continue_frames else ("first_frame", "last_frame"):
        link = inputs.pop(key, None)
        if _is_link(link):
            old_loaders.add(str(link[0]))
    indices = keyframe_indices(len(images), length, continue_frames=continue_frames)

    # Guides chain through "positive": find the end of the chain already attached to this node.
    conditioning = [node_id, 0]
    visited = {node_id}
    while True:
        following = next(
            (
                nid
                for nid, node, node_inputs in _nodes(graph)
                if nid not in visited
                and node.get("class_type") == H3_GUIDE_NODE
                and node_inputs.get("positive") == conditioning
            ),
            None,
        )
        if following is None:
            break
        visited.add(following)
        conditioning = [following, 0]
    consumers = [
        (nid, key) for nid, _, node_inputs in _nodes(graph) for key, value in node_inputs.items() if value == conditioning
    ]

    vae = copy.deepcopy(inputs.get("vae"))
    current = conditioning
    used_first = used_last = False
    for index, (image, frame_idx) in enumerate(zip(images, indices)):
        load_id = _fresh_id(graph, f"h3_kf_{node_id}_{index}")
        graph[load_id] = {
            "class_type": "LoadImage",
            "_meta": {"title": f"H3 Keyframe #{index + 1} @ frame {frame_idx}"},
            "inputs": {"image": image},
        }
        if not continue_frames and frame_idx == 0 and not used_first:
            inputs["first_frame"] = [load_id, 0]
            used_first = True
        elif frame_idx == length - 1 and not used_last:
            inputs["last_frame"] = [load_id, 0]
            used_last = True
        else:
            guide_id = _fresh_id(graph, f"h3_guide_{node_id}_{index}")
            guide_inputs: Dict[str, Any] = {
                "positive": current,
                "latent": [node_id, 1],
                "image": [load_id, 0],
                "frame_idx": int(frame_idx),
            }
            if vae is not None:
                guide_inputs["vae"] = copy.deepcopy(vae)
            graph[guide_id] = {"class_type": H3_GUIDE_NODE, "inputs": guide_inputs}
            current = [guide_id, 0]
    if current != conditioning:
        for nid, key in consumers:
            graph[nid]["inputs"][key] = current
    _drop_unused(graph, old_loaders, "LoadImage")
    return indices


def _is_video_tail(graph: Dict[str, Any], link: Any) -> bool:
    return _is_link(link) and (graph.get(str(link[0])) or {}).get("class_type") == "GetVideoComponents"


def wire_h3_media(
    graph: Dict[str, Any],
    images: List[str],
    video: Optional[str] = None,
    *,
    continue_frames: Optional[int] = None,
) -> List[str]:
    """Connect uploaded media to a MiniMax H3 graph (in place). Returns notes for the task log.

    * Reference-to-video: every image becomes one ``ref_images.ref_image_N`` input (up to 9); with
      no image the reference inputs are removed and the clip is generated from text alone.
    * Image-to-video: one image is the first frame, two are first and last frame, three to nine are
      anchored along the timeline with ``MiniMaxH3AddGuide``.
    * Continuation (the graph loads a video): the last ``continue_frames`` frames of ``video`` and
      their audio guide the opening of the new clip; images, if any, steer where it goes next.
    """
    ref_nodes = _class_ids(graph, H3_REF_NODE)
    i2v_nodes = _class_ids(graph, H3_I2V_NODE)
    notes: List[str] = []
    if not ref_nodes and not i2v_nodes:
        return notes
    # A task can be dispatched again (after a failure, or on another machine): take out the guides
    # a previous dispatch added so they are rebuilt rather than stacked.
    for guide_id in [nid for nid in _class_ids(graph, H3_GUIDE_NODE) if nid.startswith("h3_guide_")]:
        upstream = graph[guide_id]["inputs"].get("positive")
        for _, _, inputs in _nodes(graph):
            for key, value in inputs.items():
                if _is_link(value) and str(value[0]) == guide_id:
                    inputs[key] = copy.deepcopy(upstream)
        del graph[guide_id]
    _drop_unused(graph, [nid for nid in graph if str(nid).startswith("h3_kf_")], "LoadImage")
    if len(images) > H3_MAX_IMAGES:
        notes.append(f"H3 最多使用 {H3_MAX_IMAGES} 张参考图 / 关键帧，其余 {len(images) - H3_MAX_IMAGES} 张已忽略")
        images = images[:H3_MAX_IMAGES]

    for node_id in ref_nodes:
        _wire_h3_reference_images(graph, node_id, images)
    if ref_nodes:
        notes.append(f"H3 已按顺序接入 {len(images)} 张参考图" if images else "未提供参考图：H3 按纯文生视频执行")

    video_loaders = _class_ids(graph, "LoadVideo")
    continuing = bool(i2v_nodes and video_loaders)
    tail = 0
    if continuing:
        if not video:
            raise WorkflowBuildError("尾段续写工作流需要上一段视频：请把图库中的上一段视频选为参考素材后再提交。")
        length = int(graph[i2v_nodes[0]]["inputs"].get("length") or 124)
        baked = next(
            (
                int(inputs.get("length") or 5)
                for _, node, inputs in _nodes(graph)
                if node.get("class_type") == "ImageFromBatch" and _is_video_tail(graph, inputs.get("image"))
            ),
            5,
        )
        tail = int(continue_frames or baked)
        if tail < 5 or (tail - 5) % 17 != 0 or tail >= length:
            raise WorkflowBuildError(
                f"续写重叠帧数须满足 17k+5（如 5、22、39）且小于本段总帧数 {length}，当前为 {tail}。"
            )
        seconds = round(tail / 24.0, 4)
        for _, node, inputs in _nodes(graph):
            if node.get("class_type") == "LoadVideo":
                inputs["file"] = video
            elif node.get("class_type") == "ImageFromBatch" and _is_video_tail(graph, inputs.get("image")):
                inputs["batch_index"], inputs["length"] = -tail, tail
            elif node.get("class_type") == "TrimAudioDuration" and _is_video_tail(graph, inputs.get("audio")):
                inputs["start_index"], inputs["duration"] = -seconds, seconds
        notes.append(f"已接入上一段视频，取其末尾 {tail} 帧（约 {seconds:.2f} 秒）衔接运动与声音")

    for node_id in i2v_nodes:
        indices = _wire_h3_keyframes(graph, node_id, images, continue_frames=tail)
        if indices:
            notes.append("H3 关键帧已锚定到帧号 " + "、".join(str(i) for i in indices))
        elif not continuing:
            notes.append("未提供关键帧：H3 按纯文生视频执行")
    return notes


def wire_ltx_first_frame(graph: Dict[str, Any], images: List[str]) -> List[str]:
    """Point an LTX-2.5 image-to-video graph's first-frame loader at the first image (in place).

    Text-to-video LTX graphs have no first-frame node and are left alone.
    """
    if not _class_ids(graph, LTX_FIRST_FRAME_NODE):
        return []
    loaders = _class_ids(graph, "LoadImage")
    if not loaders:
        return []
    if not images:
        raise WorkflowBuildError("LTX-2.5 图生视频需要一张首帧图片：请在图库把图片加入参考素材后再提交，或改用文生视频工作流。")
    graph[loaders[0]]["inputs"]["image"] = images[0]
    notes = ["LTX-2.5 已把第一张参考图作为首帧"]
    if len(images) > 1:
        notes.append(f"LTX-2.5 只使用一张首帧，其余 {len(images) - 1} 张参考图已忽略")
    return notes


def apply_h3_frame_interpolation(graph: Dict[str, Any], target_fps: int) -> List[str]:
    """Insert RIFE 2x interpolation (24 -> 48 fps) before the video is assembled (in place).

    One copy of the last frame is appended so the clip keeps its duration (2n-1 frames -> 2n).
    """
    notes: List[str] = []
    if target_fps not in (48, 60) or not h3_video_nodes(graph):
        return notes
    if any(str(node_id).startswith("h3_rife_") for node_id in graph):
        return notes  # already inserted by an earlier dispatch of this task
    if target_fps == 60:
        notes.append("RIFE 没有 2.5× 模式，60fps 需要另行重采样：本次按 48fps 补帧")
    done = False
    for node_id, node, inputs in list(_nodes(graph)):
        if node.get("class_type") not in ("CreateVideo", "VHS_VideoCombine") or not _is_link(inputs.get("images")):
            continue
        rife_id = _fresh_id(graph, f"h3_rife_{node_id}")
        graph[rife_id] = {
            "class_type": "RIFE VFI",
            "_meta": {"title": "RIFE 2x (24 -> 48 fps)"},
            "inputs": {
                "ckpt_name": "rife49.pth",
                "frames": copy.deepcopy(inputs["images"]),
                "clear_cache_after_n_frames": 10,
                "multiplier": 2,
                "fast_mode": False,
                "ensemble": True,
                "scale_factor": 1.0,
                "dtype": "float32",
                "torch_compile": False,
                "batch_size": 1,
            },
        }
        last_id = _fresh_id(graph, f"h3_rife_last_{node_id}")
        graph[last_id] = {
            "class_type": "ImageFromBatch",
            "inputs": {"image": [rife_id, 0], "batch_index": -1, "length": 1},
        }
        pad_id = _fresh_id(graph, f"h3_rife_pad_{node_id}")
        graph[pad_id] = {"class_type": "ImageBatch", "inputs": {"image1": [rife_id, 0], "image2": [last_id, 0]}}
        inputs["images"] = [pad_id, 0]
        inputs["fps" if node["class_type"] == "CreateVideo" else "frame_rate"] = 48.0
        done = True
    if done:
        notes.append("已在合成前插入 RIFE 2× 补帧，输出 48fps（需要 ComfyUI-Frame-Interpolation 节点包）")
    return notes


# --------------------------------------------------------------------------------------
# Adapting a graph to the nodes installed on the ComfyUI machine
# --------------------------------------------------------------------------------------


def _input_spec(schema: Any, key: str) -> Any:
    if not isinstance(schema, dict):
        return None
    for group in ("required", "optional"):
        if isinstance(schema.get(group), dict) and key in schema[group]:
            return schema[group][key]
    return schema.get(key)


def _dynamic_option(spec: Any, option_key: str) -> Any:
    if not (isinstance(spec, (list, tuple)) and len(spec) >= 2 and isinstance(spec[1], dict)):
        return None
    if spec[0] != "COMFY_DYNAMICCOMBO_V3":
        return None
    for option in spec[1].get("options") or []:
        if isinstance(option, dict) and option.get("key") == option_key:
            return option.get("inputs") or {}
    return None


def adapt_to_installed_nodes(
    graph: Dict[str, Any],
    object_info: Dict[str, Any],
    *,
    crf: Optional[int] = None,
    check_missing: bool = False,
) -> List[str]:
    """Adapt version-dependent inputs to the node definitions from ``/object_info`` (in place).

    SeedVR2 nodes get exactly the scalar inputs the installed version declares, and ``SaveVideo``
    re-encodes with the requested CRF when the installed ComfyUI exposes that option. With
    ``check_missing``, raises ``WorkflowBuildError`` naming the node classes the machine lacks.
    """
    notes: List[str] = []
    if not isinstance(object_info, dict) or not object_info:
        return notes
    missing = sorted({str(node.get("class_type")) for _, node, _ in _nodes(graph)} - set(object_info))
    if check_missing and missing:
        raise WorkflowBuildError(
            "这台 ComfyUI 缺少节点：" + "、".join(missing) + "。请安装对应的自定义节点包并重启 ComfyUI 后再派发。"
        )

    for _, node, inputs in _nodes(graph):
        class_type = str(node.get("class_type"))
        if not class_type.startswith("SeedVR2"):
            continue
        schema = (object_info.get(class_type) or {}).get("input") or {}
        required = schema.get("required") or {}
        known = {**required, **(schema.get("optional") or {})}
        if not known:
            continue
        for key in [k for k in inputs if k.split(".", 1)[0] not in known]:
            del inputs[key]
        for key, spec in required.items():
            options = spec[1] if isinstance(spec, (list, tuple)) and len(spec) > 1 and isinstance(spec[1], dict) else {}
            if key not in inputs and "default" in options:
                inputs[key] = copy.deepcopy(options["default"])

    if crf is not None:
        schema = (object_info.get("SaveVideo") or {}).get("input")
        mp4 = _dynamic_option(_input_spec(schema, "format"), "mp4")
        h264 = _dynamic_option(_input_spec(mp4, "codec"), "h264")
        reencode = _dynamic_option(_input_spec(h264, "encoding"), "re-encode")
        if _input_spec(reencode, "crf") is not None:
            applied = False
            for _, node, inputs in _nodes(graph):
                if node.get("class_type") != "SaveVideo":
                    continue
                codec = inputs.get("format.codec", inputs.get("codec", "auto"))
                if inputs.get("format", "auto") in ("auto", "mp4") and codec in ("auto", "h264"):
                    inputs.pop("codec", None)
                    inputs.update(
                        {
                            "format": "mp4",
                            "format.codec": "h264",
                            "format.codec.encoding": "re-encode",
                            "format.codec.encoding.crf": float(max(0, min(int(crf), 30))),
                        }
                    )
                    applied = True
            if applied:
                notes.append(f"视频按 H.264 CRF {max(0, min(int(crf), 30))} 重新编码导出")
    return notes


# --------------------------------------------------------------------------------------
# Loading the bundled files
# --------------------------------------------------------------------------------------


def _engine_family(graph: Dict[str, Any]) -> str:
    if h3_video_nodes(graph):
        return "minimax_h3"
    if _class_ids(graph, "EmptyLTXVLatentVideo"):
        return "ltx25"
    unets = [str(inputs.get("unet_name", "")).lower() for _, n, inputs in _nodes(graph) if n.get("class_type") == "UNETLoader"]
    if any("moss" in name for name in unets):
        return "moss"
    if any("anima" in name for name in unets):
        return "anima"
    if _class_ids(graph, "CheckpointLoaderSimple"):
        return "sdxl"
    return "generic"


def _tags(graph: Dict[str, Any], engine: str, source: str = "") -> List[str]:
    tags = [_ENGINE_LABELS[engine]] if engine in _ENGINE_LABELS else []
    if engine == "minimax_h3":
        if _class_ids(graph, H3_I2V_NODE):
            tags.append("尾段续写" if _class_ids(graph, "LoadVideo") else "多关键帧")
        else:
            tags.append("参考图" if _class_ids(graph, "LoadImage") else "文生视频")
    elif engine == "ltx25":
        if _class_ids(graph, "LoadAudio"):
            tags.append("音频驱动")
        elif _class_ids(graph, "LoadVideo"):
            tags.append("视频编辑")
        elif _class_ids(graph, "SaveAudioAdvanced"):
            tags.append("文生音频")
        else:
            tags.append("图生视频" if _class_ids(graph, "LoadImage") else "文生视频")
        if _class_ids(graph, "LTXVAudioVAEDecode"):
            tags.append("音画同步")
        if _class_ids(graph, "LTXVLatentUpsampler"):
            tags.append("2x 放大")
    models = " ".join(m["name"].lower() for m in required_models(graph) if m["folder"] == "diffusion_models")
    if "int8" in models:
        tags.append("INT8")
    elif "bf16" in models:
        tags.append("BF16")
    if "krea2" in models:
        tags.append("Krea2 双采")
    if any(str(n.get("class_type")).startswith("SeedVR2") for _, n, _ in _nodes(graph)):
        tags.append("SeedVR2 精修")
    if _class_ids(graph, *_LORA_NODES):
        tags.append("LoRA")
    tags.append("Colab Web" if source == "colab-web" else "Drawing Studio")
    return tags


def bundle_digest(graph: Dict[str, Any], mapping: Dict[str, List[str]]) -> str:
    """Fingerprint of a workflow's graph and mapping, to tell an untouched bundled copy from an edited one."""
    payload = json.dumps({"graph": graph, "mapping": mapping}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def workflow_meta_from_record(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Turn one bundled file into the metadata Studio seeds a built-in workflow from."""
    graph = record.get("workflow")
    slug = str(record.get("id") or "").strip().lower()
    if not slug or not isinstance(graph, dict) or not any(True for _ in _nodes(graph)):
        return None
    mapping = parse_mapping(record.get("mapping"), graph)
    engine = record.get("engine_family") or _engine_family(graph)
    h3_nodes = h3_video_nodes(graph)
    if engine == "minimax_h3" and h3_nodes and "frames" not in mapping:
        mapping["frames"] = [f"{node_id}.length" for node_id in h3_nodes]
    if "shift" not in mapping:
        # Flow-matching image models take their shift from this node even where the file omits it.
        shift_nodes = [
            node_id
            for node_id, node, inputs in _nodes(graph)
            if node.get("class_type") == "ModelSamplingAuraFlow" and isinstance(inputs.get("shift"), (int, float))
        ]
        if shift_nodes:
            mapping["shift"] = [f"{node_id}.shift" for node_id in shift_nodes]

    defaults: Dict[str, Any] = {}
    for key in _DEFAULT_PARAM_KEYS:
        baked = _baked_value(graph, mapping.get(key, []))
        if baked is not None:
            defaults[key] = baked
    if engine in ("minimax_h3", "ltx25", "pi_h3", "h3_pose") and "frames" in mapping:
        defaults["fps"] = 24
    elif engine == "moss":
        unets = " ".join(m["name"].lower() for m in required_models(graph) if m["folder"] == "diffusion_models")
        defaults["moss_variant"] = "sft" if "moss_image_sft" in unets else "base"

    defaults.update(record.get("defaults") or {})
    is_video = any(node.get("class_type") in _VIDEO_OUTPUT_NODES for _, node, _ in _nodes(graph))
    return {
        "slug": slug,
        "name": str(record.get("name") or slug),
        "category": record.get("category") or ("video" if is_video else "image"),
        "engine_family": engine,
        "description": str(record.get("import_notes") or ""),
        "default_params": defaults,
        "lora_slots": lora_slots(graph),
        "tags": list(dict.fromkeys([*_tags(graph, engine, str(record.get("source") or "")), *record.get("tags", [])])),
        "source": record.get("source", ""),
        "downloads": record.get("downloads", {}),
        "plugins": record.get("plugins", []),
        "bundled_graph": graph,
        "param_mapping": mapping,
    }


def load_bundled_workflows(directory: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Read every workflow file in ``templates/studio_workflows`` (unreadable files are skipped)."""
    directory = directory or get_settings().studio_workflows_dir
    metas: List[Dict[str, Any]] = []
    if not directory.is_dir():
        return metas
    for path in sorted(directory.glob("*.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.warning("Skipping unreadable Studio workflow %s: %s", path.name, exc)
            continue
        meta = workflow_meta_from_record(record) if isinstance(record, dict) else None
        if meta is None:
            logger.warning("Skipping Studio workflow %s: no API-format node graph", path.name)
            continue
        metas.append(meta)
    return metas
