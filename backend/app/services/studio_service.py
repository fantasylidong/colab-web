from __future__ import annotations

import asyncio
import base64
import copy
import html
import io
import json
import logging
import math
import mimetypes
import re
import secrets
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from weakref import WeakValueDictionary

from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from ..config import get_settings
from ..db import get_session_factory
from ..models import (
    ColabAccount,
    GalleryAsset,
    RuntimeInstance,
    StudioProject,
    StudioTask,
    StudioWorkflow,
    new_id,
    utcnow,
)
from ..schemas import (
    ComfyQueueWorkflowRequest,
    GalleryAssetResponse,
    ParsedPromptShot,
    PromptParseResponse,
    StudioLoraSlot,
    StudioProjectResponse,
    StudioTaskCreateRequest,
    StudioTaskResponse,
    StudioWorkflowCreateRequest,
    StudioWorkflowResponse,
)
from .comfy_graph import WorkflowConversionError, graph_is_executable, is_ui_workflow
from .comfyui_service import (
    DEFAULT_MOCK_WORKFLOW_GRAPH,
    comfyui_service,
    patch_comfyui_workflow,
)
from . import studio_profiles
from .studio_pipeline import compose_video
from .studio_library import (
    EXTRA_FIELDS,
    MEDIA_KINDS,
    WorkflowBuildError,
    LTX_FIRST_FRAME_NODE,
    MEDIA_PARAMS,
    adapt_to_installed_nodes,
    apply_h3_frame_interpolation,
    apply_param_mapping,
    bundle_digest,
    chain_extra_loras,
    h3_video_nodes,
    load_bundled_workflows,
    parse_mapping,
    required_models,
    wire_h3_media,
    wire_ltx_first_frame,
)

# Engine presets that run whatever workflow of that engine the ComfyUI machine has (see
# COMFY_TEMPLATE_CANDIDATES), plus two with an embedded graph. The runnable workflows bundled under
# templates/studio_workflows are added to these by builtin_workflow_metas().
BUILTIN_WORKFLOWS: List[Dict[str, Any]] = [
    {
        "slug": "minimax-h3-fl2va-t2v",
        "comfy_templates": ["08_MiniMaxH3_T2V_AudioVideo.json", "video_minimax_h3_t2v.json"],
        "name": "MiniMax H3 · FL2VA 音画同步视频（文生 / 首尾帧）",
        "category": "video",
        "engine_family": "minimax_h3",
        "description": "原生 768p 24fps 音画同步视频生成，强制 32 倍数分辨率与 5+17k 帧数对齐，支持 8 步 Turbo 与 20 步高画质。",
        "default_params": {
            "width": 1280,
            "height": 736,
            "frames": 124,
            "fps": 24,
            "steps": 8,
            "cfg": 5.0,
            "rife_fps": 0,
            "crf": 18,
        },
        "lora_slots": [
            {
                "node_id": "5",
                "name": "minimax_h3_fl2v_turbo_8step_v1.2_768p_comfyui_bf16.safetensors",
                "strength_model": 1.0,
                "strength_clip": 1.0,
                "enabled": True,
            }
        ],
        "tags": ["MiniMax H3", "音画同步", "T2V", "I2V"],
    },
    {
        "slug": "minimax-h3-ref2va",
        "comfy_templates": ["11_MiniMaxH3_R2V_Reference.json", "video_minimax_h3_r2v.json"],
        "name": "MiniMax H3 · Ref2VA 多参考图主体一致视频",
        "category": "video",
        "engine_family": "minimax_h3",
        "description": "支持最多 9 张参考图锁定多角色与场景外观一致性，同步输出 32kHz 立体声对白与音效。",
        "default_params": {
            "width": 1280,
            "height": 736,
            "frames": 124,
            "fps": 24,
            "steps": 12,
            "cfg": 5.0,
            "crf": 18,
        },
        "lora_slots": [
            {
                "node_id": "5",
                "name": "minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors",
                "strength_model": 1.0,
                "strength_clip": 1.0,
                "enabled": True,
            }
        ],
        "tags": ["MiniMax H3", "Ref2V", "多参考图"],
    },
    {
        "slug": "minimax-h3-continue",
        "comfy_templates": ["10_MiniMaxH3_I2V_Continuation.json", "video_minimax_h3_i2v_continuation.json"],
        "name": "MiniMax H3 · 路线 B 尾段惯性续写",
        "category": "video",
        "engine_family": "minimax_h3",
        "description": "从图库选中上一段视频提取末尾 5 或 22 帧锚定运动惯性，支持追加目标关键帧续写长镜头。",
        "default_params": {
            "width": 1280,
            "height": 736,
            "frames": 124,
            "fps": 24,
            "steps": 10,
            "cfg": 5.0,
            "guide_tail_frames": 22,
        },
        "lora_slots": [],
        "tags": ["MiniMax H3", "续写", "长视频"],
    },
    {
        "slug": "minimax-h3-2k-regen",
        "comfy_templates": ["12_MiniMaxH3_OpenRegenerate2K_IC.json", "open_h3_regenerate_2k_ic.json"],
        "name": "Open-H3-Regenerate-2K-IC · 2K 重绘精修",
        "category": "upscale",
        "engine_family": "minimax_h3",
        "description": "将 768p 草稿视频 3 步重绘放大至 2560×1440 (2K)，保留原音频与人物口型细节。",
        "default_params": {
            "width": 2560,
            "height": 1440,
            "frames": 124,
            "fps": 24,
            "steps": 3,
            "cfg": 1.0,
        },
        "lora_slots": [],
        "tags": ["MiniMax H3", "2K 精修", "Upscale"],
    },
    {
        "slug": "wan22-t2v-14b",
        "comfy_templates": ["01_Wan2.2_14B_T2V_PRO6000.json", "video_wan2_2_14B_t2v.json"],
        "name": "Wan 2.2 · 14B 双专家文生视频（PRO 6000 满血）",
        "category": "video",
        "engine_family": "wan22",
        "description": "阿里通义万相 2.2 14B 双专家高动态电影级文生视频，支持 LightX2V 4 步加速 LoRA。",
        "default_params": {
            "width": 1280,
            "height": 720,
            "frames": 81,
            "fps": 16,
            "steps": 24,
            "cfg": 5.5,
        },
        "lora_slots": [
            {
                "node_id": "5",
                "name": "wan2.2_t2v_lightx2v_4steps_lora.safetensors",
                "strength_model": 1.0,
                "strength_clip": 1.0,
                "enabled": False,
            }
        ],
        "tags": ["Wan 2.2", "14B", "T2V"],
    },
    {
        "slug": "ltx25-av-22b",
        "comfy_templates": ["04_LTX2.5_T2V_AudioVideo.json", "video_ltx2_5_t2v.json"],
        "name": "LTX-2.5 · 22B 原生音画同步 + 2x 空间放大",
        "category": "video",
        "engine_family": "ltx25",
        "description": "Lightricks LTX-2.5 22B 端到端视频+音效同步生成，支持两阶段 2x 放大。",
        "default_params": {
            "width": 1280,
            "height": 768,
            "frames": 97,
            "fps": 24,
            "steps": 20,
            "cfg": 4.0,
        },
        "lora_slots": [],
        "tags": ["LTX-2.5", "音画同步", "22B"],
    },
    {
        "slug": "hunyuan15-720p",
        "comfy_templates": ["06_Hunyuan1.5_720p_T2V_PRO6000.json", "video_hunyuan_video_1.5_720p_t2v.json"],
        "name": "HunyuanVideo 1.5 · 720p 电影质感",
        "category": "video",
        "engine_family": "hunyuan15",
        "description": "腾讯混元视频 1.5 720p 电影光影与中文语义强化工作流。",
        "default_params": {
            "width": 1280,
            "height": 720,
            "frames": 97,
            "fps": 24,
            "steps": 30,
            "cfg": 6.0,
        },
        "lora_slots": [],
        "tags": ["Hunyuan 1.5", "720p", "电影质感"],
    },
    {
        "slug": "moss-image-sft",
        "comfy_templates": ["image_moss_image_t2i.json"],
        # The Base variant has its own official template.
        "comfy_templates_by_param": {"moss_variant": {"base": ["image_moss_image_base_t2i.json"]}},
        "name": "MOSS Image · 插画与可视化坐标排版（Base / SFT）",
        "category": "image",
        "engine_family": "moss",
        "description": "适配 OpenMOSS 坐标排版 JSON 与中英文精准文字渲染，支持 Base（高 Shift 厚涂）与 SFT（多格分镜稳健）一键切换。",
        "default_params": {
            "width": 896,
            "height": 1344,
            "steps": 28,
            "cfg": 3.5,
            "shift": 3.5,
            "sampler": "er_sde",
            "scheduler": "simple",
            "moss_variant": "sft",
        },
        "lora_slots": [],
        "tags": ["MOSS", "海报排版", "漫画分镜", "1K/2K"],
    },
    {
        "slug": "sdxl-inpaint",
        "graph": "sdxl_inpaint",
        "name": "SDXL / MOSS · 局部涂鸦蒙版重绘 (Inpaint)",
        "category": "inpaint",
        "engine_family": "sdxl",
        "description": "配合涂鸦蒙版编辑器（MaskEditor）对图库作品进行修手、换装或局部细节重绘。",
        "default_params": {
            "width": 1024,
            "height": 1024,
            "steps": 26,
            "cfg": 5.5,
            "denoise": 0.65,
            "grow_mask_by": 12,
        },
        "lora_slots": [],
        "tags": ["Inpaint", "局部修复", "Mask"],
    },
    {
        "slug": "seedvr2-upscale",
        "comfy_templates": ["utility_seedvr2_video_upscale.json"],
        "name": "SeedVR2 · AI 单图 / 视频超分精修",
        "category": "upscale",
        "engine_family": "seedvr2",
        "description": "内置 Full-HD / Balanced / Low-VRAM 三档预设，自动 4k+1 时序批帧对齐与色彩校正（lab/wavelet/adain）。",
        "default_params": {
            "width": 1920,
            "height": 1080,
            "steps": 1,
            "seedvr2_preset": "balanced",
            "color_correction": "lab",
            "batch_frames": 13,
            "blocks_to_swap": 0,
        },
        "lora_slots": [],
        "tags": ["SeedVR2", "超分精修", "4k+1"],
    },
]

SEEDVR2_PRESETS: Dict[str, Dict[str, Any]] = {
    "full_hd": {"short_edge": 1080, "batch_frames": 17, "overlap_frames": 4, "blocks_to_swap": 0},
    "balanced": {"short_edge": 768, "batch_frames": 13, "overlap_frames": 3, "blocks_to_swap": 8},
    "low_vram": {"short_edge": 512, "batch_frames": 9, "overlap_frames": 2, "blocks_to_swap": 16},
}


# Most built-in workflows do not embed a graph. On a real ComfyUI they run the workflow of the same
# engine found on that machine: a saved workflow file (the video station notebook syncs the official
# templates there under the first name), ComfyUI's bundled official template, or an example workflow
# shipped by a custom-node pack (matched by the upstream file name).
COMFY_TEMPLATE_CANDIDATES: Dict[str, List[str]] = {
    meta["slug"]: list(meta["comfy_templates"]) for meta in BUILTIN_WORKFLOWS if meta.get("comfy_templates")
}
_TEMPLATES_BY_PARAM: Dict[str, Dict[str, Dict[str, List[str]]]] = {
    meta["slug"]: meta["comfy_templates_by_param"]
    for meta in BUILTIN_WORKFLOWS
    if meta.get("comfy_templates_by_param")
}


def template_candidates(slug: str, snap: Optional[Dict[str, Any]] = None) -> List[str]:
    """Workflow file names to look for on the ComfyUI machine, most specific first."""
    names: List[str] = []
    for param, by_value in _TEMPLATES_BY_PARAM.get(slug, {}).items():
        names.extend(by_value.get(str((snap or {}).get(param) or "").lower(), []))
    names.extend(COMFY_TEMPLATE_CANDIDATES.get(slug, []))
    return list(dict.fromkeys(names))


# Runnable graphs made only of ComfyUI core nodes, for presets that have no official template.
# Model file names are the upstream defaults; change them with node_overrides if yours differ.
EMBEDDED_GRAPHS: Dict[str, Dict[str, Any]] = {
    "sdxl_inpaint": {
        "1": {
            "class_type": "CheckpointLoaderSimple",
            "_meta": {"title": "Checkpoint"},
            "inputs": {"ckpt_name": "sd_xl_base_1.0.safetensors"},
        },
        "2": {
            "class_type": "LoadImage",
            "_meta": {"title": "Source Image"},
            "inputs": {"image": "source.png"},
        },
        "3": {
            "class_type": "LoadImageMask",
            "_meta": {"title": "Inpaint Mask"},
            # The mask editor exports white strokes on black, so any colour channel carries the mask.
            "inputs": {"image": "mask.png", "channel": "red"},
        },
        "4": {
            "class_type": "CLIPTextEncode",
            "_meta": {"title": "Positive Prompt"},
            "inputs": {"text": "", "clip": ["1", 1]},
        },
        "5": {
            "class_type": "CLIPTextEncode",
            "_meta": {"title": "Negative Prompt"},
            "inputs": {"text": "", "clip": ["1", 1]},
        },
        "6": {
            "class_type": "VAEEncodeForInpaint",
            "_meta": {"title": "Encode For Inpaint"},
            "inputs": {"pixels": ["2", 0], "vae": ["1", 2], "mask": ["3", 0], "grow_mask_by": 12},
        },
        "7": {
            "class_type": "KSampler",
            "_meta": {"title": "KSampler"},
            "inputs": {
                "model": ["1", 0],
                "seed": 0,
                "steps": 26,
                "cfg": 5.5,
                "sampler_name": "dpmpp_2m",
                "scheduler": "karras",
                "positive": ["4", 0],
                "negative": ["5", 0],
                "latent_image": ["6", 0],
                "denoise": 0.65,
            },
        },
        "8": {
            "class_type": "VAEDecode",
            "_meta": {"title": "Decode"},
            "inputs": {"samples": ["7", 0], "vae": ["1", 2]},
        },
        "9": {
            "class_type": "SaveImage",
            "_meta": {"title": "Save"},
            "inputs": {"images": ["8", 0], "filename_prefix": "studio/inpaint"},
        },
    },
}

# Snapshot parameters written onto embedded graphs as plain node inputs (snapshot key -> input name).
# Official templates keep their own tuned values for these; use node_overrides to change them there.
_EMBEDDED_EXTRA_INPUTS = {
    "cfg": "cfg",
    "denoise": "denoise",
    "grow_mask_by": "grow_mask_by",
    "sampler": "sampler_name",
    "scheduler": "scheduler",
}

# Graph parameters that only mean something where a workflow's mapping gives them a target input.
_MAPPED_ONLY_PARAMS = ("steps", "cfg", "shift", "sampler", "scheduler", "denoise", "grow_mask_by", "frames", *EXTRA_FIELDS)

_IMAGE_LOADER_INPUTS = {"LoadImage": "image", "LoadImageMask": "image"}
_VIDEO_LOADER_INPUTS = {"LoadVideo": "file", "VHS_LoadVideo": "video"}
_ACTIVE_COMFY = ("running", "queuing_gpu", "provisioning", "launching_notebook", "waiting_drive_auth")
_MAX_JOB_SECONDS = 6 * 3600
_UNCONFIRMED_SECONDS = 600
_MISSING_JOB_SECONDS = 120


def _media_type(filename: str, kind: str) -> str:
    # MIME databases vary by host (notably GLB, FLAC and Opus). Do not render unknown files as images.
    suffix = Path(filename).suffix.lower()
    known = {".glb": "model/gltf-binary", ".flac": "audio/flac", ".opus": "audio/ogg", ".m4a": "audio/mp4"}
    mime = known.get(suffix) or mimetypes.guess_type(filename)[0]
    if mime and mime.startswith(("video/", "image/", "audio/", "model/")):
        return mime
    return {"video": "video/mp4", "audio": "audio/flac", "image": "image/png", "gif": "image/gif",
            "model": "model/gltf-binary"}.get(kind, "application/octet-stream")


def _studio_media_dir() -> Path:
    d = get_settings().data_dir / "studio" / "media"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _safe_json_loads(raw: str, fallback: Any) -> Any:
    try:
        parsed = json.loads(raw)
        return parsed
    except Exception:
        return fallback


def builtin_workflow_metas() -> List[Dict[str, Any]]:
    """Every built-in workflow: the engine presets above, then the bundled runnable workflows."""
    taken = {meta["slug"] for meta in BUILTIN_WORKFLOWS}
    return BUILTIN_WORKFLOWS + [meta for meta in load_bundled_workflows() if meta["slug"] not in taken]


def _build_default_graph_for_workflow(meta: Dict[str, Any]) -> Dict[str, Any]:
    if meta.get("bundled_graph"):
        return copy.deepcopy(meta["bundled_graph"])
    if meta.get("graph"):
        return copy.deepcopy(EMBEDDED_GRAPHS[meta["graph"]])
    g = copy.deepcopy(DEFAULT_MOCK_WORKFLOW_GRAPH)
    defaults = meta.get("default_params") or {}
    if defaults.get("width"):
        g["3"]["inputs"]["width"] = int(defaults["width"])
    if defaults.get("height"):
        g["3"]["inputs"]["height"] = int(defaults["height"])
    if defaults.get("frames"):
        g["3"]["inputs"]["length"] = int(defaults["frames"])
    if defaults.get("steps"):
        g["4"]["inputs"]["steps"] = int(defaults["steps"])
    if defaults.get("cfg") is not None:
        g["4"]["inputs"]["cfg"] = float(defaults["cfg"])
    if defaults.get("shift") is not None:
        g["4"]["inputs"]["shift"] = float(defaults["shift"])
    if defaults.get("sampler"):
        g["4"]["inputs"]["sampler_name"] = str(defaults["sampler"])
    if defaults.get("scheduler"):
        g["4"]["inputs"]["scheduler"] = str(defaults["scheduler"])
    loras = meta.get("lora_slots") or []
    if loras:
        first = loras[0]
        g["5"] = {
            "class_type": "LoraLoader",
            "_meta": {"title": "Primary LoRA"},
            "inputs": {
                "lora_name": first["name"],
                "strength_model": float(first.get("strength_model", 1.0)),
                "strength_clip": float(first.get("strength_clip", 1.0)),
            },
        }
    return g


def align_h3_dimension(val: int) -> int:
    return max(64, int(round(val / 32.0)) * 32)


def align_h3_frames(frames: int) -> int:
    """Align requested frame count upward to MiniMax H3 5 + 17k constraint (max 3600)."""
    clamped = max(5, min(int(frames), 3600))
    if (clamped - 5) % 17 == 0:
        return clamped
    k = math.ceil((clamped - 5) / 17.0)
    aligned = 5 + 17 * k
    return min(aligned, 3592)  # 5 + 17*211 = 3592 <= 3600


def align_ltx_dimension(val: int) -> int:
    """LTX-2.5 two-pass graphs render at half size first, so the output is a multiple of 64."""
    return max(128, int(round(val / 64.0)) * 64)


def align_ltx_frames(frames: int) -> int:
    """Align a frame count upward to LTX's 8k + 1 constraint (max 481, about 20 s at 24 fps)."""
    clamped = max(9, min(int(frames), 481))
    return 1 + 8 * math.ceil((clamped - 1) / 8.0)


def align_seedvr2_batch_frames(frames: int) -> int:
    clamped = max(1, min(int(frames), 65))
    if (clamped - 1) % 4 == 0:
        return clamped
    return min(65, 1 + 4 * math.ceil((clamped - 1) / 4.0))


def align_studio_params(
    workflow: StudioWorkflow,
    req: StudioTaskCreateRequest,
) -> Tuple[Dict[str, Any], List[str]]:
    """Merge workflow defaults + request overrides and enforce engine constraints (H3 / MOSS / SeedVR2)."""
    defaults = _safe_json_loads(workflow.default_params_json, {})
    if not isinstance(defaults, dict):
        defaults = {}
    # Imported defaults describe graph parameters, not private queue state or dispatch permissions.
    params: Dict[str, Any] = {k: v for k, v in defaults.items() if not k.startswith("_")}
    notes: List[str] = []

    for field in (
        "width",
        "height",
        "steps",
        "cfg",
        "shift",
        "sampler",
        "scheduler",
        "seed",
        "frames",
        "fps",
        "rife_fps",
        "crf",
        "denoise",
        "grow_mask_by",
        "seedvr2_preset",
        "moss_variant",
        "guide_tail_frames",
        *EXTRA_FIELDS,
    ):
        val = getattr(req, field, None)
        if field != "tracks" and val is not None:
            params[field] = val

    if params.get("seed") is None:
        params["seed"] = secrets.randbelow(2_147_483_647)

    engine = (workflow.engine_family or "generic").lower()

    # 1. MiniMax H3 hard constraints: width/height multiples of 32, frames = 5 + 17k at 24fps
    if engine in ("minimax_h3", "pi_h3", "h3_pose"):
        orig_w = int(params.get("width") or 1280)
        orig_h = int(params.get("height") or 736)
        new_w = align_h3_dimension(orig_w)
        new_h = align_h3_dimension(orig_h)
        if new_w != orig_w or new_h != orig_h:
            notes.append(f"H3 分辨率已自动对齐至 32 倍数：{orig_w}×{orig_h} → {new_w}×{new_h}")
        params["width"] = new_w
        params["height"] = new_h

        orig_f = int(params.get("frames") or 124)
        new_f = align_h3_frames(orig_f)
        if new_f != orig_f:
            notes.append(f"H3 帧数已向上对齐至 5+17k 约束：{orig_f} → {new_f} 帧")
        params["frames"] = new_f
        params["fps"] = 24
        params["actual_duration_sec"] = round(new_f / 24.0, 2)

    elif engine in ("ltx25", "wan22"):
        step = studio_profiles.dimension_step(workflow.slug, engine)
        orig_w, orig_h = int(params.get("width") or 1280), int(params.get("height") or 704)
        new_w, new_h = (max(128, round(x / step) * step) for x in (orig_w, orig_h))
        if (new_w, new_h) != (orig_w, orig_h):
            notes.append(f"分辨率已对齐至 {step} 倍数：{orig_w}×{orig_h} → {new_w}×{new_h}")
        params.update(width=new_w, height=new_h)
        mapping = _safe_json_loads(workflow.param_mapping_json, {})
        if not mapping or "frames" in mapping:
            orig_f = int(params.get("frames") or 121)
            if engine == "ltx25":
                new_f = align_ltx_frames(orig_f)
            else:
                new_f = 1 + 4 * math.ceil((max(5, min(481, orig_f)) - 1) / 4)
            if new_f != orig_f:
                rule = "8k+1" if engine == "ltx25" else "4k+1"
                notes.append(f"帧数已对齐至 {rule}：{orig_f} → {new_f} 帧")
            fps = defaults.get("fps", 24)
            if not isinstance(fps, (float, int)) or not 1 <= fps <= 120:
                raise ValueError("工作流帧率应为 1–120 fps")
            params.update(frames=new_f, fps=fps)
            params["actual_duration_sec"] = round(new_f / params["fps"], 2)
        else:
            params.pop("fps", None)

    elif engine in ("ace_step", "mmaudio", "void"):
        duration = params.get("duration_sec")
        if duration is None or duration < (1 if engine == 'ace_step' else 0.1):
            raise ValueError("请设置有效片段时长（音乐至少 1 秒）")
        if engine == 'mmaudio' and duration > 8:
            raise ValueError("MMAudio 每次最多处理 8 秒，请缩短片段")
        params["actual_duration_sec"] = duration

    # 2. MOSS Base / SFT recommendations & anti-footgun guardrails
    elif engine == "moss":
        variant = str(params.get("moss_variant") or "sft").lower()
        # A workflow with its own graph and mapping loads one fixed MOSS model: the variant is a
        # property of that graph, not something a request can switch.
        pinned = str(defaults.get("moss_variant") or "").lower()
        if pinned and _safe_json_loads(workflow.param_mapping_json, {}) and variant != pinned:
            notes.append(f"该工作流固定使用 MOSS {pinned.upper()} 模型，已忽略请求中的 {variant.upper()} 切换")
            variant = pinned
        params["moss_variant"] = variant
        if variant == "base":
            params.setdefault("steps", 36)
            params.setdefault("cfg", 3.2)
            params.setdefault("shift", 5.0)
            if float(params.get("shift", 5.0)) < 4.3:
                notes.append("预警：MOSS Base 建议 shift >= 4.3（当前偏低，易导致色彩发灰）")
        else:
            params.setdefault("steps", 28)
            params.setdefault("cfg", 3.5)
            params.setdefault("shift", 3.5)
        w = int(params.get("width") or 896)
        h = int(params.get("height") or 1344)
        # Snap to 16px multiples for MOSS canvas coordinates
        w16 = max(64, int(round(w / 16.0)) * 16)
        h16 = max(64, int(round(h / 16.0)) * 16)
        if w16 != w or h16 != h:
            notes.append(f"MOSS 画布已吸附至 16 倍数：{w}×{h} → {w16}×{h16}")
        params["width"] = w16
        params["height"] = h16
        if w16 * h16 > 2048 * 2048:
            notes.append(f"显存提醒：当前单图像素 {w16}×{h16} 较高，建议开启 High-RAM 或切至 PRO 6000 / H100")

    # 3. SeedVR2 preset alignment (4k+1 batch frames)
    elif engine == "seedvr2":
        preset_key = str(params.get("seedvr2_preset") or "balanced").lower()
        preset_vals = SEEDVR2_PRESETS.get(preset_key, SEEDVR2_PRESETS["balanced"])
        params["seedvr2_preset"] = preset_key
        for pk, pv in preset_vals.items():
            if req.seedvr2_preset is not None:
                params[pk] = pv
            else:
                params.setdefault(pk, pv)
        orig_bf = int(params.get("batch_frames", 13))
        new_bf = align_seedvr2_batch_frames(orig_bf)
        if new_bf != orig_bf:
            notes.append(f"SeedVR2 时序批帧已对齐至 4k+1：{orig_bf} → {new_bf}")
        params["batch_frames"] = new_bf

    if "tracks" in _safe_json_loads(workflow.param_mapping_json, {}):
        if not req.tracks or any(not 2 <= len(track) <= 512 for track in req.tracks):
            raise ValueError("请在首帧上画出运动轨迹，每条轨迹需要 2–512 个点。")
        if not params.get("width") or not params.get("height"):
            raise ValueError("轨迹工作流需要明确的输出尺寸")
        params["tracks"] = [[point.model_dump() for point in path] for path in req.tracks]

    # 4. LoRA slots & references
    if req.loras:
        params["loras"] = [l.model_dump() for l in req.loras]
    else:
        default_loras = _safe_json_loads(workflow.lora_slots_json, [])
        if isinstance(default_loras, list) and default_loras:
            params["loras"] = default_loras
    if req.reference_asset_ids:
        params["reference_asset_ids"] = list(req.reference_asset_ids)
    if req.mask_asset_id:
        params["mask_asset_id"] = req.mask_asset_id
    if req.media:
        params["media"] = req.media
    if req.postprocess:
        params["postprocess"] = req.postprocess
    if req.segment_sec:
        params["segment_sec"] = req.segment_sec

    return params, notes


def apply_loras_to_graph(graph: Dict[str, Any], loras: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], List[str]]:
    """Apply LoRA slots to a graph.

    A slot is matched to a LoRA loader node by its ``node_id``, else by the file the node already
    loads. Enabled LoRAs with no node of their own are inserted into the model chain; a graph that
    has no model chain (the offline preview graph) records them as stand-alone loader nodes.
    """
    patched = copy.deepcopy(graph)
    changes: List[str] = []
    loader_ids = [
        node_id
        for node_id, node in patched.items()
        if isinstance(node, dict) and "lora_name" in (node.get("inputs") or {})
    ]
    extras: List[Dict[str, Any]] = []
    for lora in loras:
        if not isinstance(lora, dict) or not lora.get("name"):
            continue
        enabled = bool(lora.get("enabled", True))
        node_id = str(lora.get("node_id") or "").strip()
        sm = float(lora.get("strength_model", 1.0)) if enabled else 0.0
        sc = float(lora.get("strength_clip", 1.0)) if enabled else 0.0
        if not (node_id and isinstance(patched.get(node_id), dict)):
            node_id = next(
                (nid for nid in loader_ids if patched[nid]["inputs"]["lora_name"] == lora["name"]), ""
            )
        if node_id:
            node = patched[node_id]
            inputs = node.setdefault("inputs", {})
            inputs["lora_name"] = str(lora["name"])
            inputs["strength_model"] = sm
            if node.get("class_type") not in ("LoraLoaderModelOnly", "LTXICLoRALoaderModelOnly"):
                inputs["strength_clip"] = sc
            changes.append(f"{node_id}.lora({lora['name']}@{sm:.2f})")
        elif enabled:
            extras.append({"name": str(lora["name"]), "strength_model": sm, "strength_clip": sc})

    if extras:
        inserted = chain_extra_loras(patched, extras) if graph_is_executable(patched) else []
        if inserted:
            changes += [f"{nid}.lora({lora['name']}@{lora['strength_model']:.2f})" for nid, lora in zip(inserted, extras)]
        else:
            for idx, lora in enumerate(extras, start=1):
                new_id = f"lora_chain_{idx}"
                patched[new_id] = {
                    "class_type": "LoraLoader",
                    "_meta": {"title": f"Auto-Chained LoRA #{idx}"},
                    "inputs": {
                        "lora_name": lora["name"],
                        "strength_model": lora["strength_model"],
                        "strength_clip": lora["strength_clip"],
                    },
                }
                changes.append(f"{new_id}.lora({lora['name']}@{lora['strength_model']:.2f})")
    return patched, changes


# ---------- Mixed Storyboard / WebUI Prompt Batch Parser ----------

LORA_TAG_RE = re.compile(r"<lora:([^:>]+):([0-9.]+)(?::([0-9.]+))?>", re.IGNORECASE)
KV_PARAM_PATTERNS = {
    "steps": re.compile(r"\b(?:steps|步数)\s*[:=：]\s*(\d+)", re.IGNORECASE),
    "cfg": re.compile(r"\b(?:cfg(?:\s*scale)?)\s*[:=：]\s*([0-9.]+)", re.IGNORECASE),
    "shift": re.compile(r"\b(?:shift)\s*[:=：]\s*([0-9.]+)", re.IGNORECASE),
    "seed": re.compile(r"\b(?:seed|种子)\s*[:=：]\s*(\d+)", re.IGNORECASE),
    "frames": re.compile(r"\b(?:frames|帧数|length)\s*[:=：]\s*(\d+)", re.IGNORECASE),
    "sampler": re.compile(r"\b(?:sampler|采样器)\s*[:=：]\s*([A-Za-z0-9_+-]+)", re.IGNORECASE),
    "scheduler": re.compile(r"\b(?:scheduler|调度器)\s*[:=：]\s*([A-Za-z0-9_+-]+)", re.IGNORECASE),
    "size": re.compile(r"\b(?:size|resolution|尺寸|分辨率)?\s*[:=：]?\s*(\d{3,4})\s*[xX×*]\s*(\d{3,4})\b"),
}


def _extract_shot_fields(block: str, index: int, fallback_title: str = "") -> Optional[ParsedPromptShot]:
    lines = [l.strip() for l in block.strip().splitlines() if l.strip()]
    if not lines:
        return None

    title = fallback_title or f"镜头 #{index}"
    pos_lines: List[str] = []
    neg_lines: List[str] = []
    mode = "pos"
    params: Dict[str, Any] = {}
    loras: List[StudioLoraSlot] = []

    for raw_line in lines:
        # Strip markdown fences and quote commentary
        if raw_line.startswith("```"):
            continue
        if raw_line.startswith(">") and not re.search(r"(?:prompt|正向|负向|negative)", raw_line, re.I):
            continue

        # Heading line becomes title
        if raw_line.startswith("#"):
            candidate_title = raw_line.lstrip("#").strip()
            if candidate_title:
                title = candidate_title[:120]
            continue

        # Extract <lora:name:weight> tags anywhere
        for m in LORA_TAG_RE.finditer(raw_line):
            loras.append(
                StudioLoraSlot(
                    name=m.group(1).strip(),
                    strength_model=float(m.group(2)),
                    strength_clip=float(m.group(3) or m.group(2)),
                    enabled=True,
                )
            )
        line = LORA_TAG_RE.sub("", raw_line).strip()
        if not line:
            continue

        # Negative prompt prefix
        neg_match = re.match(
            r"^(?:\*\*)?(?:negative\s*prompt|negative|neg|负向提示词|反向提示词|负向)(?:\*\*)?\s*[:：]\s*(.*)$",
            line,
            re.IGNORECASE,
        )
        if neg_match:
            mode = "neg"
            rest = neg_match.group(1).strip()
            if rest:
                neg_lines.append(rest)
            continue

        # Positive prompt prefix
        pos_match = re.match(
            r"^(?:\*\*)?(?:positive\s*prompt|positive|prompt|正向提示词|提示词|正向|画面描述)(?:\*\*)?\s*[:：]\s*(.*)$",
            line,
            re.IGNORECASE,
        )
        if pos_match:
            mode = "pos"
            rest = pos_match.group(1).strip()
            if rest:
                pos_lines.append(rest)
            continue

        # Parameter dump line (WebUI / NovelAI style)
        param_hits = 0
        for key, pat in KV_PARAM_PATTERNS.items():
            m = pat.search(line)
            if not m:
                continue
            param_hits += 1
            if key == "size":
                params["width"] = int(m.group(1))
                params["height"] = int(m.group(2))
            elif key in ("steps", "seed", "frames"):
                params[key] = int(m.group(1))
            elif key in ("cfg", "shift"):
                params[key] = float(m.group(1))
            else:
                params[key] = m.group(1).strip()

        if param_hits >= 2 or re.match(r"^(?:steps|cfg|size|seed|sampler|shift|参数)\s*[:=：]", line, re.I):
            continue

        # Skip pure commentary notes
        if re.match(r"^(?:备注|说明|note|thinking|思考)\s*[:：]", line, re.I):
            continue

        if mode == "neg":
            neg_lines.append(line)
        else:
            pos_lines.append(line)

    prompt_text = " ".join(pos_lines).strip(" ,;")
    if not prompt_text:
        return None

    return ParsedPromptShot(
        index=index,
        title=title,
        prompt=prompt_text,
        negative_prompt=" ".join(neg_lines).strip(" ,;"),
        width=params.get("width"),
        height=params.get("height"),
        steps=params.get("steps"),
        cfg=params.get("cfg"),
        shift=params.get("shift"),
        seed=params.get("seed"),
        sampler=params.get("sampler"),
        scheduler=params.get("scheduler"),
        frames=params.get("frames"),
        loras=loras,
    )


def parse_mixed_prompts(raw_text: str) -> PromptParseResponse:
    """Parse Markdown storyboards, tables, code blocks, or WebUI param dumps into structured shots."""
    text = raw_text.replace("\r\n", "\n").strip()
    shots: List[ParsedPromptShot] = []
    warnings: List[str] = []

    # 1. Detect Markdown table rows if present
    table_lines = [l.strip() for l in text.splitlines() if l.strip().startswith("|") and l.strip().endswith("|")]
    if len(table_lines) >= 3 and re.match(r"^\|[\s:|-]+\|$", table_lines[1]):
        headers = [c.strip().lower() for c in table_lines[0].strip("|").split("|")]
        for row_idx, row in enumerate(table_lines[2:], start=1):
            cols = [c.strip() for c in row.strip("|").split("|")]
            if len(cols) < 2:
                continue
            title = cols[0] or f"表格镜头 #{row_idx}"
            prompt_parts = []
            neg_text = ""
            size_w: Optional[int] = None
            size_h: Optional[int] = None
            for h_name, val in zip(headers, cols):
                if not val:
                    continue
                if any(k in h_name for k in ("neg", "负", "反")):
                    neg_text = val
                elif any(k in h_name for k in ("size", "尺寸", "分辨率")):
                    sm = KV_PARAM_PATTERNS["size"].search(val)
                    if sm:
                        size_w, size_h = int(sm.group(1)), int(sm.group(2))
                elif any(k in h_name for k in ("prompt", "提示", "画面", "描述", "分镜")):
                    prompt_parts.append(val)
            prompt_joined = " ".join(prompt_parts).strip() or cols[1]
            if prompt_joined:
                shots.append(
                    ParsedPromptShot(
                        index=len(shots) + 1,
                        title=title[:120],
                        prompt=prompt_joined,
                        negative_prompt=neg_text,
                        width=size_w,
                        height=size_h,
                    )
                )
        if shots:
            return PromptParseResponse(shots=shots, warnings=warnings)

    # 2. Split by Markdown headings, horizontal rules, or numbered shot dividers
    sections = re.split(
        r"\n(?=#{1,4}\s+|---+\s*\n|\*\*\*+\s*\n|(?:镜头|分镜|Shot|Scene|Panel)\s*#?\d+\b)",
        text,
        flags=re.IGNORECASE,
    )
    if len(sections) == 1:
        # Try blank-line paragraph split when multiple prompts pasted together
        paras = [p.strip() for p in re.split(r"\n\s*\n+", text) if p.strip()]
        if len(paras) > 1 and not any(
            re.match(r"^(?:negative|负向|steps|cfg)\s*[:：]", p, re.I) for p in paras[1:]
        ):
            sections = paras

    for sec in sections:
        parsed = _extract_shot_fields(sec, len(shots) + 1)
        if parsed is not None:
            shots.append(parsed)

    if not shots:
        warnings.append("未能从输入中识别出有效提示词，请检查是否包含非空文本。")
    return PromptParseResponse(shots=shots, warnings=warnings)


def _render_mock_svg_artifact(
    title: str,
    workflow_name: str,
    prompt: str,
    width: int,
    height: int,
    seed: int,
    kind: str,
) -> bytes:
    """Generate a crisp self-contained SVG preview artifact for offline/mock Studio gallery testing."""
    safe_title = html.escape((title or workflow_name)[:48])
    safe_wf = html.escape(workflow_name[:52])
    safe_prompt = html.escape((prompt or "No prompt")[:140])
    accent = "#22d3ee" if kind == "video" else "#34d399"
    badge = "VIDEO · 24FPS" if kind == "video" else "IMAGE · STUDIO"
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="800" height="500" viewBox="0 0 800 500">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#090d16"/>
      <stop offset="55%" stop-color="#111b2e"/>
      <stop offset="100%" stop-color="#0f2933"/>
    </linearGradient>
  </defs>
  <rect width="800" height="500" fill="url(#bg)"/>
  <rect x="28" y="28" width="744" height="444" rx="20" fill="none" stroke="{accent}" stroke-opacity="0.35" stroke-width="2"/>
  <rect x="52" y="54" width="160" height="28" rx="8" fill="{accent}" fill-opacity="0.16"/>
  <text x="66" y="73" fill="{accent}" font-family="monospace" font-size="13" font-weight="bold">{badge}</text>
  <text x="52" y="130" fill="#f8fafc" font-family="sans-serif" font-size="24" font-weight="bold">{safe_title}</text>
  <text x="52" y="164" fill="#94a3b8" font-family="monospace" font-size="14">{safe_wf}</text>
  <rect x="52" y="196" width="696" height="170" rx="14" fill="#090d16" fill-opacity="0.7" stroke="#1e293b"/>
  <text x="72" y="232" fill="#cbd5e1" font-family="sans-serif" font-size="15">{safe_prompt[:64]}</text>
  <text x="72" y="262" fill="#cbd5e1" font-family="sans-serif" font-size="15">{safe_prompt[64:128]}</text>
  <text x="52" y="424" fill="#64748b" font-family="monospace" font-size="13">RES: {width}x{height}  |  SEED: {seed}  |  COLAB WEB STUDIO</text>
</svg>"""
    return svg.encode("utf-8")


class StudioService:
    """Creative Studio service: workflows, snapshot task queue, offline gallery, ZIP export, OpenAI image bridge."""

    def __init__(self) -> None:
        self._embedded_graphs_synced = False
        self._seed_lock = asyncio.Lock()
        self._task_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()

    def task_lock(self, task_id: str) -> asyncio.Lock:
        return self._task_locks.setdefault(task_id, asyncio.Lock())

    async def ensure_seeded(self, db: AsyncSession) -> None:
        async with self._seed_lock:
            if not self._embedded_graphs_synced:
                await self.sync_builtin_workflows(db)
                self._embedded_graphs_synced = True
            elif not await db.scalar(select(StudioWorkflow.id).limit(1)) or not await db.scalar(
                select(StudioProject.id).limit(1)
            ):
                await self.seed_defaults(db)

    @staticmethod
    def _apply_bundled_meta(wf: StudioWorkflow, meta: Dict[str, Any]) -> None:
        """Write a bundled workflow's graph, mapping and presentation onto its database row."""
        graph, mapping = meta["bundled_graph"], meta["param_mapping"]
        wf.name = meta["name"]
        wf.category = meta["category"]
        wf.engine_family = meta["engine_family"]
        wf.description = meta["description"]
        wf.workflow_json = json.dumps(graph, ensure_ascii=False)
        wf.param_mapping_json = json.dumps(mapping, ensure_ascii=False)
        wf.default_params_json = json.dumps(meta.get("default_params") or {}, ensure_ascii=False)
        wf.lora_slots_json = json.dumps(meta.get("lora_slots") or [], ensure_ascii=False)
        wf.tags_json = json.dumps(meta.get("tags") or [], ensure_ascii=False)
        wf.bundled_digest = bundle_digest(graph, mapping)

    async def sync_builtin_workflows(self, db: AsyncSession) -> None:
        """Bring the built-in workflows of an existing database up to date with this version.

        Adds built-ins that did not exist when the database was first seeded, gives presets their
        embedded graph, and refreshes bundled workflows whose files changed - but never one whose
        node graph the user has replaced with their own.
        """
        await self.seed_defaults(db)
        changed = False
        for meta in builtin_workflow_metas():
            wf = (
                await db.execute(select(StudioWorkflow).where(StudioWorkflow.slug == meta["slug"]))
            ).scalar_one_or_none()
            if wf is None or not wf.is_builtin:
                continue
            stored = _safe_json_loads(wf.workflow_json, {})
            has_graph = graph_is_executable(stored) or is_ui_workflow(stored)
            if meta.get("bundled_graph"):
                if wf.bundled_digest == bundle_digest(meta["bundled_graph"], meta["param_mapping"]):
                    continue
                stored_mapping = _safe_json_loads(wf.param_mapping_json, {})
                untouched = bool(wf.bundled_digest) and wf.bundled_digest == bundle_digest(
                    stored if isinstance(stored, dict) else {},
                    stored_mapping if isinstance(stored_mapping, dict) else {},
                )
                if untouched or not has_graph:
                    self._apply_bundled_meta(wf, meta)
                    changed = True
            elif meta.get("graph") and not has_graph:
                wf.workflow_json = json.dumps(_build_default_graph_for_workflow(meta), ensure_ascii=False)
                changed = True
        if changed:
            await db.commit()

    async def restore_builtin_graph(self, db: AsyncSession, wf: StudioWorkflow) -> bool:
        """Put a built-in workflow's shipped graph (and mapping) back. False if it ships none."""
        meta = next((m for m in builtin_workflow_metas() if m["slug"] == wf.slug), None)
        if meta is None or not wf.is_builtin:
            return False
        if meta.get("bundled_graph"):
            self._apply_bundled_meta(wf, meta)
        elif meta.get("graph"):
            wf.workflow_json = json.dumps(_build_default_graph_for_workflow(meta), ensure_ascii=False)
            wf.param_mapping_json = "{}"
        else:
            return False
        await db.commit()
        return True

    async def seed_defaults(self, db: AsyncSession) -> None:
        # Ensure default project
        default_proj = (
            await db.execute(select(StudioProject).where(StudioProject.name == "默认项目"))
        ).scalar_one_or_none()
        if default_proj is None:
            db.add(
                StudioProject(
                    name="默认项目",
                    description="未指定项目时的默认作品归档目录",
                    drive_folder="ComfyUI_Video/output/projects/default",
                )
            )

        existing_slugs = set(
            (await db.execute(select(StudioWorkflow.slug))).scalars().all()
        )
        for meta in builtin_workflow_metas():
            if meta["slug"] in existing_slugs:
                continue
            wf = StudioWorkflow(
                slug=meta["slug"],
                name=meta["name"],
                category=meta["category"],
                engine_family=meta["engine_family"],
                description=meta["description"],
                workflow_json=json.dumps(_build_default_graph_for_workflow(meta), ensure_ascii=False),
                default_params_json=json.dumps(meta.get("default_params") or {}, ensure_ascii=False),
                lora_slots_json=json.dumps(meta.get("lora_slots") or [], ensure_ascii=False),
                tags_json=json.dumps(meta.get("tags") or [], ensure_ascii=False),
                is_builtin=True,
            )
            if meta.get("bundled_graph"):
                self._apply_bundled_meta(wf, meta)
            db.add(wf)
        await db.commit()

    def to_workflow_response(self, wf: StudioWorkflow) -> StudioWorkflowResponse:
        raw_loras = _safe_json_loads(wf.lora_slots_json, [])
        loras = [
            StudioLoraSlot(**item)
            for item in (raw_loras if isinstance(raw_loras, list) else [])
            if isinstance(item, dict) and item.get("name")
        ]
        graph = _safe_json_loads(wf.workflow_json, {})
        templates = template_candidates(wf.slug)
        executable = graph_is_executable(graph)
        mapping = parse_mapping(_safe_json_loads(wf.param_mapping_json, {}), graph) if executable else {}
        if executable:
            graph_source = "api"
        elif is_ui_workflow(graph):
            graph_source = "editor"
        else:
            graph_source = "comfy_template" if templates else "none"
        return StudioWorkflowResponse(
            id=wf.id,
            slug=wf.slug,
            name=wf.name,
            category=wf.category,
            engine_family=wf.engine_family,
            description=wf.description,
            workflow_json=graph,
            graph_source=graph_source,
            comfy_templates=templates if graph_source == "comfy_template" else [],
            param_mapping=mapping,
            required_models=required_models(graph) if executable else [],
            preparation=studio_profiles.preparation(wf.slug, bundle_digest(graph, mapping)) if wf.is_builtin else {},
            default_params=_safe_json_loads(wf.default_params_json, {}),
            lora_slots=loras,
            tags=_safe_json_loads(wf.tags_json, []),
            is_builtin=wf.is_builtin,
            created_at=wf.created_at,
            updated_at=wf.updated_at,
        )

    async def to_project_response(self, db: AsyncSession, proj: StudioProject) -> StudioProjectResponse:
        cnt = (
            await db.execute(
                select(func.count(GalleryAsset.id)).where(GalleryAsset.project_id == proj.id)
            )
        ).scalar_one() or 0
        return StudioProjectResponse(
            id=proj.id,
            name=proj.name,
            description=proj.description,
            drive_folder=proj.drive_folder,
            asset_count=int(cnt),
            created_at=proj.created_at,
            updated_at=proj.updated_at,
        )

    async def to_asset_response(self, db: AsyncSession, asset: GalleryAsset) -> GalleryAssetResponse:
        proj_name = ""
        if asset.project_id:
            proj = await db.get(StudioProject, asset.project_id)
            if proj:
                proj_name = proj.name
        return GalleryAssetResponse(
            id=asset.id,
            project_id=asset.project_id,
            project_name=proj_name,
            task_id=asset.task_id,
            runtime_id=asset.runtime_id,
            account_name=asset.account_name,
            workflow_slug=asset.workflow_slug,
            workflow_name=asset.workflow_name,
            kind=asset.kind,
            filename=asset.filename,
            media_url=f"/api/studio/gallery/{asset.id}/media",
            remote_url=asset.remote_url,
            mime_type=asset.mime_type,
            width=asset.width,
            height=asset.height,
            duration_sec=asset.duration_sec,
            file_size_bytes=asset.file_size_bytes,
            prompt=asset.prompt,
            negative_prompt=asset.negative_prompt,
            params=_safe_json_loads(asset.params_json, {}),
            tags=_safe_json_loads(asset.tags_json, []),
            is_favorite=asset.is_favorite,
            created_at=asset.created_at,
        )

    async def to_task_response(self, db: AsyncSession, task: StudioTask) -> StudioTaskResponse:
        proj_name = ""
        if task.project_id:
            proj = await db.get(StudioProject, task.project_id)
            if proj:
                proj_name = proj.name
        asset_ids = list(
            (
                await db.execute(
                    select(GalleryAsset.id).where(GalleryAsset.task_id == task.id)
                )
            )
            .scalars()
            .all()
        )
        snap = _safe_json_loads(task.params_snapshot_json, {})
        notes = snap.get("_alignment_notes", []) if isinstance(snap, dict) else []
        return StudioTaskResponse(
            id=task.id,
            project_id=task.project_id,
            project_name=proj_name,
            account_id=task.account_id,
            runtime_id=task.runtime_id,
            workflow_slug=task.workflow_slug,
            workflow_name=task.workflow_name,
            title=task.title,
            status=task.status,
            prompt=task.prompt,
            negative_prompt=task.negative_prompt,
            params_snapshot={k: v for k, v in snap.items() if not k.startswith("_")}
            if isinstance(snap, dict)
            else {},
            alignment_notes=[str(n) for n in notes] if isinstance(notes, list) else [],
            dispatch_when_ready=bool(isinstance(snap, dict) and snap.get("_dispatch_when_ready")),
            remote_prompt_id=task.remote_prompt_id,
            progress_pct=task.progress_pct,
            stage_timings=_safe_json_loads(task.stage_timings_json, {}),
            error_message=task.error_message,
            asset_ids=asset_ids,
            created_at=task.created_at,
            started_at=task.started_at,
            completed_at=task.completed_at,
        )

    async def resolve_or_create_project(
        self,
        db: AsyncSession,
        project_id: Optional[str] = None,
        project_name: Optional[str] = None,
    ) -> Optional[StudioProject]:
        if project_id:
            proj = await db.get(StudioProject, project_id)
            if proj:
                return proj
        if project_name and project_name.strip():
            clean = project_name.strip()
            existing = (
                await db.execute(select(StudioProject).where(StudioProject.name == clean))
            ).scalar_one_or_none()
            if existing:
                return existing
            created = StudioProject(
                name=clean,
                drive_folder=f"ComfyUI_Video/output/projects/{clean}",
            )
            db.add(created)
            await db.flush()
            return created
        return (
            await db.execute(select(StudioProject).where(StudioProject.name == "默认项目"))
        ).scalar_one_or_none()

    async def create_snapshot_task(
        self,
        db: AsyncSession,
        req: StudioTaskCreateRequest,
    ) -> StudioTask:
        await self.ensure_seeded(db)
        wf = (
            await db.execute(
                select(StudioWorkflow).where(StudioWorkflow.slug == req.workflow_slug.strip())
            )
        ).scalar_one_or_none()
        if wf is None:
            raise KeyError(f"Studio workflow not found: {req.workflow_slug}")

        proj = await self.resolve_or_create_project(db, req.project_id, req.project_name)
        aligned_params, notes = align_studio_params(wf, req)
        base_graph = _safe_json_loads(wf.workflow_json, DEFAULT_MOCK_WORKFLOW_GRAPH)
        if not isinstance(base_graph, dict) or not base_graph:
            base_graph = copy.deepcopy(DEFAULT_MOCK_WORKFLOW_GRAPH)

        mapping = (
            parse_mapping(_safe_json_loads(wf.param_mapping_json, {}), base_graph)
            if graph_is_executable(base_graph)
            else {}
        )
        profile = studio_profiles.preparation(wf.slug, bundle_digest(base_graph, mapping)) if wf.is_builtin else {}
        if req.auto_precision and (not profile.get('precision_pair') or req.node_overrides):
            raise ValueError('自动精度仅适用于未覆盖节点的内置 LTX 双精度工作流')
        if req.media and (set(req.media) - (set(mapping) & set(MEDIA_PARAMS))):
            raise ValueError('工作流没有对应的素材输入，请重新选择素材')
        if req.segment_sec and not profile:
            raise ValueError('仅支持内置后处理图分段')
        if mapping:
            # The workflow says exactly which node inputs each parameter controls: write those and
            # nothing else, and keep parameters it has no input for out of the recorded snapshot.
            for key in _MAPPED_ONLY_PARAMS:
                if key not in mapping:
                    aligned_params.pop(key, None)
            if req.negative_prompt.strip() and "negative_prompt" not in mapping:
                notes.append("该工作流没有负向提示词输入，负向提示词未使用")
            if profile:
                for field in ("width", "height", "seed"):
                    if field not in mapping:
                        aligned_params.pop(field, None)
            patched_graph = copy.deepcopy(base_graph)
            mapped = {**aligned_params, "prompt": req.prompt, "negative_prompt": req.negative_prompt}
            if "tracks" in mapping and req.tracks:
                width, height = aligned_params["width"], aligned_params["height"]
                mapped["tracks"] = json.dumps([[
                    {"x": round(p.x * (width - 1)), "y": round(p.y * (height - 1))} for p in path
                ] for path in req.tracks])
            apply_param_mapping(
                patched_graph,
                mapping,
                mapped,
            )
            patched_graph, _ = patch_comfyui_workflow(patched_graph, node_overrides=req.node_overrides)
        else:
            patched_graph, _ = patch_comfyui_workflow(
                base_graph,
                positive_prompt=req.prompt or None,
                negative_prompt=req.negative_prompt or None,
                seed=aligned_params.get("seed"),
                steps=aligned_params.get("steps"),
                width=aligned_params.get("width"),
                height=aligned_params.get("height"),
                frames=aligned_params.get("frames"),
                node_overrides=req.node_overrides,
                extra_inputs={
                    input_name: aligned_params.get(key) for key, input_name in _EMBEDDED_EXTRA_INPUTS.items()
                },
            )
        if aligned_params.get("loras"):
            patched_graph, _ = apply_loras_to_graph(patched_graph, aligned_params["loras"])

        notes.extend(compose_video(patched_graph, wf.slug, aligned_params, req.postprocess, req.segment_sec))
        snap_to_store = dict(aligned_params)
        if req.auto_precision:
            snap_to_store["auto_precision"] = True
            # Freeze both loader choices now, never rebuild a queued graph from an edited workflow.
            choices = {}
            for precision in ("int8", "bf16"):
                slug = wf.slug.rsplit('-', 1)[0] + '-' + precision
                meta = studio_profiles.catalog()[slug]
                choices[slug] = {"name": meta["name"], "loaders": {
                    key: node["inputs"] for key, node in meta["bundled_graph"].items()
                    if node["class_type"] in ("UNETLoader", "CLIPLoader")
                }}
            snap_to_store["_precision_choices"] = choices
        if profile:
            snap_to_store["_first_party"] = True
        snap_to_store["_alignment_notes"] = notes
        if mapping:
            # Media inputs are wired when the task is dispatched; remember which loaders they belong to.
            media_targets = {key: mapping[key] for key in MEDIA_PARAMS if key in mapping}
            snap_to_store["_mapped"] = True
            if media_targets:
                snap_to_store["_media_targets"] = media_targets
        if req.node_overrides:
            # Needed again when the runnable graph is only resolved at dispatch time.
            snap_to_store["node_overrides"] = dict(req.node_overrides)

        # Resolve target runtime if omitted (pick running ComfyUI runtime if available)
        runtime_id = req.runtime_id or None
        account_id = req.account_id or ""
        if runtime_id:
            rt = await db.get(RuntimeInstance, runtime_id, populate_existing=True)
            if rt is None or rt.service_type != "comfyui" or (account_id and rt.account_id != account_id):
                raise ValueError("目标 ComfyUI 实例不存在或与账户不匹配")
            if rt.status not in _ACTIVE_COMFY:
                raise ValueError("目标 ComfyUI 实例已结束，请重新选择实例")
            account_id = rt.account_id
        else:
            q = select(RuntimeInstance).where(
                RuntimeInstance.status.in_(_ACTIVE_COMFY),
                RuntimeInstance.service_type == "comfyui",
            )
            if account_id:
                q = q.where(RuntimeInstance.account_id == account_id)
            rt = (await db.execute(q.order_by((RuntimeInstance.status == "running").desc(), RuntimeInstance.created_at.desc()))).scalars().first()
            if rt:
                runtime_id = rt.id
                account_id = rt.account_id

        # Do not attach an unbound snapshot to a future stranger's GPU.
        if req.auto_dispatch and runtime_id:
            snap_to_store["_dispatch_when_ready"] = True
        title = req.title.strip() or (req.prompt.strip()[:42] if req.prompt.strip() else wf.name)
        task = StudioTask(
            project_id=proj.id if proj else None,
            account_id=account_id,
            runtime_id=runtime_id,
            workflow_slug=wf.slug,
            workflow_name=wf.name,
            title=title,
            status="queued",
            prompt=req.prompt,
            negative_prompt=req.negative_prompt,
            params_snapshot_json=json.dumps(snap_to_store, ensure_ascii=False),
            frozen_graph_json=json.dumps(patched_graph, ensure_ascii=False),
            progress_pct=0,
            stage_timings_json="{}",
        )
        db.add(task)
        await db.commit()
        await db.refresh(task)

        if req.auto_dispatch and (
            (runtime_id is not None and rt.status == 'running')
            or (not runtime_id and get_settings().colab_provider.strip().lower() == "mock")
        ):
            async with self.task_lock(task.id):
                task = await self._dispatch_locked(db, task.id, automatic=True, wait_seconds=5.0)
        return task

    async def dispatch_task(self, db: AsyncSession, task_id: str, *, background: bool = False) -> StudioTask:
        lock = self.task_lock(task_id)
        # A second click while a submission is in flight should observe its result, not retry a failure.
        automatic = background or lock.locked()
        async with lock:
            return await self._dispatch_locked(db, task_id, automatic=automatic, wait_seconds=0 if background else 5.0)

    async def _dispatch_locked(
        self, db: AsyncSession, task_id: str, *, automatic: bool, wait_seconds: float,
    ) -> StudioTask:
        task = await db.get(StudioTask, task_id, populate_existing=True)
        if task is None:
            raise KeyError(f"Studio task not found: {task_id}")
        if task.status != "queued" and (automatic or task.status != "failed"):
            return task
        snap = _safe_json_loads(task.params_snapshot_json, {})
        is_mock = comfyui_service._is_mock_mode()
        rt = await db.get(RuntimeInstance, task.runtime_id, populate_existing=True) if task.runtime_id else None
        if rt and task.account_id and task.account_id != rt.account_id:
            return await self._fail_task(db, task, "目标 ComfyUI 实例与账户不匹配，未提交任务。")
        if not automatic:
            # A manual retry can rebind a stopped runtime, but never cross the original account.
            if not task.runtime_id or (task.account_id and (not rt or rt.status not in _ACTIVE_COMFY)):
                q = select(RuntimeInstance).where(
                    RuntimeInstance.status == "running", RuntimeInstance.service_type == "comfyui"
                )
                if task.account_id:
                    q = q.where(RuntimeInstance.account_id == task.account_id)
                rt = await db.scalar(q.order_by(RuntimeInstance.started_at.desc()).limit(1))
            if rt and rt.status in _ACTIVE_COMFY:
                task.runtime_id, task.account_id = rt.id, rt.account_id
                snap["_dispatch_when_ready"] = True
                task.params_snapshot_json = json.dumps(snap, ensure_ascii=False)
                task.status, task.progress_pct = "queued", 0
                task.started_at = task.completed_at = None
                task.error_message = task.remote_prompt_id = ""
                task.stage_timings_json = "{}"
                await db.commit()
        if task.runtime_id and (not rt or rt.service_type != "comfyui" or rt.status not in _ACTIVE_COMFY):
            return await self._fail_task(db, task, "目标 ComfyUI 实例已结束或与账户不匹配，未提交任务。")
        if rt is None and not is_mock:
            task.error_message = "暂无运行中的 ComfyUI GPU 实例，任务已保留在快照队列中，开机后可点「派发执行」"
            await db.commit()
            return task
        if rt is not None:
            if rt.status != "running":
                return task
            # New submissions must not jump ahead of snapshots waiting for the GPU to start.
            earlier = await db.scalars(select(StudioTask.params_snapshot_json).where(
                StudioTask.runtime_id == rt.id, StudioTask.status == "queued", StudioTask.created_at < task.created_at,
            ))
            if any(_safe_json_loads(raw, {}).get("_dispatch_when_ready") for raw in earlier):
                return task

        # Serialize the claim itself in SQLite (including separate StudioService instances). Never
        # hold a write transaction over HTTP: after a crash, a running row is polled, not resubmitted.
        claim = update(StudioTask).where(StudioTask.id == task.id, StudioTask.status == task.status)
        if rt is not None:
            busy = select(StudioTask.id).where(StudioTask.runtime_id == rt.id, StudioTask.status == "running")
            claim = claim.where(~busy.exists())
        t0 = time.monotonic()
        claimed = await db.execute(claim.values(
            status="running", started_at=utcnow(), progress_pct=15, error_message="", remote_prompt_id="",
            completed_at=None, stage_timings_json="{}",
        ).execution_options(synchronize_session=False))
        await db.commit()
        await db.refresh(task)
        if not claimed.rowcount:
            return task
        frozen_graph = _safe_json_loads(task.frozen_graph_json, DEFAULT_MOCK_WORKFLOW_GRAPH)

        account_name = ""
        if task.account_id:
            acc = await db.get(ColabAccount, task.account_id)
            if acc:
                account_name = acc.name

        try:
            if rt is not None:
                if snap.get('_precision_choices'):
                    await self._choose_precision(rt, task, snap, frozen_graph, is_mock)
                    task.params_snapshot_json = json.dumps(snap, ensure_ascii=False)
                    task.frozen_graph_json = json.dumps(frozen_graph, ensure_ascii=False)
                if not is_mock:
                    dispatch_notes: List[str] = []
                    graph_before = json.dumps(frozen_graph, sort_keys=True)
                    if not graph_is_executable(frozen_graph):
                        # No embedded runnable graph: use the editor-format workflow imported into
                        # Studio, or this engine's workflow file saved on the ComfyUI machine.
                        frozen_graph, dispatch_notes = await self._resolve_runnable_graph(rt, task, snap)
                    if isinstance(snap, dict):
                        dispatch_notes += await self._attach_reference_media(db, rt, frozen_graph, snap)
                        dispatch_notes += await self._adapt_graph_to_runtime(rt, frozen_graph, snap)
                    if dispatch_notes or json.dumps(frozen_graph, sort_keys=True) != graph_before:
                        # The snapshot records exactly what was sent, and why.
                        task.frozen_graph_json = json.dumps(frozen_graph, ensure_ascii=False)
                        if isinstance(snap, dict):
                            snap["_alignment_notes"] = [*snap.get("_alignment_notes", []), *dispatch_notes]
                            task.params_snapshot_json = json.dumps(snap, ensure_ascii=False)
                        await db.commit()
                queued = await comfyui_service.queue_workflow(
                    db,
                    rt.id,
                    ComfyQueueWorkflowRequest(
                        workflow_name=f"{task.workflow_slug}.json",
                        workflow_json=frozen_graph,
                    ),
                )
                if not queued.prompt_id:
                    raise RuntimeError("ComfyUI 未返回任务 ID，请先核对执行历史，未自动重试。")
                task.remote_prompt_id = queued.prompt_id
                task.progress_pct = 75
                task.stage_timings_json = json.dumps({"dispatch_ms": round((time.monotonic() - t0) * 1000)})
                await db.commit()
                return await self._refresh_locked(db, task, wait_seconds=wait_seconds)

            # Offline mock studio preview synthesis so Gallery & OpenAI image API work even with GPU off!
            task.remote_prompt_id = f"mock-studio-{secrets.token_hex(5)}"
            db.add(await self._archive_mock_local_asset(db, task, snap, account_name))
            task.status = "completed"
            task.progress_pct = 100
            task.completed_at = utcnow()
            task.stage_timings_json = json.dumps({"total_ms": round((time.monotonic() - t0) * 1000), "mode": "mock"})
            await db.commit()
            return task
        except Exception as exc:
            # A preflight or upstream error does not invalidate the transaction. Rolling back there
            # would expire unrelated async ORM records used by batch submissions and the gateway.
            if not db.is_active:
                await db.rollback()
                await db.refresh(task)
            return await self._fail_task(db, task, str(exc))

    @staticmethod
    async def _fail_task(db: AsyncSession, task: StudioTask, message: str) -> StudioTask:
        task.status = "failed"
        task.error_message = message
        task.completed_at = utcnow()
        await db.commit()
        return task

    async def _choose_precision(self, rt, task, snap, graph, is_mock):
        config = _safe_json_loads(rt.params_json, {})
        variant = config.get('LTX25_VARIANT', '') if config.get('DOWNLOAD_LTX25') else ''
        choices = snap['_precision_choices']
        prepared = [slug for slug in config.get('_studio_workflows', []) if slug in choices]
        target = studio_profiles.precision_slug(task.workflow_slug, rt.gpu_type, config.get('_studio_vram_mb'), variant)
        if len(prepared) == 1:
            target = prepared[0]
        if not is_mock and not variant:
            try:
                info = await comfyui_service.get_object_info(rt)
            except Exception:
                info = {}
            def missing(slug):
                return studio_profiles.missing_models({
                    k: {"inputs": v, "class_type": graph[k]['class_type']}
                    for k, v in choices[slug]['loaders'].items()
                }, info)
            if missing(target):
                other = next(slug for slug in choices if slug != target)
                if not missing(other) and (other.endswith('int8') or rt.gpu_type in ('G4', 'H100')):
                    target = other
        if target not in choices:
            raise WorkflowBuildError('无法为此快照匹配精度')
        for key, inputs in choices[target]['loaders'].items():
            graph[key]['inputs'].update(inputs)
        task.workflow_slug, task.workflow_name = target, choices[target]['name']
        snap['_alignment_notes'].append(f'实际 GPU {rt.gpu_type}，自动选择 {target}')

    async def _resolve_runnable_graph(
        self,
        rt: RuntimeInstance,
        task: StudioTask,
        snap: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], List[str]]:
        """Build the graph actually sent to ComfyUI for a task whose workflow has no API graph."""
        notes: List[str] = []
        # Editor JSON is frozen too: a replacement while the GPU is pending must not change a job.
        source = _safe_json_loads(task.frozen_graph_json, {})

        if is_ui_workflow(source):
            raw = source
            notes.append("使用创作工坊中导入的编辑器格式工作流，派发时已自动转换为可执行格式")
        else:
            candidates = template_candidates(task.workflow_slug, snap)
            found = await comfyui_service.find_workflow(rt, candidates)
            if found is None:
                hint = (
                    f"或把该引擎的工作流以「{candidates[0]}」为文件名保存到这台 ComfyUI 的工作流目录"
                    if candidates
                    else "该工作流没有对应的官方模板"
                )
                raise RuntimeError(
                    f"工作流「{task.workflow_name}」没有可执行的节点图。请在创作工坊「工作流库」里点它的"
                    f"「导入节点图」，粘贴 ComfyUI 工作流 JSON（编辑器保存的或 API 格式均可），{hint}。"
                )
            raw, origin = found
            notes.append(f"使用{origin}")

        try:
            prompt, warnings = await comfyui_service.to_prompt_graph(rt, raw)
        except WorkflowConversionError as exc:
            raise RuntimeError(str(exc)) from exc
        notes.extend(warnings)
        if not graph_is_executable(prompt):
            raise RuntimeError(f"工作流「{task.workflow_name}」转换后仍没有节点连线，无法执行。")

        prompt, changes = patch_comfyui_workflow(
            prompt,
            positive_prompt=task.prompt or None,
            negative_prompt=task.negative_prompt or None,
            seed=snap.get("seed"),
            steps=snap.get("steps"),
            width=snap.get("width"),
            height=snap.get("height"),
            frames=snap.get("frames"),
            node_overrides=snap.get("node_overrides") or None,
        )
        if snap.get("steps") is not None and not any(".steps" in c or "steps)" in c for c in changes):
            notes.append("步数由工作流内部的开关/分段逻辑决定，未覆盖（需要时用 node_overrides 指定具体节点）")

        # LoRA slots only apply where the slot's node really exists in this graph.
        for lora in snap.get("loras") or []:
            node_id = str((lora or {}).get("node_id") or "")
            node = prompt.get(node_id)
            if node_id and isinstance(node, dict) and "lora_name" in (node.get("inputs") or {}):
                enabled = bool(lora.get("enabled", True))
                node["inputs"]["lora_name"] = str(lora["name"])
                node["inputs"]["strength_model"] = float(lora.get("strength_model", 1.0)) if enabled else 0.0
                if "strength_clip" in node["inputs"]:
                    node["inputs"]["strength_clip"] = float(lora.get("strength_clip", 1.0)) if enabled else 0.0

        return prompt, notes

    async def _upload_asset(self, db: AsyncSession, rt: RuntimeInstance, asset_id: str) -> Tuple[Optional[GalleryAsset], str]:
        """Upload one gallery asset into ComfyUI's input folder -> (asset, name loaders refer to)."""
        asset = await db.get(GalleryAsset, asset_id)
        if asset is None:
            return None, ""
        if asset.local_path and Path(asset.local_path).is_file():
            content = await asyncio.to_thread(Path(asset.local_path).read_bytes)
        elif asset.remote_url:
            content = await comfyui_service.download(asset.remote_url)
        else:
            return asset, ""
        return asset, await comfyui_service.upload_input_file(rt, f"{asset.id}_{asset.filename}", content)

    async def _wire_roles(
        self, db: AsyncSession, rt: RuntimeInstance, prompt: Dict[str, Any], snap: Dict[str, Any],
    ) -> List[str]:
        def compatible(asset: GalleryAsset, kind: str) -> bool:
            return asset.kind == kind or (kind == "image" and asset.kind == "gif")

        targets = snap['_media_targets']
        assigned = dict(snap.get('media') or {})
        # Old clients supply a single ordered list. Match by kind, preserving order within each kind.
        for asset_id in snap.get('reference_asset_ids', []):
            if asset_id in assigned.values():
                continue
            asset = await db.get(GalleryAsset, asset_id)
            if asset:
                for role, kind in MEDIA_KINDS.items():
                    if role in targets and role not in assigned and compatible(asset, kind):
                        assigned[role] = asset_id
                        break
        labels = {'image': '首帧 / 参考图', 'last_image': '尾帧 / 第二张图片', 'audio': '音频',
                  'source_video': '源视频', 'mask_video': '蒙版视频'}
        for role in targets:
            asset = await db.get(GalleryAsset, assigned[role]) if assigned.get(role) else None
            if not asset or not compatible(asset, MEDIA_KINDS[role]):
                raise WorkflowBuildError(f'需要{labels[role]}，请从图库选择对应类型的素材。')
            if not asset.remote_url and not (asset.local_path and Path(asset.local_path).is_file()):
                raise WorkflowBuildError(f'{labels[role]}文件不可读取，请重新上传。')
        uploaded, notes = {}, []
        for role, slots in targets.items():
            asset_id = assigned[role]
            if asset_id not in uploaded:
                _, uploaded[asset_id] = await self._upload_asset(db, rt, asset_id)
            if not uploaded[asset_id]:
                raise WorkflowBuildError(f'{labels[role]}文件不可读取，请重新上传。')
            for slot in slots:
                node, key = slot.split('.', 1)
                prompt[node]['inputs'][key] = uploaded[asset_id]
            notes.append(f'{labels[role]}已接入 {", ".join(slots)}')
        return notes

    async def _attach_reference_media(
        self,
        db: AsyncSession,
        rt: RuntimeInstance,
        prompt: Dict[str, Any],
        snap: Dict[str, Any],
    ) -> List[str]:
        """Upload the task's mask and reference images/videos to ComfyUI and point loaders at them."""
        if snap.get('_media_targets') and (snap.get('_first_party') or snap.get('media') or
                                           {'audio', 'mask_video'} & snap['_media_targets'].keys()):
            return await self._wire_roles(db, rt, prompt, snap)
        asset_ids = [str(a) for a in (snap.get("reference_asset_ids") or []) if a]
        mask_id = str(snap.get("mask_asset_id") or "")
        is_h3 = bool(h3_video_nodes(prompt))
        is_ltx_i2v = any(
            isinstance(n, dict) and n.get("class_type") == LTX_FIRST_FRAME_NODE for n in prompt.values()
        )
        if not asset_ids and not mask_id and not is_h3 and not is_ltx_i2v:
            return []

        def loaders(table: Dict[str, str]) -> List[Tuple[str, str]]:
            return [
                (node_id, table[node["class_type"]])
                for node_id, node in prompt.items()
                if isinstance(node, dict) and node.get("class_type") in table
            ]

        def is_mask_node(node_id: str) -> bool:
            node = prompt[node_id]
            title = str((node.get("_meta") or {}).get("title") or "").lower()
            return node.get("class_type") == "LoadImageMask" or "mask" in title or "蒙版" in title

        def mapped_first(slots: List[Tuple[str, str]], *params: str) -> List[Tuple[str, str]]:
            """Loaders the workflow's mapping names come first, in the mapping's order."""
            targets = snap.get("_media_targets") or {}
            wanted = [tuple(t.split(".", 1)) for param in params for t in targets.get(param, [])]
            ranked = [slot for target in wanted for slot in slots if slot == target]
            return ranked + [slot for slot in slots if slot not in ranked]

        image_slots = loaders(_IMAGE_LOADER_INPUTS)
        video_slots = mapped_first(loaders(_VIDEO_LOADER_INPUTS), "source_video")
        mask_slots = [slot for slot in image_slots if is_mask_node(slot[0])]
        image_slots = mapped_first([slot for slot in image_slots if slot not in mask_slots], "image", "last_image")
        notes: List[str] = []

        if mask_id:
            asset, uploaded = await self._upload_asset(db, rt, mask_id)
            if asset is None or not uploaded:
                notes.append("蒙版素材不存在或没有可读取的文件，已忽略")
            elif not mask_slots:
                notes.append("工作流里没有蒙版加载节点（LoadImageMask，或标题含 mask / 蒙版 的 LoadImage），蒙版未使用")
            else:
                node_id, input_name = mask_slots[0]
                prompt[node_id]["inputs"][input_name] = uploaded
                notes.append(f"蒙版已上传并接入节点 {node_id}")

        uploaded_media: List[Tuple[GalleryAsset, str]] = []
        for asset_id in asset_ids:
            asset, uploaded = await self._upload_asset(db, rt, asset_id)
            if asset is None:
                notes.append(f"参考素材 {asset_id} 不存在，已忽略")
            elif not uploaded:
                notes.append(f"参考素材「{asset.filename}」没有可读取的文件，已忽略")
            else:
                uploaded_media.append((asset, uploaded))

        if is_h3:
            # H3 graphs take an ordered set of reference images / keyframes and, for a continuation,
            # the previous clip: their loaders and guide nodes are built to match what was provided.
            images = [name for asset, name in uploaded_media if asset.kind in ("image", "gif")]
            videos = [name for asset, name in uploaded_media if asset.kind == "video"]
            return notes + wire_h3_media(
                prompt,
                images,
                videos[0] if videos else None,
                continue_frames=int(snap["guide_tail_frames"]) if snap.get("guide_tail_frames") else None,
            )

        if is_ltx_i2v:
            return notes + wire_ltx_first_frame(prompt, [name for asset, name in uploaded_media if asset.kind in ("image", "gif")])

        unused = 0
        for asset, uploaded in uploaded_media:
            slots = video_slots if asset.kind == "video" else [] if asset.kind in ("audio", "model") else image_slots
            if not slots:
                unused += 1
                continue
            node_id, input_name = slots.pop(0)
            prompt[node_id]["inputs"][input_name] = uploaded
            notes.append(f"参考素材「{asset.filename}」已上传并接入节点 {node_id}")
        if unused:
            notes.append(f"有 {unused} 个参考素材未使用：工作流里没有更多对应的加载节点")
        return notes

    async def _adapt_graph_to_runtime(
        self,
        rt: RuntimeInstance,
        prompt: Dict[str, Any],
        snap: Dict[str, Any],
    ) -> List[str]:
        """Last adjustments that depend on the target machine: frame interpolation, and inputs
        whose shape varies with the node versions installed there."""
        notes: List[str] = []
        is_h3 = bool(h3_video_nodes(prompt))
        if is_h3 and int(snap.get("rife_fps") or 0) in (48, 60):
            notes += apply_h3_frame_interpolation(prompt, int(snap["rife_fps"]))

        classes = {str(n.get("class_type")) for n in prompt.values() if isinstance(n, dict)}
        crf = int(snap["crf"]) if is_h3 and snap.get("crf") is not None and "SaveVideo" in classes else None
        mapped = bool(snap.get("_mapped"))
        if not (mapped or crf is not None or any(c.startswith("SeedVR2") for c in classes)):
            return notes
        try:
            object_info = await comfyui_service.get_object_info(rt)
        except Exception:
            return notes  # the node definitions are only needed for optional adjustments
        # A workflow shipped with its own graph names its node packs: say which are missing up front.
        notes += adapt_to_installed_nodes(prompt, object_info, crf=crf, check_missing=mapped)
        if snap.get('_first_party'):
            missing = studio_profiles.missing_models(prompt, object_info)
            if missing:
                raise WorkflowBuildError('当前工作站缺少模型，请按工作流准备：' + '、'.join(missing))
        return notes

    async def refresh_task(
        self,
        db: AsyncSession,
        task: StudioTask,
        wait_seconds: float = 0.0,
    ) -> StudioTask:
        """Collect the outputs of a dispatched task whose ComfyUI job outlived the dispatch call.

        ``dispatch_task`` only waits a few seconds; real image/video jobs take minutes, so without this
        the task would stay "running" forever and its artifacts would never reach the gallery.
        """
        if task.status != 'running':
            return task
        async with self.task_lock(task.id):
            current = await db.get(StudioTask, task.id, populate_existing=True)
            if current is None:  # deleted after the listing query
                return task
            return await self._refresh_locked(db, current, wait_seconds)

    async def _refresh_locked(self, db: AsyncSession, task: StudioTask, wait_seconds: float) -> StudioTask:
        if task.status != "running" or not task.runtime_id:
            return task
        rt = await db.get(RuntimeInstance, task.runtime_id, populate_existing=True)
        if (not rt or rt.status not in _ACTIVE_COMFY or rt.service_type != "comfyui"
                or (task.account_id and task.account_id != rt.account_id)):
            return await self._fail_task(db, task, "实例已结束，请核对 ComfyUI 历史；为避免重复扣费未自动重试。")
        elapsed = (utcnow() - (task.started_at or task.created_at)).total_seconds()
        if elapsed > _MAX_JOB_SECONDS or (not task.remote_prompt_id and elapsed > _UNCONFIRMED_SECONDS):
            return await self._fail_task(db, task, "任务超时或提交状态不明，请核对 ComfyUI 历史；未自动重试。")
        if not task.remote_prompt_id or rt.status != "running":
            return task
        timings = _safe_json_loads(task.stage_timings_json, {})
        try:
            res = await comfyui_service.get_job_result(
                db, rt.id, task.remote_prompt_id, wait_seconds=wait_seconds
            )
            # ComfyUI returns empty history both while rendering and when a prompt has vanished.
            # Do not let polling an orphaned job keep the machine alive until the six-hour limit.
            if (res.status == "queued" and elapsed >= _MISSING_JOB_SECONDS
                    and elapsed - timings.get("last_queue_check_sec", 0) >= 60):
                queue = await comfyui_service.get_queue_status(db, rt.id)
                timings["last_queue_check_sec"] = int(elapsed)
                if not queue.queue_running and not queue.queue_pending:
                    # It may have completed between /history and /queue.
                    res = await comfyui_service.get_job_result(db, rt.id, task.remote_prompt_id)
                    if res.status == "queued":
                        return await self._fail_task(db, task, "ComfyUI 队列与历史均未找到此任务，未自动重试。")
        except Exception:
            # Polls refresh runtime activity even if the endpoint is down. Bound that keepalive.
            since = timings.setdefault("unreachable_since_sec", int(elapsed))
            if elapsed - since >= _UNCONFIRMED_SECONDS:
                return await self._fail_task(db, task, "ComfyUI 长时间无法连接，请核对执行历史；未自动重试。")
            task.stage_timings_json = json.dumps(timings)
            await db.commit()
            return task
        timings.pop("unreachable_since_sec", None)
        # ComfyUI exposes device-wide memory, not model/process attribution. Sample only while
        # work is outstanding, independently of the history timeout and never on a mock GPU.
        if (res.status in ("queued", "running") and not comfyui_service._is_mock_mode()
                and elapsed - timings.get("last_memory_check_sec", 0) >= 20):
            timings["last_memory_check_sec"] = int(elapsed)
            try:
                stats = await asyncio.wait_for(comfyui_service.get_queue_status(db, rt.id), 5)
                total, free = stats.vram_total_mb, stats.vram_free_mb
                if total and free is not None and 0 <= free <= total:
                    timings["sampled_device_peak_mb"] = max(total - free, timings.get("sampled_device_peak_mb", 0))
            except Exception:
                pass  # Optional telemetry must not change the outcome of a render.
        if res.status == "not_found":
            return await self._fail_task(db, task, "ComfyUI 未找到此任务，未自动重试。")

        if res.status == "completed" and res.outputs:
            account_name = ""
            if task.account_id:
                acc = await db.get(ColabAccount, task.account_id)
                if acc:
                    account_name = acc.name
            snap = _safe_json_loads(task.params_snapshot_json, {})
            is_mock = comfyui_service._is_mock_mode()
            created = await self._archive_outputs_for_task(
                db, task, snap if isinstance(snap, dict) else {}, account_name, res.outputs, is_mock=is_mock
            )
            if not created:
                return await self._fail_task(db, task, "生成已结束但文件归档失败；请在关机前从 ComfyUI 下载。")
            # An independent API worker may have collected this prompt, canceled it, or started a
            # retry while files were streaming. Only the winning transaction publishes asset rows.
            won = await db.execute(update(StudioTask).where(
                StudioTask.id == task.id, StudioTask.status == "running",
                StudioTask.remote_prompt_id == task.remote_prompt_id,
            ).values(status="completed").execution_options(synchronize_session=False))
            if not won.rowcount:
                for asset in created:
                    if asset.local_path:
                        Path(asset.local_path).unlink(missing_ok=True)
                        if is_mock:
                            (_studio_media_dir() / f"{asset.id}.json").unlink(missing_ok=True)
                await db.refresh(task)
                await db.commit()
                return task
            db.add_all(created)
            task.status = "completed"
            task.progress_pct = 100
            task.completed_at = utcnow()
        elif res.status in ("error", "completed"):
            task.status = "failed"
            task.error_message = f"ComfyUI execution error: {res.messages}" if res.status == 'error' else '任务结束但未返回可归档的文件'
            task.completed_at = utcnow()
        else:
            if timings != _safe_json_loads(task.stage_timings_json, {}):
                task.stage_timings_json = json.dumps(timings)
                await db.commit()
            return task
        timings.pop("last_queue_check_sec", None)
        timings.pop("last_memory_check_sec", None)
        footprint = _safe_json_loads(rt.params_json, {}).get('_studio_model_bytes')
        if footprint:
            timings['station_model_bytes'] = footprint
        if task.started_at:
            elapsed = (task.completed_at - task.started_at).total_seconds()
            timings.update(total_ms=round(elapsed * 1000), gpu=rt.gpu_type,
                           mode='mock' if comfyui_service._is_mock_mode() else 'comfyui',
                           estimated_cu=round(elapsed * rt.cu_rate_per_hour / 3600, 5))
            if rt.allocated_at and rt.started_at:
                timings['startup_ms'] = round((rt.started_at - rt.allocated_at).total_seconds() * 1000)
        task.stage_timings_json = json.dumps(timings)
        await db.commit()
        await db.refresh(task)
        return task

    async def process_queue(self) -> None:
        """One pass of the durable queue. Never allocate a runtime, or retry an uncertain submission."""
        factory = get_session_factory()
        async with factory() as db:
            rows = await db.execute(select(StudioTask.runtime_id, StudioTask.id, StudioTask.status).where(
                StudioTask.runtime_id.is_not(None), StudioTask.status.in_(("queued", "running")),
            ).order_by((StudioTask.status == "running").desc(), StudioTask.created_at))
        by_runtime: dict[str, list[tuple[str, str]]] = {}
        for runtime_id, task_id, state in rows:
            by_runtime.setdefault(runtime_id, []).append((task_id, state))

        async def advance_runtime(items: list[tuple[str, str]]) -> None:
            busy = False
            for task_id, state in items:
                if busy and state == "queued":
                    break
                try:
                    async with factory() as db:
                        task = await db.get(StudioTask, task_id)
                        if not task:
                            continue
                        if task.status == "running":
                            current = await self.refresh_task(db, task)
                            busy = busy or current.status == "running"
                        elif task.status == "queued" and _safe_json_loads(
                            task.params_snapshot_json, {}
                        ).get("_dispatch_when_ready"):
                            current = await self.dispatch_task(db, task_id, background=True)
                            busy = current.status != "failed" or current.started_at is not None
                except Exception:
                    logging.getLogger(__name__).exception("Studio queue failed for task %s", task_id)
                    break

        # A slow upload or archive on one GPU must not delay polling all other accounts.
        await asyncio.gather(*(advance_runtime(items) for items in by_runtime.values()))

    async def run_queue(self) -> None:
        while True:
            await asyncio.sleep(5)
            try:
                await self.process_queue()
            except Exception:
                logging.getLogger(__name__).exception('Studio queue tick failed')

    async def wait_for_task(
        self,
        db: AsyncSession,
        task: StudioTask,
        timeout_seconds: float,
    ) -> StudioTask:
        """Block (up to ``timeout_seconds``) until a dispatched task reaches a terminal state."""
        deadline = time.monotonic() + max(0.0, timeout_seconds)
        while task.status in ("queued", "running"):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            if task.status == "queued":
                if not task.runtime_id or not _safe_json_loads(task.params_snapshot_json, {}).get("_dispatch_when_ready"):
                    break
                await db.refresh(task)
            else:
                task = await self.refresh_task(db, task, wait_seconds=min(remaining, 20.0))
            if task.status in ("queued", "running"):
                await asyncio.sleep(min(2.0, max(0.0, deadline - time.monotonic())))
        return task

    async def _archive_mock_local_asset(
        self,
        db: AsyncSession,
        task: StudioTask,
        snap: Dict[str, Any],
        account_name: str,
    ) -> GalleryAsset:
        wf = (
            await db.execute(select(StudioWorkflow).where(StudioWorkflow.slug == task.workflow_slug))
        ).scalar_one_or_none()
        kind = "video" if (wf and wf.category == "video") else "image"
        width = int(snap.get("width") or 1024)
        height = int(snap.get("height") or 768)
        seed = int(snap.get("seed") or 0)
        duration = float(snap["actual_duration_sec"]) if snap.get("actual_duration_sec") else None

        media_dir = _studio_media_dir()
        asset_id = secrets.token_hex(6)
        safe_slug = re.sub(r"[^A-Za-z0-9._-]", "_", task.workflow_slug)
        filename = f"{safe_slug}_{asset_id}.svg"
        content = _render_mock_svg_artifact(
            title=task.title,
            workflow_name=task.workflow_name,
            prompt=task.prompt,
            width=width,
            height=height,
            seed=seed,
            kind=kind,
        )
        file_path = media_dir / filename
        file_path.write_bytes(content)

        sidecar_path = media_dir / f"{asset_id}.json"
        sidecar_path.write_text(
            json.dumps(
                {
                    "id": asset_id,
                    "task_id": task.id,
                    "workflow_slug": task.workflow_slug,
                    "prompt": task.prompt,
                    "negative_prompt": task.negative_prompt,
                    "params": {k: v for k, v in snap.items() if not k.startswith("_")},
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        asset = GalleryAsset(
            id=asset_id,
            project_id=task.project_id,
            task_id=task.id,
            runtime_id=task.runtime_id or "",
            account_name=account_name or "offline-mock",
            workflow_slug=task.workflow_slug,
            workflow_name=task.workflow_name,
            kind=kind,
            filename=filename,
            local_path=str(file_path),
            remote_url="",
            mime_type="image/svg+xml",
            width=width,
            height=height,
            duration_sec=duration,
            file_size_bytes=len(content),
            prompt=task.prompt,
            negative_prompt=task.negative_prompt,
            params_json=json.dumps(
                {k: v for k, v in snap.items() if not k.startswith("_")}, ensure_ascii=False
            ),
            tags_json=wf.tags_json if wf else "[]",
        )
        return asset

    async def _archive_outputs_for_task(
        self,
        db: AsyncSession,
        task: StudioTask,
        snap: Dict[str, Any],
        account_name: str,
        outputs: List[Any],
        is_mock: bool = False,
    ) -> List[GalleryAsset]:
        if is_mock:
            asset = await self._archive_mock_local_asset(db, task, snap, account_name)
            if outputs:
                asset.remote_url = outputs[0].view_url
            return [asset]

        created: List[GalleryAsset] = []
        width, height = snap.get('width'), snap.get('height')
        duration = snap.get("actual_duration_sec")
        for out in outputs:
            mime = _media_type(out.filename, out.kind)
            asset = GalleryAsset(
                id=new_id(),
                project_id=task.project_id,
                task_id=task.id,
                runtime_id=task.runtime_id or "",
                account_name=account_name,
                workflow_slug=task.workflow_slug,
                workflow_name=task.workflow_name,
                kind=out.kind,
                filename=out.filename,
                local_path="",
                remote_url=out.view_url,
                mime_type=mime,
                width=width,
                height=height,
                duration_sec=duration,
                file_size_bytes=0,
                prompt=task.prompt,
                negative_prompt=task.negative_prompt,
                params_json=json.dumps(
                    {k: v for k, v in snap.items() if not k.startswith("_")}, ensure_ascii=False
                ),
                tags_json="[]",
            )
            # A container-local SSH port is unreachable from the browser and disappears on
            # shutdown. Keep these assets in Studio, not just a link to the ephemeral VM.
            if re.match(r"^http://127\.0\.0\.1:[0-9]+/view\?", out.view_url):
                suffix = Path(out.filename).suffix.lower()
                if not re.fullmatch(r"\.[a-z0-9]{1,8}", suffix):
                    suffix = ".bin"
                try:
                    dest = _studio_media_dir() / f"{asset.id}{suffix}"
                    asset.file_size_bytes = await comfyui_service.save_forwarded_video(out.view_url, dest)
                except Exception as exc:
                    snap.setdefault("_alignment_notes", []).append(
                        f"文件已生成，但本地归档失败（{type(exc).__name__}），请在关机前从 ComfyUI 下载。"
                    )
                    task.params_snapshot_json = json.dumps(snap, ensure_ascii=False)
                    continue  # A private loopback URL cannot stand in for an archived file.
                else:
                    asset.local_path = str(dest)
                    asset.remote_url = ""
            created.append(asset)
        return created

    async def save_uploaded_asset(
        self,
        db: AsyncSession,
        *,
        filename: str,
        content: bytes,
        content_type: str,
        project_id: Optional[str] = None,
        kind: str = "image",
        prompt: str = "",
    ) -> GalleryAsset:
        proj = await self.resolve_or_create_project(db, project_id=project_id)
        safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", Path(filename or "upload.png").name)
        asset_id = secrets.token_hex(6)
        stored_name = f"{asset_id}_{safe_name}"
        media_dir = _studio_media_dir()
        path = media_dir / stored_name
        path.write_bytes(content)

        inferred_kind = kind
        low = safe_name.lower()
        if low.endswith((".mp3", ".flac", ".ogg", ".opus", ".wav", ".m4a", ".aac")):
            inferred_kind = "audio"
        elif low.endswith((".mp4", ".webm", ".mov", ".mkv")):
            inferred_kind = "video"
        elif low.endswith(".gif"):
            inferred_kind = "gif"
        elif low.endswith(".glb"):
            inferred_kind = "model"
        if inferred_kind in ("video", "audio", "model", "gif"):
            content_type = _media_type(safe_name, inferred_kind)

        asset = GalleryAsset(
            id=asset_id,
            project_id=proj.id if proj else None,
            kind=inferred_kind,
            filename=safe_name,
            local_path=str(path),
            mime_type=content_type or "application/octet-stream",
            file_size_bytes=len(content),
            prompt=prompt,
            workflow_slug="upload",
            workflow_name="本地上传 / 蒙版素材",
            params_json="{}",
            tags_json=json.dumps([inferred_kind]),
        )
        db.add(asset)
        await db.commit()
        await db.refresh(asset)
        return asset

    async def build_gallery_zip(
        self,
        db: AsyncSession,
        asset_ids: List[str],
        include_metadata_json: bool = True,
    ) -> bytes:
        assets = (
            await db.execute(select(GalleryAsset).where(GalleryAsset.id.in_(asset_ids)))
        ).scalars().all()
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for asset in assets:
                if asset.local_path and Path(asset.local_path).is_file():
                    zf.write(asset.local_path, arcname=f"{asset.id}_{asset.filename}")
                if include_metadata_json:
                    meta = {
                        "id": asset.id,
                        "filename": asset.filename,
                        "kind": asset.kind,
                        "workflow_slug": asset.workflow_slug,
                        "workflow_name": asset.workflow_name,
                        "account_name": asset.account_name,
                        "prompt": asset.prompt,
                        "negative_prompt": asset.negative_prompt,
                        "params": _safe_json_loads(asset.params_json, {}),
                        "remote_url": asset.remote_url,
                        "created_at": asset.created_at.isoformat() if asset.created_at else None,
                    }
                    zf.writestr(
                        f"{asset.id}.json",
                        json.dumps(meta, ensure_ascii=False, indent=2),
                    )
        return buf.getvalue()

    def read_asset_b64(self, asset: GalleryAsset) -> str:
        if asset.local_path and Path(asset.local_path).is_file():
            return base64.b64encode(Path(asset.local_path).read_bytes()).decode("ascii")
        return ""


studio_service = StudioService()
