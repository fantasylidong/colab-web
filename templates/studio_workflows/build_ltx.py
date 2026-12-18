"""Regenerate only the LTX Studio extensions, offline, from our two-stage T2V/I2V records.

Node contracts and conditioning references (not fetched or executed by this script):
- Comfy-Org/workflow_templates@9c8a4c6 templates/video_ltx2_5_flf2v.json
- Lightricks/ComfyUI-LTXVideo@ced6bad example_workflows/2.5, iclora.py,
  sparse_tracks.py, audio_only.py, pyramid_blending.py
- ComfyUI core nodes and KJNodes ImagePadForOutpaintTargetSize.

Run from any directory: python3 -I templates/studio_workflows/build_ltx.py
The generated files contain ordinary API graphs. No generator runs in the server.
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ADAPTERS = {
    "motion-track": ("Motion-Track-Control", "motion-track-control-ref0.5"),
    "ingredients": ("Ingredients", "ingredients-0.9"),
    "union-control": ("Union-Control", "union-control-ref0.5"),
    "inpaint": ("In-Outpainting", "in-outpainting-0.9"),
    "outpaint": ("In-Outpainting", "in-outpainting-0.9"),
}
MODES = {
    "t2v-single": ("单阶段文生视频", "8 步直接生成目标分辨率，适合快速预演。"),
    "i2v-single": ("单阶段图生视频", "一张首帧参考图，8 步直接生成目标分辨率。"),
    "flf2v": ("首尾帧视频", "按顺序选择首帧、尾帧；两端各以 0.7 强度引导，单阶段 8 步。"),
    "a2v": ("音频驱动视频", "8+3 步，选一段音频，按帧数裁剪；两阶段冻结音频并复用原声。"),
    "ai2v": ("音频 + 首帧驱动视频", "8+3 步，选音频与首帧图，按帧数裁剪并冻结音频，复用原声。"),
    "t2a": ("文生音频", "8 步纯音频，按帧数 ÷ 24 确定时长，导出 MP3。"),
    "motion-track": ("运动轨迹", "在首帧上绘制控制点，按视频帧数插值。首帧缩放至输出尺寸，单阶段 8 步。"),
    "ingredients": ("参考拼图", "一张包含角色、道具或布景的拼图，提示词中按位置描述各元素。单阶段 8 步。"),
    "union-control": ("Union 边缘控制", "从视频中提取 Canny 边缘，单阶段 8 步重新生成画面和声音。"),
    "inpaint": ("视频局部重绘", "原片 + 同时长、同帧率的黑白蒙版视频，白色区域重绘。8+2 步，保留原声。"),
    "outpaint": ("视频扩画", "选择比原片大的画布或不同宽高比，居中填充外围。8+2 步，保留原声，另需 KJNodes。"),
}
VIDEO_INPUTS = {"inpaint", "outpaint", "union-control"}


def node(kind, **inputs):
    return {"class_type": kind, "inputs": inputs}


def link(idx, port=0):
    return [str(idx), port]


def math_node(expression, *params):
    values = {f"values.{key}": val for key, val in zip("abc", params)}
    return node("ComfyMathExpression", expression=expression, **values)


def scaled(image, crop="disabled"):
    return node("ImageScale", image=image, upscale_method="lanczos", crop=crop, width=link(10), height=link(11))


def single_stage(g, mapping):
    g["10"]["inputs"]["value"] = 960
    g["11"]["inputs"]["value"] = 544
    g["14"]["inputs"].update(width=link(10), height=link(11))
    g["37"]["inputs"]["samples"] = link(26)
    g["38"]["inputs"]["samples"] = link(26, 1)
    mapping["sampler"] = "23.sampler_name"


def guide_sampling(g, last_guide):
    # Every guide returns updated positive, negative and extended video latents.
    # Strip only the extra video tokens after separating the audio again.
    g["20"]["inputs"]["video_latent"] = link(last_guide, 2)
    g["22"]["inputs"].update(positive=link(last_guide), negative=link(last_guide, 1))
    g["49"] = node("LTXVCropGuides", positive=link(last_guide), negative=link(last_guide, 1), latent=link(26))
    g["37"]["inputs"]["samples"] = link(49, 2)


def bookends(g, mapping):
    g["16"] = node("LoadImage", image="first.png")
    g["41"] = node("LoadImage", image="last.png")
    g["17"], g["42"] = scaled(link(16), "center"), scaled(link(41), "center")
    g["18"] = node("LTXVPreprocess", image=link(17), img_compression=18)
    g["43"] = node("LTXVPreprocess", image=link(42), img_compression=18)
    for guide, prev, latent, image, index in [(44, 8, link(14), 18, 0), (45, 44, link(44, 2), 43, -1)]:
        g[str(guide)] = node("LTXVAddGuide", positive=link(prev), negative=link(prev, 1), latent=latent,
                             image=link(image), vae=link(3), frame_idx=index, strength=0.7)
    g["26"]["inputs"]["av_latent"] = link(25, 1)
    guide_sampling(g, 45)
    mapping.update(image="16.image", last_image="41.image")


def audio_only(g, mapping):
    g["14"] = node("LTXVAudioOnlyEmptyVideoLatent")
    g["41"] = node("LTXVAudioOnlyModel", model=link(1))
    g["22"] = node("CFGGuider", model=link(41), positive=link(8), negative=link(8, 1), cfg=1.0)
    g["40"] = node("SaveAudioAdvanced", audio=link(38), filename_prefix="audio/Studio_LTX25_t2a",
                   format="mp3", **{"format.quality": "320k"})
    mapping.pop("width")
    mapping.pop("height")
    mapping["frames"] = "15.frames_number"


def freeze_audio(g, waveform):
    g["54"] = node("LTXVAudioVAEEncode", audio=waveform, audio_vae=link(4))
    g["55"] = node("SolidMask", value=0.0, width=1024, height=1024)
    g["56"] = node("SetLatentNoiseMask", samples=link(54), mask=link(55))
    # Reuse the frozen original rather than a partially denoised audio output.
    for concat in ("20", "30"):
        g[concat]["inputs"]["audio_latent"] = link(56)
    g["39"]["inputs"]["audio"] = waveform


def audio_driven(g, mapping):
    g["41"] = node("LoadAudio", audio="soundtrack.wav")
    g["42"] = node("PrimitiveInt", value=121)
    g["43"] = math_node("a / 24", link(42))
    g["44"] = node("TrimAudioDuration", audio=link(41), start_index=0.0, duration=link(43))
    g["14"]["inputs"]["length"] = link(42)
    g["34"]["inputs"]["sigmas"] = "0.909375, 0.725, 0.421875, 0.0"
    freeze_audio(g, link(44))
    mapping.update(audio="41.audio", start_sec="44.start_index", frames="42.value")


def source_video(g, mapping, mask):
    # Slice before demuxing to bound frame memory. Clip to a common 8k+1
    # prefix even if the encoder dropped a frame from one of the two inputs.
    sources = [(60, "source_video")]
    if mask:
        sources.append((70, "mask_video"))
    for idx, role in sources:
        g[str(idx)] = node("LoadVideo", file=role + ".mp4")
        g[str(idx + 1)] = node("Video Slice", video=link(idx), start_time=0.0, duration=5.05, strict_duration=False)
        g[str(idx + 2)] = node("GetVideoComponents", video=link(idx + 1))
        g[str(idx + 3)] = node("GetImageSize", image=link(idx + 2))
        g[str(idx + 4)] = node("ImageFromBatch", image=link(idx + 2), batch_index=0, length=link(65, 1))
        mapping[role] = f"{idx}.file"
        mapping.setdefault("start_sec", []).append(f"{idx + 1}.start_time")
        mapping.setdefault("duration_sec", []).append(f"{idx + 1}.duration")
    length = "min(a,b)" if mask else "a"
    counts = [link(63, 2), link(73, 2)] if mask else [link(63, 2)]
    g["65"] = math_node(f"1 + 8 * floor(({length} - 1) / 8)", *counts)
    g["14"]["inputs"]["length"] = link(65, 1)
    g["8"]["inputs"]["frame_rate"] = link(62, 2)
    g["39"]["inputs"]["fps"] = link(62, 2)
    mapping.pop("frames")


def ic_guide(g, mode, image, latent):
    repo, filename = ADAPTERS[mode]
    filename = f"ltx-2.3-22b-ic-lora-{filename}.safetensors"
    g["46"] = node("LTXICLoRALoaderModelOnly", model=link(1), lora_name=filename, strength_model=1.0)
    g["22"]["inputs"]["model"] = link(46)
    g["32"]["inputs"]["model"] = link(46)
    advanced = mode in ("inpaint", "outpaint")
    g["47"] = node("LTXAddVideoICLoRAGuideAdvanced" if advanced else "LTXAddVideoICLoRAGuide",
                   positive=link(8), negative=link(8, 1), latent=latent, image=image, vae=link(3),
                   frame_idx=0, strength=1.0, latent_downscale_factor=1.0 if advanced else link(46, 1),
                   crop="disabled", use_tiled_encode=False, tile_size=256, tile_overlap=64)
    if advanced:
        g["47"]["inputs"]["attention_strength"] = 1.0
    guide_sampling(g, 47)
    url = f"https://huggingface.co/Lightricks/LTX-2.3-22b-IC-LoRA-{repo}/resolve/main/{filename}"
    return {"loras/" + filename: url}


def control(g, mapping, mode):
    # Half-grid adapters need output dimensions divisible by 2 x 32.
    g["11"]["inputs"]["value"] = 512
    latent = link(14)
    if mode == "union-control":
        source_video(g, mapping, mask=False)
        g["15"]["inputs"].update(frames_number=link(65, 1), frame_rate=link(62, 2))
        g["17"] = scaled(link(64), "center")
        g["45"] = node("Canny", image=link(17), low_threshold=0.36, high_threshold=0.78)
    else:
        g["16"] = node("LoadImage", image="reference.png")
        g["17"] = scaled(link(16))
        mapping["image"] = "16.image"
        if mode == "motion-track":
            g["19"] = node("LTXVImgToVideoInplace", vae=link(3), image=link(17), latent=link(14),
                           strength=0.7, bypass=False)
            latent = link(19)
            g["44"] = node("LTXVSparseTrackEditor", image=link(17), points_store="[]", coordinates="[]",
                           points_to_sample=121)
            g["45"] = node("LTXVDrawTracks", tracks=link(44), width=link(10), height=link(11))
            mapping["tracks"] = "44.points_store"
            mapping["frames"].append("44.points_to_sample")
        else:
            g["45"] = node("RepeatImageBatch", image=link(17), amount=121)
            mapping["frames"].append("45.amount")
    return ic_guide(g, mode, link(45), latent)


def paint(g, mapping, mode):
    source_video(g, mapping, mask=mode == "inpaint")
    if mode == "inpaint":
        g["75"] = scaled(link(64), "center")
        g["76"] = scaled(link(74), "center")
        g["77"] = node("ImageToMask", image=link(76), channel="red")
        g["78"] = node("LTXVDilateVideoMask", mask=link(77), spatial_radius=16, temporal_radius=0)
        full_mask = link(78)
    else:
        g["10"]["inputs"]["value"], g["11"]["inputs"]["value"] = 1344, 960
        g["75"] = node("ImagePadForOutpaintTargetSize", image=link(64), target_width=link(10), target_height=link(11),
                       feathering=0, upscale_method="lanczos")
        full_mask = link(75, 1)
    g["79"] = node("ResizeImageMaskNode", input=full_mask, resize_type="scale by multiplier",
                   scale_method="area", **{"resize_type.multiplier": 0.5})
    g["80"] = node("ImageScaleBy", image=link(75), upscale_method="lanczos", scale_by=0.5)
    g["81"] = node("LTXVInpaintPreprocess", images=link(80), mask=link(79))
    downloads = ic_guide(g, mode, link(81), link(14))
    # No spatial upscaler needed: blend at half size, scale the pixels and
    # re-encode. The second sampler sees conditioning with the guide removed.
    g["26"]["inputs"]["av_latent"] = link(25, 1)
    g["82"] = node("LTXVLaplacianPyramidBlend", image_a=link(37), image_b=link(80), mask=link(79),
                   trim_to_shortest=True, mask_low_res_dilation=5)
    g["83"] = node("ImageScaleBy", image=link(82), upscale_method="lanczos", scale_by=2.0)
    g["84"] = node("VAEEncodeTiled", pixels=link(83), vae=link(3), tile_size=512, overlap=64,
                   temporal_size=64, temporal_overlap=16)
    g["30"]["inputs"]["video_latent"] = link(84)
    g["32"]["inputs"].update(positive=link(49), negative=link(49, 1))
    g["33"]["inputs"]["sampler_name"] = "euler"
    g["34"]["inputs"]["sigmas"] = "0.7250, 0.4219, 0.0"
    g["85"] = node("VAEDecodeTiled", **{**g["37"]["inputs"], "samples": link(36)})
    g["86"] = node("LTXVLaplacianPyramidBlend", image_a=link(85), image_b=link(75), mask=full_mask,
                   trim_to_shortest=True, mask_low_res_dilation=6)
    g["39"]["inputs"]["images"] = link(86)
    mapping["sampler"] = "23.sampler_name"
    # Source may be silent. Make the silence the first operand so AudioMerge
    # trims/pads the source soundtrack to the actual aligned video duration.
    g["87"] = math_node("a / b", link(65, 1), link(62, 2))
    g["88"] = node("EmptyAudio", duration=link(87), sample_rate=48000, channels=2)
    g["89"] = node("AudioMerge", audio1=link(88), audio2=link(62, 1), merge_method="add")
    freeze_audio(g, link(89))
    return downloads


def reachable(graph, output="40"):
    used = set()
    pending = [output]
    while pending:
        key = pending.pop()
        if key not in used:
            used.add(key)
            pending.extend(v[0] for v in graph[key]["inputs"].values() if isinstance(v, list))
    return {key: {"class_type": graph[key]["class_type"], "inputs": graph[key]["inputs"]}
            for key in sorted(used, key=int)}


def build(mode, precision):
    base = "i2v" if mode in ("i2v-single", "ai2v") else "t2v"
    template = json.loads((HERE / f"ltx25-{base}-distilled-{precision}.json").read_text(encoding="utf-8"))
    g, mapping = template["workflow"], template["mapping"]
    title, notes = MODES[mode]
    g["40"]["inputs"]["filename_prefix"] = "video/Studio_LTX25_" + mode
    downloads = {}
    if mode in ("a2v", "ai2v"):
        audio_driven(g, mapping)
    elif mode in ("inpaint", "outpaint"):
        downloads = paint(g, mapping, mode)
    else:
        single_stage(g, mapping)
        if mode == "flf2v":
            bookends(g, mapping)
        elif mode == "t2a":
            audio_only(g, mapping)
        elif mode in ADAPTERS:
            downloads = control(g, mapping, mode)
    tags = ["LTX-2.5", title, precision.upper()]
    if mode in VIDEO_INPUTS:
        notes += "沿用原片帧率，截取片段向下对齐至 8k+1 帧。"
    elif mode != "t2a":
        notes += "24 fps，帧数为 8k+1。"
    if mode in ADAPTERS or mode == "t2a":
        notes += "需要 ComfyUI-LTXVideo 插件。"
    if downloads:
        notes += "使用 Lightricks 2.5 示例指定的 2.3 IC-LoRA。"
        tags.append("IC-LoRA")
    record = {
        "id": f"ltx25-{mode}-{precision}", "name": f"LTX-2.5 [{precision.upper()}] {title}",
        "source": "colab-web", "engine_family": "ltx25", "category": "audio" if mode == "t2a" else "video",
        "tags": tags, "import_notes": notes, "mapping": mapping, "workflow": reachable(g),
    }
    if downloads:
        record["downloads"] = downloads
    return record


def render(record):
    # Keep one API node per line. Links and inputs stay adjacent for review.
    record = dict(record)
    graph = record.pop("workflow")
    lines = [json.dumps(record, ensure_ascii=False, indent=2)[:-2] + ',', '  "workflow": {']
    lines.append(",\n".join(f'    "{key}": {json.dumps(val, ensure_ascii=False)}' for key, val in graph.items()))
    return "\n".join([*lines, "  }", "}", ""])


if __name__ == "__main__":
    for mode in MODES:
        for precision in ("bf16", "int8"):
            record = build(mode, precision)
            path = HERE / (record["id"] + ".json")
            if path.exists() and json.loads(path.read_text(encoding="utf-8")).get("source") != "colab-web":
                raise ValueError(f"Not a first-party workflow: {path.name}")
            path.write_text(render(record), encoding="utf-8")
