"""Small, local-only edits of gallery videos. Never resolve URLs or run a shell."""
from __future__ import annotations

import asyncio
import json
import math
import secrets
import shutil
import tempfile
from fractions import Fraction
from pathlib import Path

from sqlalchemy.ext.asyncio import AsyncSession

from ..config import get_settings
from ..models import GalleryAsset
from ..schemas import GalleryEditRequest
from .studio_service import studio_service


class ClipError(ValueError):
    pass


# Keep a single CPU encoder per controller. Restrict both demuxer and protocol: an uploaded
# playlist must never cause a fetch from the network or other controller files.
_encoder = asyncio.Semaphore(1)


async def _run(*args: str, timeout: float) -> bytes:
    proc = await asyncio.create_subprocess_exec(
        *args, stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        out, _ = await asyncio.wait_for(proc.communicate(), timeout)
    except BaseException as exc:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()
        if isinstance(exc, asyncio.TimeoutError):
            raise ClipError('剪辑超时，请缩短片段') from exc
        raise
    if proc.returncode:
        raise ClipError('无法读取或编码视频，请检查素材格式和 FFmpeg 的 H.264 支持')
    return out


async def _probe(path: Path) -> tuple[list[str], int, int, float, float, bool]:
    demuxer = {'.mp4': 'mov', '.mov': 'mov', '.webm': 'matroska', '.mkv': 'matroska'}.get(path.suffix.lower())
    if not demuxer:
        raise ClipError('仅支持本地 MP4、MOV、WebM 或 MKV 视频')
    source = ['-protocol_whitelist', 'file', '-f', demuxer, '-i', str(path)]
    raw = await _run('ffprobe', '-v', 'error', '-of', 'json', '-show_entries',
                     'format=duration:stream=codec_type,width,height,avg_frame_rate', *source, timeout=15)
    try:
        info = json.loads(raw)
        streams = info['streams']
        v = next(s for s in streams if s['codec_type'] == 'video')
        duration = float(info['format']['duration'])
        fps = float(Fraction(v['avg_frame_rate']))
        w, h = int(v['width']), int(v['height'])
        if not math.isfinite(duration) or not 0 < fps <= 240 or not 0 < w * h <= 4096 * 4096:
            raise ValueError()
        return source, w, h, fps, duration, any(s['codec_type'] == 'audio' for s in streams)
    except (KeyError, TypeError, ValueError, StopIteration, ZeroDivisionError, OverflowError) as exc:
        raise ClipError('视频尺寸、帧率或时长无效') from exc


async def edit_clips(db: AsyncSession, request: GalleryEditRequest) -> GalleryAsset:
    if not shutil.which('ffmpeg') or not shutil.which('ffprobe'):
        raise ClipError('控制端缺少 FFmpeg 或 ffprobe，无法离线剪辑')
    root = (get_settings().data_dir / 'studio' / 'media').resolve()
    paths = []
    for clip in request.clips:
        asset = await db.get(GalleryAsset, clip.asset_id)
        if not asset or asset.kind != 'video' or not asset.local_path:
            raise ClipError('只能剪辑已保存到本机的图库视频')
        path = Path(asset.local_path).resolve()
        if path.parent != root or not path.is_file():
            raise ClipError('图库视频文件不存在')
        paths.append(path)
    project = await studio_service.resolve_or_create_project(db, project_id=request.project_id)
    if _encoder.locked():
        raise ClipError('已有本地剪辑正在处理，请稍后重试')
    async with _encoder:
        cmd = ['ffmpeg', '-v', 'error', '-nostdin', '-filter_complex_threads', '2']
        filters = []
        total = 0.0
        speed = request.speed
        for i, (clip, path) in enumerate(zip(request.clips, paths)):
            source, w, h, rate, length, audio = await _probe(path)
            seconds = min(clip.duration_sec or length, length - clip.start_sec)
            total += seconds / speed
            if seconds < 0.05 or total > 600:
                raise ClipError('请检查起点与时长，每段至少 0.05 秒，导出不超过 10 分钟')
            if not i:
                scale = min(1.0, 1920 / max(w, h))
                width, height = max(2, int(w * scale / 2) * 2), max(2, int(h * scale / 2) * 2)
                fps = min(60.0, rate)
            cmd.extend(['-threads', '2', '-ss', str(clip.start_sec), '-t', str(seconds), *source])
            filters.append(f'[{i}:v:0]setpts=(PTS-STARTPTS)/{speed},fps={fps},'
                           f'scale={width}:{height}:force_original_aspect_ratio=decrease,'
                           f'pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1,format=yuv420p[v{i}]')
            sound = (f'[{i}:a:0]asetpts=PTS-STARTPTS,aresample=48000,aformat=channel_layouts=stereo,'
                     f'atempo={speed},apad' if audio else 'anullsrc=r=48000:cl=stereo')
            filters.append(f'{sound},atrim=duration={seconds / speed}[a{i}]')
        filters.append(''.join(f'[v{i}][a{i}]' for i in range(len(paths))) + f'concat=n={len(paths)}:v=1:a=1[v][a]')
        key = secrets.token_hex(6)
        dest = root / f'edit-{key}.mp4'
        with tempfile.TemporaryDirectory(dir=root) as folder:
            temp = Path(folder) / 'render.mp4'
            await _run(*cmd, '-filter_complex', ';'.join(filters), '-map', '[v]', '-map', '[a]',
                       '-map_metadata', '-1', '-map_chapters', '-1', '-threads', '2', '-c:v', 'libx264',
                       '-preset', 'veryfast', '-crf', '18', '-c:a', 'aac', '-movflags', '+faststart', str(temp), timeout=300)
            _, _, _, _, duration, _ = await _probe(temp)
            result = GalleryAsset(
                id=key, filename=dest.name, local_path=str(dest), mime_type='video/mp4', kind='video',
                workflow_name='本地剪辑', width=width, height=height, duration_sec=duration,
                project_id=project.id if project else None, file_size_bytes=temp.stat().st_size,
                params_json=request.model_dump_json(), tags_json='["video", "edit"]',
            )
            temp.rename(dest)
            try:
                db.add(result)
                await db.commit()
            except BaseException:
                dest.unlink(missing_ok=True)
                raise
            await db.refresh(result)
            return result
