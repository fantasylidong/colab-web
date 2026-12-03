from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import FileResponse
from sqlalchemy.ext.asyncio import AsyncSession

from ..db import get_db
from ..deps import get_current_admin
from ..models import AdminUser, SpeechClip
from ..schemas import SpeechClipResponse
from ..services import speech_service

router = APIRouter(prefix="/api/speech", tags=["speech"])


async def _load_clip(db: AsyncSession, clip_id: str) -> SpeechClip:
    clip = await db.get(SpeechClip, clip_id)
    if clip is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Speech clip not found")
    return clip


@router.get("/clips", response_model=List[SpeechClipResponse])
async def list_speech_clips(
    limit: int = Query(default=50, ge=1, le=speech_service.MAX_SAVED_CLIPS),
    _admin: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> List[SpeechClipResponse]:
    """Saved speech clips, newest first."""
    return await speech_service.list_clips(db, limit)


@router.get("/clips/{clip_id}/audio")
async def get_speech_clip_audio(
    clip_id: str,
    download: bool = Query(default=False),
    _admin: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> FileResponse:
    """The audio file. Accepts the admin token as ``?token=`` so an <audio> element can load it."""
    clip = await _load_clip(db, clip_id)
    if not clip.file_path or not Path(clip.file_path).is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Audio file is missing")
    stamp = clip.created_at.strftime("%Y%m%d-%H%M%S") if clip.created_at else clip.id
    return FileResponse(
        path=clip.file_path,
        media_type=clip.mime_type,
        filename=f"speech-{stamp}.{clip.extension}",
        content_disposition_type="attachment" if download else "inline",
    )


@router.delete("/clips/{clip_id}")
async def delete_speech_clip(
    clip_id: str,
    _admin: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    clip = await _load_clip(db, clip_id)
    await speech_service.delete_clip(db, clip)
    return {"deleted": True, "id": clip_id}
