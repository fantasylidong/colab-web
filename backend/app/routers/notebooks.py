from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ..db import get_db
from ..deps import get_current_admin
from ..models import AdminUser, NotebookPreset
from ..schemas import NotebookInfo, PresetCreateRequest, PresetResponse
from ..security import encrypt_secret
from ..services.notebook_engine import notebook_engine

router = APIRouter(prefix="/api", tags=["notebooks"])

MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB


def _preset_to_response(preset: NotebookPreset) -> PresetResponse:
    try:
        params = json.loads(preset.params_json or "{}")
        if not isinstance(params, dict):
            params = {}
    except Exception:
        params = {}
    return PresetResponse(
        id=preset.id,
        name=preset.name,
        notebook_id=preset.notebook_id,
        gpu_type=preset.gpu_type,
        high_mem=preset.high_mem,
        mount_drive=preset.mount_drive,
        subdomain=preset.subdomain,
        idle_timeout_minutes=preset.idle_timeout_minutes,
        params=params,
        has_env_secrets=bool(preset.env_secrets_encrypted),
        description=preset.description,
        created_at=preset.created_at,
    )


@router.get("/notebooks", response_model=List[NotebookInfo])
async def list_notebooks(
    _: AdminUser = Depends(get_current_admin),
) -> List[NotebookInfo]:
    return notebook_engine.list_notebooks()


@router.post("/notebooks/upload", response_model=NotebookInfo)
async def upload_notebook(
    file: UploadFile = File(...),
    _: AdminUser = Depends(get_current_admin),
) -> NotebookInfo:
    content = await file.read()
    if not content:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded notebook file is empty")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Uploaded notebook exceeds 50MB limit",
        )
    try:
        return notebook_engine.save_uploaded_notebook(file.filename or "uploaded.ipynb", content)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.get("/notebooks/{notebook_id}", response_model=NotebookInfo)
async def get_notebook(
    notebook_id: str,
    _: AdminUser = Depends(get_current_admin),
) -> NotebookInfo:
    try:
        return notebook_engine.get_notebook(notebook_id)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get("/presets", response_model=List[PresetResponse])
async def list_presets(
    notebook_id: Optional[str] = Query(default=None),
    _: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> List[PresetResponse]:
    stmt = select(NotebookPreset).order_by(NotebookPreset.created_at.desc())
    if notebook_id:
        stmt = stmt.where(NotebookPreset.notebook_id == notebook_id)
    res = await db.execute(stmt)
    return [_preset_to_response(p) for p in res.scalars().all()]


@router.post("/presets", response_model=PresetResponse)
async def create_preset(
    req: PresetCreateRequest,
    _: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> PresetResponse:
    name = req.name.strip()
    dup = await db.execute(select(NotebookPreset).where(NotebookPreset.name == name))
    if dup.scalar_one_or_none() is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Preset name '{name}' already exists",
        )

    try:
        nb_info = notebook_engine.get_notebook(req.notebook_id)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    env_encrypted = encrypt_secret(json.dumps(req.env_secrets)) if req.env_secrets else ""
    preset = NotebookPreset(
        name=name,
        notebook_id=nb_info.id,
        gpu_type=req.gpu_type.strip().upper() or nb_info.default_gpu,
        high_mem=req.high_mem,
        mount_drive=req.mount_drive,
        subdomain=req.subdomain.strip().lower(),
        idle_timeout_minutes=req.idle_timeout_minutes,
        params_json=json.dumps(req.params, ensure_ascii=False),
        env_secrets_encrypted=env_encrypted,
        description=req.description,
    )
    db.add(preset)
    await db.commit()
    await db.refresh(preset)
    return _preset_to_response(preset)


@router.delete("/presets/{preset_id}")
async def delete_preset(
    preset_id: str,
    _: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    res = await db.execute(select(NotebookPreset).where(NotebookPreset.id == preset_id))
    preset = res.scalar_one_or_none()
    if preset is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Preset not found")

    await db.delete(preset)
    await db.commit()
    return {"ok": True, "deleted_id": preset_id}
