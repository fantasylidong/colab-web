from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from fastapi.responses import FileResponse, RedirectResponse, Response
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ..db import get_db
from ..deps import AgentAuthContext, get_current_admin, require_agent_scope
from ..models import (
    AdminUser,
    GalleryAsset,
    SpeechClip,
    StudioProject,
    StudioTask,
    StudioWorkflow,
    utcnow,
)
from ..schemas import (
    GalleryAssetResponse,
    GalleryAssetUpdateRequest,
    GalleryEditRequest,
    GalleryBulkMoveRequest,
    GalleryZipRequest,
    PromptParseRequest,
    PromptParseResponse,
    StudioProjectCreateRequest,
    StudioProjectResponse,
    StudioProjectUpdateRequest,
    StudioTaskBatchCreateRequest,
    StudioTaskCreateRequest,
    StudioTaskResponse,
    StudioWorkflowCreateRequest,
    StudioWorkflowGraphUpdateRequest,
    StudioWorkflowResponse,
)
from ..services.comfy_graph import graph_is_executable, is_ui_workflow
from ..services.studio_clips import ClipError, edit_clips
from ..services.studio_library import parse_mapping
from ..services.studio_service import parse_mixed_prompts, studio_service

router = APIRouter(prefix="/api/studio", tags=["studio"])


# ---------- Projects (Offline Project Folders) ----------


@router.get("/projects", response_model=List[StudioProjectResponse])
async def list_studio_projects(
    _ctx: AgentAuthContext = Depends(require_agent_scope("read")),
    db: AsyncSession = Depends(get_db),
) -> List[StudioProjectResponse]:
    await studio_service.ensure_seeded(db)
    projs = (
        await db.execute(select(StudioProject).order_by(StudioProject.created_at.asc()))
    ).scalars().all()
    return [await studio_service.to_project_response(db, p) for p in projs]


@router.post("/projects", response_model=StudioProjectResponse, status_code=status.HTTP_201_CREATED)
async def create_studio_project(
    req: StudioProjectCreateRequest,
    _admin: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> StudioProjectResponse:
    name = req.name.strip()
    dup = (
        await db.execute(select(StudioProject).where(StudioProject.name == name))
    ).scalar_one_or_none()
    if dup is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail=f"项目「{name}」已存在"
        )
    proj = StudioProject(
        name=name,
        description=req.description.strip(),
        drive_folder=req.drive_folder.strip() or f"ComfyUI_Video/output/projects/{name}",
    )
    db.add(proj)
    await db.commit()
    await db.refresh(proj)
    return await studio_service.to_project_response(db, proj)


@router.patch("/projects/{project_id}", response_model=StudioProjectResponse)
async def update_studio_project(
    project_id: str,
    req: StudioProjectUpdateRequest,
    _admin: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> StudioProjectResponse:
    proj = await db.get(StudioProject, project_id)
    if proj is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Project not found")
    if req.name is not None:
        new_name = req.name.strip()
        if new_name != proj.name:
            dup = (
                await db.execute(select(StudioProject).where(StudioProject.name == new_name))
            ).scalar_one_or_none()
            if dup is not None:
                raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=f"项目「{new_name}」已存在")
            proj.name = new_name
    if req.description is not None:
        proj.description = req.description.strip()
    if req.drive_folder is not None:
        proj.drive_folder = req.drive_folder.strip()
    proj.updated_at = utcnow()
    await db.commit()
    await db.refresh(proj)
    return await studio_service.to_project_response(db, proj)


@router.delete("/projects/{project_id}")
async def delete_studio_project(
    project_id: str,
    _admin: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    proj = await db.get(StudioProject, project_id)
    if proj is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Project not found")
    if proj.name == "默认项目":
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="默认项目不可删除")
    # Unassign assets rather than deleting user artwork
    assets = (
        await db.execute(select(GalleryAsset).where(GalleryAsset.project_id == project_id))
    ).scalars().all()
    for a in assets:
        a.project_id = None
    await db.delete(proj)
    await db.commit()
    return {"deleted": True, "id": project_id}


# ---------- Workflow Library ----------


def _checked_mapping(raw: Dict[str, Any], graph: Dict[str, Any]) -> Dict[str, List[str]]:
    """Normalise a submitted parameter mapping; every target must be a node of the API-format graph."""
    if not raw:
        return {}
    if not graph_is_executable(graph):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="参数映射只能配合 API 格式的节点图使用（映射里写的是该图的节点 ID）",
        )
    mapping = parse_mapping(raw, graph)
    dropped = sorted(set(raw) - set(mapping))
    if dropped:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="参数映射无效：" + "、".join(dropped) + " 指向的节点不在节点图里，写法应为「节点ID.输入名」",
        )
    return mapping


@router.get("/workflows", response_model=List[StudioWorkflowResponse])
async def list_studio_workflows(
    category: Optional[str] = Query(default=None),
    _ctx: AgentAuthContext = Depends(require_agent_scope("read")),
    db: AsyncSession = Depends(get_db),
) -> List[StudioWorkflowResponse]:
    await studio_service.ensure_seeded(db)
    stmt = select(StudioWorkflow).order_by(
        StudioWorkflow.is_builtin.desc(), StudioWorkflow.created_at.asc()
    )
    if category:
        stmt = stmt.where(StudioWorkflow.category == category)
    wfs = (await db.execute(stmt)).scalars().all()
    return [studio_service.to_workflow_response(w) for w in wfs]


@router.post("/workflows", response_model=StudioWorkflowResponse, status_code=status.HTTP_201_CREATED)
async def create_or_import_studio_workflow(
    req: StudioWorkflowCreateRequest,
    _admin: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> StudioWorkflowResponse:
    slug = req.slug.strip().lower().replace(" ", "-")
    dup = (
        await db.execute(select(StudioWorkflow).where(StudioWorkflow.slug == slug))
    ).scalar_one_or_none()
    if dup is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail=f"工作流标识「{slug}」已存在"
        )
    wf = StudioWorkflow(
        slug=slug,
        name=req.name.strip(),
        category=req.category.strip().lower() or "custom",
        engine_family=req.engine_family.strip().lower() or "generic",
        description=req.description.strip(),
        workflow_json=json.dumps(req.workflow_json, ensure_ascii=False),
        default_params_json=json.dumps(req.default_params, ensure_ascii=False),
        lora_slots_json=json.dumps([l.model_dump() for l in req.lora_slots], ensure_ascii=False),
        tags_json=json.dumps(req.tags, ensure_ascii=False),
        param_mapping_json=json.dumps(_checked_mapping(req.param_mapping, req.workflow_json), ensure_ascii=False),
        is_builtin=False,
    )
    db.add(wf)
    await db.commit()
    await db.refresh(wf)
    return studio_service.to_workflow_response(wf)


@router.put("/workflows/{workflow_id}/graph", response_model=StudioWorkflowResponse)
async def replace_studio_workflow_graph(
    workflow_id: str,
    req: StudioWorkflowGraphUpdateRequest,
    _admin: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> StudioWorkflowResponse:
    """Give a workflow (built-in presets included) a runnable node graph.

    Accepts ComfyUI's API format or the JSON the editor saves; the latter is converted when a task
    is dispatched. Sending an empty object removes the graph again: a built-in workflow gets the
    graph it shipped with back, or - if it ships none - goes back to using the workflow file found
    on the ComfyUI machine.
    """
    wf = await db.get(StudioWorkflow, workflow_id)
    if wf is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Workflow not found")
    graph = req.workflow_json
    if graph and not (is_ui_workflow(graph) or graph_is_executable(graph)):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="不是可执行的 ComfyUI 工作流：需要编辑器保存的 JSON（含 nodes 数组）或节点间有连线的 API 格式 JSON",
        )
    if not graph and await studio_service.restore_builtin_graph(db, wf):
        await db.refresh(wf)
        return studio_service.to_workflow_response(wf)
    wf.workflow_json = json.dumps(graph, ensure_ascii=False)
    # A mapping names node ids of one particular graph, so it never outlives that graph.
    wf.param_mapping_json = json.dumps(_checked_mapping(req.param_mapping, graph), ensure_ascii=False)
    await db.commit()
    await db.refresh(wf)
    return studio_service.to_workflow_response(wf)


@router.delete("/workflows/{workflow_id}")
async def delete_studio_workflow(
    workflow_id: str,
    _admin: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    wf = await db.get(StudioWorkflow, workflow_id)
    if wf is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Workflow not found")
    if wf.is_builtin:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="内置预置工作流不可删除")
    await db.delete(wf)
    await db.commit()
    return {"deleted": True, "id": workflow_id}


# ---------- Mixed Storyboard / Prompt Parser ----------


@router.post("/parse-prompts", response_model=PromptParseResponse)
async def parse_studio_prompts(
    req: PromptParseRequest,
    _ctx: AgentAuthContext = Depends(require_agent_scope("read")),
) -> PromptParseResponse:
    return parse_mixed_prompts(req.raw_text)


# ---------- Submit-as-Snapshot Task Queue ----------


@router.get("/tasks", response_model=List[StudioTaskResponse])
async def list_studio_tasks(
    task_status: Optional[str] = Query(default=None, alias="status"),
    project_id: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    _ctx: AgentAuthContext = Depends(require_agent_scope("read")),
    db: AsyncSession = Depends(get_db),
) -> List[StudioTaskResponse]:
    stmt = select(StudioTask).order_by(StudioTask.created_at.desc()).limit(limit)
    if task_status:
        stmt = stmt.where(StudioTask.status == task_status)
    if project_id:
        stmt = stmt.where(StudioTask.project_id == project_id)
    tasks = list((await db.execute(stmt)).scalars().all())
    # Opportunistically collect finished ComfyUI jobs so long-running tasks do not stay "running" forever.
    refreshed = [await studio_service.refresh_task(db, t) for t in tasks]
    return [await studio_service.to_task_response(db, t) for t in refreshed]


@router.post("/tasks", response_model=StudioTaskResponse, status_code=status.HTTP_201_CREATED)
async def create_studio_task(
    req: StudioTaskCreateRequest,
    _ctx: AgentAuthContext = Depends(require_agent_scope("comfyui")),
    db: AsyncSession = Depends(get_db),
) -> StudioTaskResponse:
    try:
        task = await studio_service.create_snapshot_task(db, req)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return await studio_service.to_task_response(db, task)


@router.post(
    "/tasks/batch",
    response_model=List[StudioTaskResponse],
    status_code=status.HTTP_201_CREATED,
)
async def create_studio_tasks_batch(
    req: StudioTaskBatchCreateRequest,
    _ctx: AgentAuthContext = Depends(require_agent_scope("comfyui")),
    db: AsyncSession = Depends(get_db),
) -> List[StudioTaskResponse]:
    results: List[StudioTaskResponse] = []
    for item in req.tasks:
        try:
            task = await studio_service.create_snapshot_task(db, item)
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        results.append(await studio_service.to_task_response(db, task))
    return results


@router.post("/tasks/{task_id}/dispatch", response_model=StudioTaskResponse)
async def dispatch_studio_task(
    task_id: str,
    _ctx: AgentAuthContext = Depends(require_agent_scope("comfyui")),
    db: AsyncSession = Depends(get_db),
) -> StudioTaskResponse:
    try:
        task = await studio_service.dispatch_task(db, task_id)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return await studio_service.to_task_response(db, task)


@router.post("/tasks/{task_id}/cancel", response_model=StudioTaskResponse)
async def cancel_studio_task(
    task_id: str,
    _ctx: AgentAuthContext = Depends(require_agent_scope("comfyui")),
    db: AsyncSession = Depends(get_db),
) -> StudioTaskResponse:
    async with studio_service.task_lock(task_id):
        task = await db.get(StudioTask, task_id)
        if task is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Task not found")
        if task.status in ("queued", "running"):
            task.status = "canceled"
            task.completed_at = utcnow()
            await db.commit()
            await db.refresh(task)
        return await studio_service.to_task_response(db, task)


@router.delete("/tasks/{task_id}")
async def delete_studio_task(
    task_id: str,
    _admin: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    async with studio_service.task_lock(task_id):
        task = await db.get(StudioTask, task_id)
        if task is None:
            raise HTTPException(status_code=404, detail="Task not found")
        if task.status == "running":
            raise HTTPException(status_code=409, detail="请先取消正在执行的任务")
        await db.delete(task)
        await db.commit()
        return {"deleted": True, "id": task_id}


# ---------- Offline Gallery, Upload & ZIP Packaging ----------


@router.get("/gallery", response_model=List[GalleryAssetResponse])
async def list_gallery_assets(
    project_id: Optional[str] = Query(default=None),
    kind: Optional[str] = Query(default=None),
    favorites_only: bool = Query(default=False),
    search: str = Query(default=""),
    limit: int = Query(default=100, ge=1, le=500),
    _ctx: AgentAuthContext = Depends(require_agent_scope("read")),
    db: AsyncSession = Depends(get_db),
) -> List[GalleryAssetResponse]:
    stmt = select(GalleryAsset).order_by(GalleryAsset.created_at.desc()).limit(limit)
    if project_id:
        stmt = stmt.where(GalleryAsset.project_id == project_id)
    if kind:
        stmt = stmt.where(GalleryAsset.kind == kind)
    if favorites_only:
        stmt = stmt.where(GalleryAsset.is_favorite.is_(True))
    assets = list((await db.execute(stmt)).scalars().all())
    q = search.strip().lower()
    if q:
        assets = [
            a
            for a in assets
            if q in a.prompt.lower()
            or q in a.filename.lower()
            or q in a.workflow_name.lower()
            or q in a.tags_json.lower()
        ]
    return [await studio_service.to_asset_response(db, a) for a in assets]


@router.post("/gallery/upload", response_model=GalleryAssetResponse, status_code=status.HTTP_201_CREATED)
async def upload_gallery_asset(
    file: UploadFile = File(...),
    project_id: Optional[str] = Form(default=None),
    kind: str = Form(default="image"),
    prompt: str = Form(default=""),
    _admin: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> GalleryAssetResponse:
    content = await file.read()
    if not content:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file is empty")
    asset = await studio_service.save_uploaded_asset(
        db,
        filename=file.filename or "upload.png",
        content=content,
        content_type=file.content_type or "image/png",
        project_id=project_id,
        kind=kind,
        prompt=prompt,
    )
    return await studio_service.to_asset_response(db, asset)


@router.post("/gallery/edit", response_model=GalleryAssetResponse, status_code=201)
async def edit_gallery_video(
    req: GalleryEditRequest,
    _admin: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> GalleryAssetResponse:
    try:
        asset = await edit_clips(db, req)
    except ClipError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return await studio_service.to_asset_response(db, asset)


@router.post("/gallery/speech/{clip_id}", response_model=GalleryAssetResponse, status_code=201)
async def import_speech_clip(
    clip_id: str,
    project_id: Optional[str] = None,
    _admin: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> GalleryAssetResponse:
    clip = await db.get(SpeechClip, clip_id)
    if not clip or not clip.file_path or not Path(clip.file_path).is_file() or not Path(clip.file_path).stat().st_size:
        raise HTTPException(status_code=404, detail="语音文件不存在")
    asset = await studio_service.save_uploaded_asset(
        db, filename=f"speech-{clip.id}.{clip.extension}", content=Path(clip.file_path).read_bytes(),
        content_type=clip.mime_type, project_id=project_id, kind="audio", prompt=clip.text,
    )
    return await studio_service.to_asset_response(db, asset)


@router.get("/gallery/{asset_id}/media")
async def serve_gallery_media(
    asset_id: str,
    _admin: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> Response:
    asset = await db.get(GalleryAsset, asset_id)
    if asset is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Asset not found")
    if asset.local_path and Path(asset.local_path).is_file():
        return FileResponse(
            path=asset.local_path,
            media_type=asset.mime_type or "application/octet-stream",
            filename=asset.filename,
            content_disposition_type="inline" if asset.mime_type.startswith(("video/", "audio/")) else "attachment",
            headers={"X-Content-Type-Options": "nosniff"},
        )
    if asset.remote_url:
        return RedirectResponse(url=asset.remote_url)
    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Media file not found")


@router.patch("/gallery/{asset_id}", response_model=GalleryAssetResponse)
async def update_gallery_asset(
    asset_id: str,
    req: GalleryAssetUpdateRequest,
    _admin: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> GalleryAssetResponse:
    asset = await db.get(GalleryAsset, asset_id)
    if asset is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Asset not found")
    if req.project_id is not None:
        asset.project_id = req.project_id or None
    if req.is_favorite is not None:
        asset.is_favorite = req.is_favorite
    if req.tags is not None:
        asset.tags_json = json.dumps(req.tags, ensure_ascii=False)
    await db.commit()
    await db.refresh(asset)
    return await studio_service.to_asset_response(db, asset)


@router.post("/gallery/bulk-move")
async def bulk_move_gallery_assets(
    req: GalleryBulkMoveRequest,
    _admin: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    assets = (
        await db.execute(select(GalleryAsset).where(GalleryAsset.id.in_(req.asset_ids)))
    ).scalars().all()
    for a in assets:
        a.project_id = req.project_id or None
    await db.commit()
    return {"moved": len(assets), "project_id": req.project_id}


@router.post("/gallery/zip")
async def download_gallery_zip(
    req: GalleryZipRequest,
    _admin: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> Response:
    zip_bytes = await studio_service.build_gallery_zip(
        db, req.asset_ids, include_metadata_json=req.include_metadata_json
    )
    return Response(
        content=zip_bytes,
        media_type="application/zip",
        headers={"Content-Disposition": 'attachment; filename="colab-studio-assets.zip"'},
    )


@router.delete("/gallery/{asset_id}")
async def delete_gallery_asset(
    asset_id: str,
    _admin: AdminUser = Depends(get_current_admin),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    asset = await db.get(GalleryAsset, asset_id)
    if asset is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Asset not found")
    if asset.local_path:
        try:
            Path(asset.local_path).unlink(missing_ok=True)
        except OSError:
            pass
    await db.delete(asset)
    await db.commit()
    return {"deleted": True, "id": asset_id}
