"""Durable Studio jobs, using isolated SQLite and an in-process fake ComfyUI only."""
from __future__ import annotations

import asyncio
import json
from datetime import timedelta
from pathlib import Path

import pytest
from sqlalchemy import select

from app.db import get_session_factory
from app.models import GalleryAsset, RuntimeInstance, StudioTask, StudioWorkflow, utcnow
from app.schemas import ComfyJobResultResponse, ComfyOutputArtifact, StudioTaskCreateRequest
from app.services.comfyui_service import comfyui_service
from app.services.studio_profiles import catalog
from app.services.studio_service import StudioService, studio_service
from .test_studio_task_lifecycle import _comfy_runtime, fake_comfy  # noqa: F401


@pytest.fixture
async def station(client, admin_headers, db_session, test_settings, fake_comfy):
    runtime = await _comfy_runtime(client, admin_headers, db_session)
    fake_comfy.object_info = {}
    test_settings.colab_provider = "real"  # injected httpx.MockTransport handles every request
    await studio_service.ensure_seeded(db_session)
    return runtime


async def create(db, rt, slug="ltx25-t2v-distilled-bf16", **params):
    return await studio_service.create_snapshot_task(
        db, StudioTaskCreateRequest(workflow_slug=slug, runtime_id=rt.id, **params)
    )


async def upload(db, name):
    asset = await studio_service.save_uploaded_asset(
        db, filename=name, content=b"fake media", content_type="application/octet-stream"
    )
    return asset.id


@pytest.mark.asyncio
async def test_pending_to_running_fifo_and_duplicate_dispatch(db_session, station, fake_comfy, monkeypatch):
    station.status = "queuing_gpu"
    station.allocated_at = utcnow() - timedelta(minutes=2)
    station.started_at = utcnow()
    await db_session.commit()
    manual = await create(db_session, station, auto_dispatch=False)
    first = await create(db_session, station, auto_precision=True, prompt="first")
    second = await create(db_session, station, auto_precision=True, prompt="second")
    assert not first.started_at and first.status == second.status == "queued"
    assert (await studio_service.to_task_response(db_session, first)).dispatch_when_ready
    assert not (await studio_service.to_task_response(db_session, manual)).dispatch_when_ready
    await studio_service.process_queue()
    assert fake_comfy.prompts == []

    # Requested G4 became L4. Selecting a new job after the transition must not skip the older two.
    station.gpu_type = "L4"
    station.status = "running"
    await db_session.commit()
    third = await create(db_session, station, prompt="third")
    assert third.status == "queued" and not fake_comfy.prompts
    history = comfyui_service.get_job_result

    async def in_progress(db, runtime_id, prompt_id, wait_seconds=0):
        return ComfyJobResultResponse(runtime_id=runtime_id, prompt_id=prompt_id, status="running")

    monkeypatch.setattr(comfyui_service, "get_job_result", in_progress)
    await asyncio.gather(studio_service.process_queue(), studio_service.process_queue())
    await studio_service.process_queue()
    await db_session.refresh(first)
    assert first.status == "running" and first.workflow_slug.endswith("-int8")
    assert len(fake_comfy.prompts) == 1 and fake_comfy.prompts[0]["6"]["inputs"]["text"] == "first"
    assert fake_comfy.prompts[0]["1"] == catalog()[first.workflow_slug]["bundled_graph"]["1"]
    # The task list is never opened; the worker collects a late result and starts the next job.
    monkeypatch.setattr(comfyui_service, "get_job_result", history)
    await studio_service.process_queue()
    await db_session.refresh(first)
    timings = json.loads(first.stage_timings_json)
    assert first.status == "completed" and timings["gpu"] == "L4" and timings["mode"] == "comfyui"
    assert timings["estimated_cu"] >= 0 and 119000 < timings["startup_ms"] < 121000
    await studio_service.process_queue()
    await db_session.refresh(manual)
    assert manual.status == "queued" and manual.started_at is None
    assert [g["6"]["inputs"]["text"] for g in fake_comfy.prompts] == ["first", "second", "third"]


@pytest.mark.asyncio
async def test_imported_editor_keeps_its_graph_and_cannot_enable_automatic_dispatch(
    db_session, station, fake_comfy,
):
    from .test_comfy_graph import OBJECT_INFO, build_workflow

    fake_comfy.object_info = OBJECT_INFO
    wf = StudioWorkflow(
        name="Editor", slug="editor-snapshot", category="video", engine_family="generic",
        workflow_json=json.dumps(build_workflow()),
        default_params_json=json.dumps({"_dispatch_when_ready": True, "_first_party": True}),
    )
    db_session.add(wf)
    await db_session.commit()
    task = await create(db_session, station, wf.slug, prompt="original", auto_dispatch=False)
    wf.workflow_json = "{}"
    await db_session.commit()
    await studio_service.process_queue()
    assert not fake_comfy.prompts
    assert not (await studio_service.to_task_response(db_session, task)).dispatch_when_ready
    done = await studio_service.dispatch_task(db_session, task.id)
    assert done.status == "completed" and fake_comfy.prompts[0]["10:6"]["inputs"]["text"] == "original"


@pytest.mark.asyncio
async def test_competing_workers_and_pollers_dispatch_and_archive_once(db_session, station, fake_comfy, monkeypatch):
    task = await create(db_session, station, auto_dispatch=False)
    original = comfyui_service.get_job_result

    async def pending(db, runtime_id, prompt_id, wait_seconds=0):
        return ComfyJobResultResponse(runtime_id=runtime_id, prompt_id=prompt_id, status="running")

    monkeypatch.setattr(comfyui_service, "get_job_result", pending)
    factory = get_session_factory()

    async def dispatch(service):
        async with factory() as db:
            await service.dispatch_task(db, task.id)

    await asyncio.gather(dispatch(studio_service), dispatch(StudioService()))
    assert len(fake_comfy.prompts) == 1
    monkeypatch.setattr(comfyui_service, "get_job_result", original)

    async def refresh(service):
        async with factory() as db:
            row = await db.get(StudioTask, task.id)
            await service.refresh_task(db, row)

    await asyncio.gather(studio_service.process_queue(), refresh(studio_service), refresh(StudioService()))
    await db_session.refresh(task)
    assert task.status == "completed"
    assert len((await studio_service.to_task_response(db_session, task)).asset_ids) == 1
    await dispatch(studio_service)
    assert len(fake_comfy.prompts) == 1


@pytest.mark.asyncio
async def test_uncertain_submission_and_stopped_runtime_never_redispatch(db_session, station, fake_comfy):
    station.status = "provisioning"
    await db_session.commit()
    stale = await create(db_session, station)
    unconfirmed = await create(db_session, station)
    waiting = await create(db_session, station)
    canceled = await create(db_session, station)
    canceled.status = "canceled"
    stale.status = unconfirmed.status = "running"
    stale.remote_prompt_id = "no-longer-active"
    stale.started_at = utcnow() - timedelta(hours=7)
    unconfirmed.created_at = utcnow() - timedelta(minutes=11)  # legacy tasks may have no started_at
    station.status = "running"
    await db_session.commit()
    await studio_service.refresh_task(db_session, stale)
    await studio_service.refresh_task(db_session, unconfirmed)
    assert stale.status == unconfirmed.status == "failed" and not fake_comfy.raw_paths
    station.status = "stopping"
    await db_session.commit()
    await studio_service.process_queue()
    await db_session.refresh(waiting)
    assert waiting.status == "failed" and not waiting.started_at
    assert (await studio_service.dispatch_task(db_session, canceled.id)).status == "canceled"
    with pytest.raises(ValueError, match="已结束"):
        await create(db_session, station)
    assert not fake_comfy.prompts
    other = RuntimeInstance(
        session_name="replacement", account_id=station.account_id, service_type="comfyui", notebook_id="test",
        status="running", public_url=station.public_url,
    )
    db_session.add(other)
    await db_session.commit()
    await studio_service.process_queue()
    assert not fake_comfy.prompts
    retry = await studio_service.dispatch_task(db_session, waiting.id)
    assert retry.runtime_id == other.id and retry.status == "completed" and len(fake_comfy.prompts) == 1


@pytest.mark.asyncio
async def test_no_automatic_future_binding_or_cross_account_dispatch(db_session, station, fake_comfy):
    with pytest.raises(ValueError, match="账户"):
        await create(db_session, station, account_id="another-account")
    request = StudioTaskCreateRequest(workflow_slug="ltx25-t2v-distilled-int8", account_id="another-account")
    task = await studio_service.create_snapshot_task(db_session, request)
    assert task.runtime_id is None and task.status == "queued"
    await studio_service.process_queue()
    await studio_service.dispatch_task(db_session, task.id)
    assert task.status == "queued" and not fake_comfy.prompts


@pytest.mark.asyncio
async def test_unreachable_or_missing_remote_job_stops_keepalive(db_session, station, monkeypatch):
    async def offline(*args, **kwargs):
        raise OSError("temporary network failure")

    item = await create(db_session, station, auto_dispatch=False)
    item.started_at, item.status, item.remote_prompt_id = utcnow(), "running", "unknown"
    await db_session.commit()
    monkeypatch.setattr(comfyui_service, "get_job_result", offline)
    await studio_service.refresh_task(db_session, item)
    assert item.status == "running"
    item.started_at -= timedelta(minutes=11)
    await db_session.commit()
    await studio_service.refresh_task(db_session, item)
    assert item.status == "failed" and "无法连接" in item.error_message

    async def no_history(db, runtime_id, prompt_id, wait_seconds=0):
        return ComfyJobResultResponse(runtime_id=runtime_id, prompt_id=prompt_id, status="queued")

    async def empty_queue(*args):
        from app.schemas import ComfyQueueStatusResponse
        return ComfyQueueStatusResponse(runtime_id=station.id, queue_running=0, queue_pending=0)

    monkeypatch.setattr(comfyui_service, "get_job_result", no_history)
    monkeypatch.setattr(comfyui_service, "get_queue_status", empty_queue)
    item.status = "running"
    await db_session.commit()
    await studio_service.refresh_task(db_session, item)
    assert item.status == "failed" and "历史" in item.error_message


@pytest.mark.asyncio
@pytest.mark.parametrize("gpu,vram,prepared,expected", [
    ("A100", 40960, [], "int8"), ("A100", 81920, [], "bf16"), ("A100", None, [], "int8"),
    ("G4", None, ["ltx25-t2v-distilled-int8"], "int8"), ("H100", None, [], "bf16"),
])
async def test_precision_uses_allocation_and_prepared_weights(
    db_session, station, fake_comfy, gpu, vram, prepared, expected,
):
    station.gpu_type = gpu
    station.params_json = json.dumps({"_studio_vram_mb": vram, "_studio_workflows": prepared})
    await db_session.commit()
    task = await create(db_session, station, auto_precision=True, seed=10)
    assert task.status == "completed" and task.workflow_slug.endswith("-" + expected)
    assert fake_comfy.prompts[0]["21"]["inputs"]["noise_seed"] == 10
    for key in ("1", "2"):
        assert fake_comfy.prompts[0][key] == catalog()[task.workflow_slug]["bundled_graph"][key]


@pytest.mark.asyncio
async def test_precision_fallback_and_pinned_missing_model(db_session, station, fake_comfy):
    graph = catalog()["ltx25-t2v-distilled-int8"]["bundled_graph"]
    fake_comfy.object_info = {n["class_type"]: {"input": {"required": {}}} for n in graph.values()}
    fake_comfy.object_info["UNETLoader"]["input"]["required"]["unet_name"] = [[graph["1"]["inputs"]["unet_name"]]]
    fake_comfy.object_info["CLIPLoader"]["input"]["required"]["clip_name"] = [
        "COMBO", {"options": [graph["2"]["inputs"]["clip_name"]]}
    ]
    task = await create(db_session, station, auto_precision=True)
    assert task.status == "completed" and task.workflow_slug.endswith("-int8")
    pinned = await create(db_session, station)
    assert pinned.status == "failed" and "缺少模型" in pinned.error_message
    assert len(fake_comfy.prompts) == 1
    with pytest.raises(ValueError, match="精度"):
        await create(db_session, station, auto_precision=True, node_overrides={"1.inputs.weight_dtype": "default"})


@pytest.mark.asyncio
async def test_roles_validate_before_upload_and_share_one_upload_across_loaders(db_session, station, fake_comfy):
    first, last = await upload(db_session, "start.png"), await upload(db_session, "end.png")
    clip, audio = await upload(db_session, "source.mp4"), await upload(db_session, "sound.flac")
    slug = "ltx25-flf2v-int8"
    invalid = await create(db_session, station, slug, media={"image": first, "last_image": clip})
    assert invalid.status == "failed" and "尾帧" in invalid.error_message and not fake_comfy.uploads
    await create(db_session, station, slug, media={"last_image": last}, reference_asset_ids=[last, first])
    sent = fake_comfy.prompts[-1]
    assert sent["16"]["inputs"]["image"].endswith("start.png")
    assert sent["41"]["inputs"]["image"].endswith("end.png")
    await create(db_session, station, slug, media={"image": first, "last_image": first})
    assert len(fake_comfy.uploads) == 3
    await create(db_session, station, "audio-mmaudio-44k-video", media={"source_video": clip})
    sent = fake_comfy.prompts[-1]
    assert len(fake_comfy.uploads) == 4
    assert sent["1"]["inputs"]["file"] == sent["7"]["inputs"]["video"] == f"{clip}_source.mp4"
    await create(db_session, station, "ltx25-ai2v-int8", reference_asset_ids=[audio, first])
    sent = fake_comfy.prompts[-1]
    assert sent["41"]["inputs"]["audio"] == f"{audio}_sound.flac"
    assert sent["16"]["inputs"]["image"] == f"{first}_start.png"
    await create(db_session, station, "h3pose-fun-union-4step-int8", media={"source_video": clip})
    assert fake_comfy.prompts[-1]["8"]["inputs"]["file"] == f"{clip}_source.mp4"


@pytest.mark.asyncio
async def test_motion_track_alignment_and_frozen_snapshot(db_session, station, fake_comfy):
    slug = "ltx25-motion-track-int8"
    with pytest.raises(ValueError, match="轨迹"):
        await create(db_session, station, slug, tracks=[[{"x": 0.5, "y": 0.5}]])
    image = await upload(db_session, "start.png")
    track = [[{"x": 0.0, "y": 0.0}, {"x": 1.0, "y": 1.0}]]
    item = await create(db_session, station, slug, tracks=track, auto_dispatch=False, auto_precision=True,
                        width=1000, height=560, frames=99, media={"image": image})
    wf = await db_session.scalar(select(StudioWorkflow).where(StudioWorkflow.slug == "ltx25-motion-track-bf16"))
    wf.workflow_json = "{}"
    await db_session.commit()
    done = await studio_service.dispatch_task(db_session, item.id)
    assert done.status == "completed" and done.workflow_slug.endswith("-bf16")
    assert json.loads(done.params_snapshot_json)["tracks"] == track
    mapped = fake_comfy.prompts[-1]["44"]["inputs"]
    assert mapped["points_to_sample"] == 105
    assert json.loads(mapped["points_store"])[0][-1] == {"x": 1023, "y": 575}


@pytest.mark.asyncio
async def test_forwarded_multi_output_mime_and_archive_error(db_session, station, monkeypatch):
    async def output(db, runtime_id, prompt_id, wait_seconds=0):
        return ComfyJobResultResponse(
            runtime_id=runtime_id, prompt_id=prompt_id, status="completed",
            outputs=[ComfyOutputArtifact(node_id="1", filename=name, kind=kind,
                                         view_url=f"http://127.0.0.1:8188/view?filename={name}")
                     for name, kind in [("a.flac", "audio"), ("model.glb", "model"), ("other.unknown", "file")]],
        )

    monkeypatch.setattr(comfyui_service, "get_job_result", output)
    task = await create(db_session, station, "audio-ace-step-15-turbo")
    rows = list(await db_session.scalars(select(GalleryAsset).where(GalleryAsset.task_id == task.id)))
    assert {r.mime_type for r in rows} == {"audio/flac", "model/gltf-binary", "application/octet-stream"}
    assert all(not r.remote_url and Path(r.local_path).is_file() and r.width is None for r in rows)

    async def unavailable(*args, **kwargs):
        raise OSError("forward closed")

    monkeypatch.setattr(comfyui_service, "save_forwarded_video", unavailable)
    failed = await create(db_session, station, "audio-ace-step-15-turbo")
    assert failed.status == "failed" and "归档失败" in failed.error_message
    assert not (await studio_service.to_task_response(db_session, failed)).asset_ids


@pytest.mark.asyncio
async def test_first_party_snapshots_submit_to_mock_transport(db_session, station, fake_comfy):
    """Verify parameter conversion and media replacement through /prompt, not inference."""
    files = {role: await upload(db_session, name) for role, name in {
        'image': 'first.png', 'last_image': 'last.png', 'audio': 'reference.wav',
        'source_video': 'input.mp4', 'mask_video': 'mask.mp4',
    }.items()}
    for slug, meta in catalog().items():
        mapping = meta['param_mapping']
        media = {role: aid for role, aid in files.items() if role in mapping}
        tracks = [[{'x': 0.1, 'y': 0.2}, {'x': 0.9, 'y': 0.7}]] if 'tracks' in mapping else []
        task = await create(db_session, station, slug, prompt='forest', mask_prompt='bird',
                            media=media, tracks=tracks)
        assert task.status == 'completed', (slug, task.error_message)
        sent = fake_comfy.prompts[-1]
        assert set(sent) == set(meta['bundled_graph']), slug
        for role in media:
            for target in mapping[role]:
                key, field = target.split('.', 1)
                assert sent[key]['inputs'][field] in fake_comfy.uploads, (slug, target)
    assert len(fake_comfy.prompts) == len(catalog())


@pytest.mark.asyncio
async def test_completed_task_reports_device_samples_and_model_size(db_session, station, fake_comfy, monkeypatch):
    from app.schemas import ComfyQueueStatusResponse
    station.params_json = json.dumps({'_studio_model_bytes': 987654321})
    await db_session.commit()
    task = await create(db_session, station, auto_dispatch=False)
    task.started_at, task.status, task.remote_prompt_id = utcnow() - timedelta(seconds=45), 'running', 'remote'
    await db_session.commit()
    async def working(db, runtime_id, prompt_id, wait_seconds=0):
        return ComfyJobResultResponse(runtime_id=runtime_id, prompt_id=prompt_id, status='queued')
    async def stats(*args):
        return ComfyQueueStatusResponse(runtime_id=station.id, queue_running=1, vram_total_mb=24000, vram_free_mb=0)
    with monkeypatch.context() as scoped:
        scoped.setattr(comfyui_service, 'get_job_result', working)
        scoped.setattr(comfyui_service, 'get_queue_status', stats)
        await studio_service.refresh_task(db_session, task)
    await studio_service.refresh_task(db_session, task)
    timings = json.loads(task.stage_timings_json)
    assert task.status == 'completed'
    assert timings['sampled_device_peak_mb'] == 24000
    assert timings['station_model_bytes'] == 987654321
    assert 'last_memory_check_sec' not in timings
