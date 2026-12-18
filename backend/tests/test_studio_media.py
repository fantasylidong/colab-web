"""Offline Studio integrations. FFmpeg tests use synthetic clips, never a paid runtime."""
import json
import shutil
import subprocess
from pathlib import Path

import httpx
import pytest

from app.models import GalleryAsset, SpeechClip, StudioTask
from app.services.comfyui_service import ComfyUIService
from app.services.studio_profiles import catalog, model_plan
from .test_studio_task_lifecycle import _comfy_runtime


@pytest.mark.asyncio
async def test_speech_copy_is_private_independent_and_streamable(client, admin_headers, db_session, tmp_path):
    source = tmp_path / 'speech.wav'
    source.write_bytes(b'RIFF1234WAVEaudio')
    clip = SpeechClip(text='声轨测试', extension='wav', mime_type='audio/wav', file_path=str(source))
    db_session.add(clip)
    await db_session.commit()
    url = f'/api/studio/gallery/speech/{clip.id}'
    assert (await client.post(url)).status_code == 401
    response = await client.post(url, headers=admin_headers)
    assert response.status_code == 201, response.text
    asset = response.json()
    assert asset['kind'] == 'audio' and asset['prompt'] == clip.text
    source.unlink()
    assert (await client.post(url, headers=admin_headers)).status_code == 404
    media = f"/api/studio/gallery/{asset['id']}/media"
    assert (await client.get(media)).status_code == 401
    audio = await client.get(media, headers=admin_headers)
    assert audio.content == b'RIFF1234WAVEaudio'
    assert audio.headers['content-disposition'].startswith('inline')
    assert audio.headers['content-type'].startswith('audio/')


@pytest.mark.asyncio
@pytest.mark.parametrize('filename,kind,mime,disposition', [
    ('music.flac', 'audio', 'audio/flac', 'inline'),
    ('teapot.glb', 'model', 'model/gltf-binary', 'attachment'),
    ('soundtrack.mp4', 'video', 'video/mp4', 'inline'),
])
async def test_gallery_media_delivery(client, admin_headers, filename, kind, mime, disposition):
    data = bytes(range(64))
    response = await client.post('/api/studio/gallery/upload', headers=admin_headers,
                                 files={'file': (filename, data, 'application/octet-stream')})
    assert response.status_code == 201 and response.json()['kind'] == kind
    url = f"/api/studio/gallery/{response.json()['id']}/media"
    assert (await client.get(url)).status_code == 401
    media = await client.get(url, headers=admin_headers)
    assert media.status_code == 200 and media.content == data
    assert media.headers['content-type'] == mime
    assert media.headers['content-disposition'].startswith(disposition)
    assert media.headers['x-content-type-options'] == 'nosniff'
    partial = await client.get(url, headers={**admin_headers, 'Range': 'bytes=8-15'})
    assert partial.status_code == 206 and partial.content == data[8:16]


@pytest.mark.asyncio
async def test_native_history_outputs(client, admin_headers, db_session):
    rt = await _comfy_runtime(client, admin_headers, db_session)
    def respond(request):
        assert request.url.path.endswith('/history/job')
        return httpx.Response(200, json={'job': {'status': {'completed': True}, 'outputs': {
            '1': {'3d': [{'filename': 'mesh.glb', 'subfolder': '3d', 'type': 'output'}]},
            '2': {'audio': [{'filename': 'music.flac'}]},
            '3': {'images': [{'filename': 'clip.mp4'}, {'filename': 'audio.aac'}, {'filename': 'img.png'}]},
        }}})
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as upstream:
        result = await ComfyUIService(upstream).get_job_result(db_session, rt.id, 'job')
    assert result.status == 'completed'
    assert [item.kind for item in result.outputs] == ['model', 'audio', 'video', 'audio', 'image']
    assert 'subfolder=3d' in result.outputs[0].view_url


@pytest.mark.asyncio
@pytest.mark.parametrize('saved', [False, True])
async def test_load_video_input_preview_is_not_a_job_output(client, admin_headers, db_session, saved):
    rt = await _comfy_runtime(client, admin_headers, db_session)
    # ComfyUI 0.49 reports LoadVideo and SaveVideo under the same `images` key.
    outputs = {'1': {'images': [{'filename': 'source.mp4', 'subfolder': '', 'type': 'input'}]}}
    if saved:
        outputs['31'] = {'images': [{'filename': 'result.mp4', 'subfolder': 'video', 'type': 'output'}]}

    def respond(request):
        return httpx.Response(200, json={'job': {'status': {'completed': saved}, 'outputs': outputs}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as upstream:
        result = await ComfyUIService(upstream).get_job_result(db_session, rt.id, 'job')
    assert result.status == ('completed' if saved else 'running')
    assert [item.filename for item in result.outputs] == (['result.mp4'] if saved else [])


@pytest.mark.asyncio
async def test_local_editor_rejects_remote_and_invalid_edits(client, admin_headers, db_session):
    url = '/api/studio/gallery/edit'
    remote = GalleryAsset(filename='remote.mp4', kind='video', remote_url='https://example.invalid')
    db_session.add(remote)
    await db_session.commit()
    spec = {'clips': [{'asset_id': remote.id}]}
    assert (await client.post(url, json=spec)).status_code == 401
    assert (await client.post(url, headers=admin_headers, json=spec)).status_code == 400
    for invalid in [dict(clips=[]), dict(clips=spec['clips'] * 13), dict(speed=1.7),
                    dict(clips=[dict(asset_id=remote.id, start_sec=-2)])]:
        assert (await client.post(url, headers=admin_headers, json={**spec, **invalid})).status_code == 422


@pytest.mark.skipif(not (shutil.which('ffmpeg') and shutil.which('ffprobe')), reason='FFmpeg not installed')
@pytest.mark.asyncio
async def test_local_cut_slow_motion_and_merge_with_silent_input(client, admin_headers, db_session, tmp_path):
    clips = []
    for i, color in enumerate(['blue', 'red']):
        source = tmp_path / f'part-{i}.mp4'
        command = ['ffmpeg', '-loglevel', 'error', '-f', 'lavfi', '-i', f'color={color}:size={320 - 80*i}x180:rate=24:duration=1']
        if not i:
            command += ['-f', 'lavfi', '-i', 'sine=frequency=300:duration=1', '-c:a', 'aac']
        subprocess.run([*command, '-c:v', 'libx264', str(source)], check=True, timeout=20)
        response = await client.post('/api/studio/gallery/upload', headers=admin_headers,
                                     files={'file': (source.name, source.read_bytes(), 'video/mp4')})
        assert response.status_code == 201
        clips.append(dict(asset_id=response.json()['id'], start_sec=0.25, duration_sec=0.5))
    response = await client.post('/api/studio/gallery/edit', headers=admin_headers, json={'clips': clips, 'speed': 0.5})
    assert response.status_code == 201, response.text
    result = response.json()
    assert result['kind'] == 'video' and result['width'] == 320 and result['height'] == 180
    assert result['duration_sec'] == pytest.approx(2, abs=0.12)
    row = await db_session.get(GalleryAsset, result['id'])
    assert Path(row.local_path).is_file()
    streams = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-show_entries',
                          'stream=codec_name,duration', '-of', 'json', row.local_path], timeout=10))['streams']
    assert [s['codec_name'] for s in streams] == ['h264', 'aac']
    assert all(float(s['duration']) == pytest.approx(2, abs=0.12) for s in streams)
    clips[0]['start_sec'] = 15
    assert (await client.post('/api/studio/gallery/edit', headers=admin_headers, json={'clips': clips})).status_code == 400


@pytest.mark.asyncio
async def test_task_delete_requires_explicit_cancel_first(client, admin_headers, db_session):
    task = StudioTask(status='running')
    db_session.add(task)
    await db_session.commit()
    url = f'/api/studio/tasks/{task.id}'
    assert (await client.delete(url, headers=admin_headers)).status_code == 409
    assert (await client.post(url + '/cancel', headers=admin_headers)).json()['status'] == 'canceled'
    assert (await client.delete(url, headers=admin_headers)).status_code == 200


def test_auto_control_variants(test_settings):
    for slug, endpoint, additional_models in [('moss-control-moge', 'MoGeRender', 1),
                                              ('wan22-14b-animate-pose', 'SDPoseDrawKeypoints', 2)]:
        base = 'moss-control-depth' if additional_models == 1 else 'wan22-14b-animate'
        graph = catalog()[slug]['bundled_graph']
        assert len(model_plan([slug])) == len(model_plan([base])) + additional_models
        assert any(n['class_type'] == endpoint for n in graph.values())
        pending = [k for k, n in graph.items() if n['class_type'].startswith('Save')]
        visited = set()
        while pending:
            key = pending.pop()
            if key not in visited:
                visited.add(key)
                pending.extend(v[0] for v in graph[key]['inputs'].values() if isinstance(v, list))
        assert visited == set(graph)
