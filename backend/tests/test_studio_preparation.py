"""Offline checks: inspect the generated external station, never execute its cells or plugins."""
from __future__ import annotations

import ast
import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import select

from app.models import ColabAccount, NotebookLastConfig, RuntimeInstance
from app.schemas import RuntimeLaunchRequest, RuntimeMetricsResponse
from app.services import studio_profiles as profiles
from app.services.colab_provider import get_colab_provider
from app.services.notebook_engine import notebook_engine
from app.services.orchestrator import orchestrator
from app.services.studio_library import required_models


LTX = 'ltx25-t2v-distilled-'


def test_catalog_has_exact_allowlisted_downloads_and_swappable_loaders(test_settings):
    catalog = profiles.catalog()
    assert {LTX + 'int8', 'wan22-5b-t2v', 'post-rife', 'hunyuan3d-2'} <= catalog.keys()
    for slug, meta in catalog.items():
        graph = meta['bundled_graph']
        jobs = profiles.model_plan([slug, slug])
        files = {f"{m['folder']}/{m['name']}" for m in required_models(graph)}
        assert len(jobs) == len(files)
        assert {f'{job[3]}/{job[4]}' for job in jobs} == files == meta['downloads'].keys()
        for repos, path, keywords, folder, name, optional in jobs:
            assert not optional and keywords == [path] and len(repos) == 1
            assert name == Path(path).name and '..' not in Path(path).parts
            assert meta['downloads'][f'{folder}/{name}'] == f'https://huggingface.co/{repos[0]}/resolve/main/{path}'
        assert profiles.preparation(slug, 'modified') == {}
        prep = profiles.preparation(slug, meta['digest'])
        assert prep['extra_plugins'] == [p for p in meta['plugins'] if p in profiles.EXTRA_PLUGINS]
        if prep['precision_pair']:
            alternate = profiles.precision_slug(slug, 'G4' if slug.endswith('-int8') else 'L4')
            other = catalog[alternate]['bundled_graph']
            assert slug != alternate and graph.keys() == other.keys()
            changed = [k for k in graph if graph[k] != other[k]]
            assert {graph[k]['class_type'] for k in changed} == {'UNETLoader', 'CLIPLoader'}
            assert all(graph[k]['class_type'] == other[k]['class_type'] for k in changed)
    # Loader sharing across precision variants/stages is intentional.
    combined = profiles.model_plan(list(catalog))
    assert len(combined) == len({(j[3], j[4]) for j in combined})


@pytest.mark.parametrize('slug,expected', [
    ('wan22-5b-t2v', []),
    (LTX + 'int8', ['Lightricks/LTX-2.5']),
    ('ltx25-motion-track-bf16', ['Lightricks/LTX-2.5']),
    ('ltx25-ingredients-int8', ['Lightricks/LTX-2.3-22b-IC-LoRA-Ingredients', 'Lightricks/LTX-2.5']),
    ('ltx25-inpaint-bf16', ['Lightricks/LTX-2.3-22b-IC-LoRA-In-Outpainting', 'Lightricks/LTX-2.5']),
    ('ltx25-outpaint-int8', ['Lightricks/LTX-2.3-22b-IC-LoRA-In-Outpainting', 'Lightricks/LTX-2.5']),
])
def test_preparation_lists_only_required_gated_repos(test_settings, slug, expected):
    meta = profiles.catalog()[slug]
    assert profiles.preparation(slug, meta['digest'])['gated_repos'] == expected


def test_chain_verification_does_not_certify_standalone_or_related_templates(test_settings):
    def prep(slug):
        return profiles.preparation(slug, profiles.catalog()[slug]['digest'])

    wan, film = prep('wan22-5b-t2v'), prep('post-film')
    assert wan['verified_chains'] == film['verified_chains']
    assert 'G4' in wan['verified_chains'][0] and 'FILM 2×' in wan['verified_chains'][0]
    assert wan['verified_on'] == []
    assert film['verified_on'] == ['T4']  # Standalone file input, not the G4 chain.
    assert prep('post-rife')['verified_chains'] == prep('wan22-5b-i2v')['verified_chains'] == []
    assert prep(LTX + 'int8')['verified_on'] == ['L4']
    assert profiles.preparation('post-film', 'edited') == {}


def test_t4_short_clip_verification_is_specific_to_standalone_filters(test_settings):
    tested = {'post-rife', 'post-film', 'post-relayvsr-x2', 'post-relayvsr-x4', 'post-seedvr2-3b-int8'}
    for slug in tested | {'post-sam3', 'post-depth-anything-3', 'wan22-5b-t2v'}:
        prep = profiles.preparation(slug, profiles.catalog()[slug]['digest'])
        assert prep['verified_on'] == (['T4'] if slug in tested else [])
        assert prep['t4_candidate'] == (slug in tested)


def test_l4_image_verification_is_specific_to_the_executed_templates(test_settings):
    verified = ['flux2-klein-4b-t2i', 'z-image-turbo-int8', 'qwen-edit-2511-int8', 'birefnet-v2']
    untested = ['flux2-klein-4b-edit', 'flux2-klein-4b-dual', 'qwen-image-layered']
    for slug in verified + untested:
        prep = profiles.preparation(slug, profiles.catalog()[slug]['digest'])
        assert prep['verified_on'] == (['L4'] if slug in verified else [])
        assert prep['verified_chains'] == []


def test_l4_multimedia_verification_does_not_extend_to_pose_or_unrelated_variants(test_settings):
    tested = {'audio-ace-step-15-turbo', 'audio-mmaudio-44k-video', 'hunyuan3d-2',
              'pih3-15-dwd-2step-int8', 'pih3-15-dwd-4step-int8'}
    for slug in tested | {'h3pose-fun-union-4step-int8', 'minimax-h3-image-edit', 'wan22-14b-s2v'}:
        prep = profiles.preparation(slug, profiles.catalog()[slug]['digest'])
        assert prep['verified_on'] == (['L4'] if slug in tested else [])
        assert prep['verified_chains'] == []
        assert prep['t4_candidate'] == (slug == 'audio-ace-step-15-turbo')
        assert not prep['precision_pair']
        assert profiles.preparation(slug, 'edited') == {}


def test_ltx_verification_is_specific_to_mode_and_precision(test_settings):
    catalog = profiles.catalog()
    for mode, gpu in [('t2v-single', 'A100'), ('i2v-single', 'A100'), ('flf2v', 'A100'),
                      ('t2v-distilled', 'L4'), ('i2v-distilled', 'L4')]:
        for precision in ('int8', 'bf16'):
            slug = f'ltx25-{mode}-{precision}'
            prep = profiles.preparation(slug, catalog[slug]['digest'])
            assert prep['precision_pair']
            assert prep['verified_on'] == ([gpu] if precision == 'int8' else [])
            assert prep['verified_chains'] == []


def test_untrusted_and_malformed_plans_are_rejected(test_settings, monkeypatch):
    with pytest.raises(ValueError, match='不支持'):
        profiles.model_plan(['imported-custom-template'])
    meta = profiles.catalog()['post-rife']
    key, url = next(iter(meta['downloads'].items()))
    for bad in (url.replace('huggingface.co/', 'example.org/'), url.replace('main/', 'main/../'),
                url.replace('/resolve/', '/../resolve/'), url.replace('.safetensors', '-wrong.safetensors')):
        monkeypatch.setitem(meta['downloads'], key, bad)
        with pytest.raises(ValueError, match='模型地址'):
            profiles.model_plan(['post-rife'])
    with pytest.raises(ValueError, match='版本不匹配'):
        profiles.patch_downloads(['tasks = []\n'], ['post-rife'])


def test_model_preflight_respects_legacy_and_v3_choices():
    graph = {'1': {'class_type': 'CLIPLoader', 'inputs': {'clip_name': 'one.safetensors'}}}
    assert profiles.missing_models(graph, {}) == []
    for spec in [[['two.safetensors']], ['COMBO', {'options': ['two.safetensors']}]]:
        schema = {'CLIPLoader': {'input': {'required': {'clip_name': spec}}}}
        assert profiles.missing_models(graph, schema) == ['text_encoders/one.safetensors']


def _station():
    return notebook_engine.get_notebook('ComfyUI_PRO6000_Video_Studio')


@pytest.mark.parametrize('mount_drive,plugins', [(False, False), (False, True), (True, True)])
def test_station_plan_compiles_with_explicit_plugins_and_storage(test_settings, tmp_path, mount_drive, plugins):
    nb = _station()
    before = Path(nb.path).read_bytes()
    slugs = ['audio-mmaudio-44k-video', 'pih3-15-dwd-2step-int8', 'ltx25-outpaint-int8', 'post-rife']
    notebook_engine.validate_studio_station(nb, slugs, mount_drive, plugins)
    result = notebook_engine.build_patched_notebook(
        nb.id, {}, {}, tmp_path / 'prepared.ipynb', skip_drive_mount=True,
        studio_workflows=slugs, studio_mount_drive=mount_drive, studio_install_plugins=plugins,
    )
    assert Path(nb.path).read_bytes() == before
    patched = json.loads(result.read_text())
    assert patched['metadata']['colab_web']['expected_cell_reports'] == 5
    sources = [''.join(c['source']) for c in patched['cells']]
    for index, source in enumerate(sources):
        compile(source, '<station>', 'exec')
        if index:
            assert source.rstrip().endswith(f"colab_web_emit('cell_ok', index={index})")
    _, _, storage, install, downloads, launch = sources
    assert 'drive.mount(' not in storage
    if mount_drive:
        assert '/content/drive/MyDrive' in storage and 'CACHE_MODELS_ON_DRIVE = True' in storage
    else:
        assert '/content/drive/MyDrive' not in storage and '/content/colab-web-studio' in storage
        assert 'CACHE_MODELS_ON_DRIVE = False' in storage and 'ENABLE_ENV_SNAPSHOT = False' in storage
    for name in ['INSTALL_LTX_VIDEO_NODE', 'INSTALL_KJNODES', 'INSTALL_VIDEO_HELPER_SUITE']:
        assert name + ' = True' in install
    assert 'INSTALL_OPEN_H3_REGEN_2K_IC = False' in install
    for revision in profiles.EXTRA_PLUGINS.values():
        assert (revision in install) is plugins
    assert ("pip_install_safe_requirements(_checkout / 'requirements.txt')" in install) is plugins
    assert 'sys.executable,' in install and 'sys.executable,' in launch
    assert 'resolve_and_download(*args)' in downloads and 'files = get_repo_files(repo_id)' not in downloads
    assert 'SYNC_OFFICIAL_WORKFLOWS = False' in downloads and 'DOWNLOAD_WAN22_14B_T2V = False' in downloads
    assert 'raise_gated_repo_help(_job[0][0])' in downloads
    assert 'files = get_repo_files(' not in downloads and 'wan_repos =' not in downloads
    assert 'start_new_session=True' in launch and 'comfy_proc.wait()' not in launch
    jobs = next(ast.literal_eval(n.value) for n in ast.parse(downloads).body
                if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', '') == '_cw_models')
    assert jobs == profiles.model_plan(slugs)


@pytest.mark.parametrize('gpu,vram,auto,expected', [
    ('L4', None, True, 'int8'), ('A100', None, True, 'int8'), ('A100', 40960, True, 'int8'),
    ('A100', 81251, True, 'bf16'), ('H100', None, False, 'int8'), ('H100', None, True, 'bf16'),
])
async def test_launch_follows_allocation_not_requested_card(db_session, monkeypatch, gpu, vram, auto, expected):
    nb = _station()
    account = ColabAccount(name='studio-fallback')
    db_session.add(account)
    await db_session.commit()
    provider = get_colab_provider()
    create = AsyncMock(side_effect=[RuntimeError('GPU unavailable'), None])
    probe = AsyncMock(return_value=RuntimeMetricsResponse(runtime_id='test', vram_total_mb=vram))
    if vram is None:
        probe.side_effect = TimeoutError()
    monkeypatch.setattr(provider, 'create_session', create)
    monkeypatch.setattr(provider, 'probe_gpu_metrics', probe)
    capture = []

    async def inspect_only(**kwargs):
        source = json.loads(kwargs['notebook_path'].read_text())['cells'][4]['source']
        capture.append(''.join(source))
        assert 'studio_models_ready' in capture[-1]
        await kwargs['on_log']('@@COLAB_WEB_EVENT:{"event":"studio_models_ready","data":{"model_bytes":2147483648}}')

    monkeypatch.setattr(provider, 'exec_notebook', inspect_only)
    req = RuntimeLaunchRequest(
        account_id=account.id, notebook_id=nb.id, gpu_type='G4', gpu_strategy='fallback',
        gpu_candidates=['G4', 'T4', 'CPU', gpu], studio_auto_precision=auto,
        studio_workflows=[LTX + 'int8', 'post-rife'],
    )
    rt = await orchestrator.launch_runtime(db_session, req)
    with pytest.raises(ValueError, match='不重复分配'):
        await orchestrator.launch_runtime(db_session, req)
    running = await orchestrator.wait_until_running(rt.id, timeout_seconds=5)
    assert [c.kwargs['gpu_type'] for c in create.await_args_list] == ['G4', gpu]
    assert probe.await_count == int(gpu == 'A100')
    params = json.loads(running.params_json)
    assert params['_studio_model_bytes'] == 2147483648
    assert params['_studio_workflows'] == [LTX + expected, 'post-rife']
    assert params['LTX25_VARIANT'].startswith('distilled-' + expected)
    assert not params['CACHE_MODELS_ON_DRIVE'] and not running.mount_drive
    assert not params['DOWNLOAD_LTX25'] and not params['DOWNLOAD_WAN22_14B_T2V']
    assert await db_session.get(NotebookLastConfig, nb.id) is None
    for job in profiles.model_plan(params['_studio_workflows']):
        assert job[1] in capture[0]


async def test_invalid_plan_requires_no_gpu(db_session, monkeypatch):
    nb = _station()
    account = ColabAccount(name='reject-studio')
    db_session.add(account)
    await db_session.commit()
    allocate = AsyncMock()
    monkeypatch.setattr(get_colab_provider(), 'create_session', allocate)
    for overrides in [
        {'gpu_type': 'T4'}, {'gpu_type': 'CPU'}, {'gpu_type': 'L4', 'min_vram_gb': 80},
        {'studio_workflows': ['untrusted']}, {'params': {'LTX25_VARIANT': 'dev-bf16'}},
        {'params': {'HF_TOKEN': True}}, {'notebook_id': 'hello_gpu_test'},
        {'studio_workflows': ['audio-mmaudio-44k-video'], 'mount_drive': False},
    ]:
        args = dict(account_id=account.id, notebook_id=nb.id, studio_workflows=[LTX + 'int8'])
        with pytest.raises(ValueError):
            await orchestrator.launch_runtime(db_session, RuntimeLaunchRequest(**{**args, **overrides}))
    assert await db_session.scalar(select(RuntimeInstance.id)) is None
    allocate.assert_not_called()


@pytest.mark.parametrize('choice,expected', [('auto', '--lowvram'), ('--highvram', '--highvram')])
async def test_t4_lightweight_respects_pinned_vram_mode(db_session, monkeypatch, choice, expected):
    nb = _station()
    mode = next(opt for f in nb.params if f.name == 'VRAM_MODE' for opt in f.choices if opt.startswith(choice))
    account = ColabAccount(name='studio-t4')
    db_session.add(account)
    await db_session.commit()
    monkeypatch.setattr(get_colab_provider(), 'create_session', AsyncMock())
    monkeypatch.setattr(get_colab_provider(), 'exec_notebook', AsyncMock())
    filters = ['post-rife', 'post-film', 'post-relayvsr-x2', 'post-seedvr2-3b-int8', 'post-relayvsr-x4']
    rt = await orchestrator.launch_runtime(db_session, RuntimeLaunchRequest(
        account_id=account.id, notebook_id=nb.id, studio_workflows=filters, gpu_type='T4',
        params={'VRAM_MODE': mode, 'CACHE_MODELS_ON_DRIVE': True},
    ))
    running = await orchestrator.wait_until_running(rt.id, timeout_seconds=5)
    params = json.loads(running.params_json)
    assert params['_studio_workflows'] == filters
    assert params['VRAM_MODE'].startswith(expected) and not params['CACHE_MODELS_ON_DRIVE']


async def test_cancel_during_vram_probe_stops_allocated_machine(db_session, monkeypatch):
    account = ColabAccount(name='cancel-probing')
    db_session.add(account)
    await db_session.commit()
    probing = asyncio.Event()

    async def probe(**kwargs):
        probing.set()
        await asyncio.Event().wait()

    provider = get_colab_provider()
    stop = AsyncMock(wraps=provider.stop_session)
    monkeypatch.setattr(provider, 'probe_gpu_metrics', probe)
    monkeypatch.setattr(provider, 'stop_session', stop)
    rt = await orchestrator.launch_runtime(db_session, RuntimeLaunchRequest(
        account_id=account.id, notebook_id=_station().id, studio_workflows=[LTX + 'int8'], gpu_type='A100',
    ))
    await asyncio.wait_for(probing.wait(), timeout=3)
    await db_session.refresh(rt)
    assert rt.status == 'provisioning' and rt.allocated_at
    stopped = await orchestrator.cancel_gpu_queue(db_session, rt.id)
    assert stopped.status == 'stopped'
    stop.assert_awaited_once()


async def test_failed_download_releases_allocated_session(db_session, monkeypatch):
    account = ColabAccount(name='studio-failure')
    db_session.add(account)
    await db_session.commit()
    provider = get_colab_provider()
    stop = AsyncMock(wraps=provider.stop_session)
    monkeypatch.setattr(provider, 'stop_session', stop)
    monkeypatch.setattr(provider, 'exec_notebook', AsyncMock(side_effect=RuntimeError('gated file')))
    rt = await orchestrator.launch_runtime(db_session, RuntimeLaunchRequest(
        account_id=account.id, notebook_id=_station().id, studio_workflows=[LTX + 'int8'], gpu_type='L4',
    ))
    with pytest.raises(RuntimeError, match='gated file'):
        await orchestrator.wait_until_running(rt.id, timeout_seconds=5)
    stop.assert_awaited_once()
    assert stop.await_args.args[1] == rt.session_name
