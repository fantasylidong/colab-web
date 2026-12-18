"""Offline socket and composition contracts; no model downloads or inference."""
from copy import deepcopy

import pytest

from app.services.studio_library import WorkflowBuildError, apply_param_mapping, required_models
from app.services.studio_pipeline import compose_video
from app.services.studio_profiles import POST_FILTERS, catalog, model_plan


# Role order matters even when the two assets have the same media type.
ROLES = {
    'wan22-5b-t2v': (), 'wan22-5b-i2v': ('image',),
    'wan22-5b-fun-control': ('image', 'source_video'), 'wan22-5b-fun-inpaint': ('image', 'last_image'),
    'wan22-14b-i2v': ('image',), 'wan22-14b-flf2v': ('image', 'last_image'),
    'wan22-14b-animate': ('image', 'source_video'), 'wan22-14b-s2v': ('image', 'audio'),
    'flux2-klein-4b-t2i': (), 'flux2-klein-4b-edit': ('image',), 'flux2-klein-4b-dual': ('image', 'last_image'),
    'qwen-edit-2511-int8': ('image',), 'qwen-image-layered': ('image',),
    'moss-control-color': ('image',), 'moss-control-depth': ('image',),
    'z-image-turbo-int8': (), 'minimax-h3-image-edit': ('image',), 'birefnet-v2': ('image',),
    'void-remove': ('source_video',), 'hunyuan3d-2': ('image',),
}
MEDIA = {'image': 'LoadImage', 'last_image': 'LoadImage', 'source_video': 'LoadVideo', 'audio': 'LoadAudio'}

# Secondary output ports actually consumed by these graphs (ComfyUI e904625).
SECONDARY = {
    'CheckpointLoaderSimple': {1: 'clip'}, 'ImageOnlyCheckpointLoader': {1: 'clip_vision', 2: 'vae'},
    'GetImageSize': {1: 'height', 2: 'length'}, 'GetVideoComponents': {1: 'audio', 2: 'fps values.a', 3: 'bit_depth'},
    'Hunyuan3Dv2Conditioning': {1: 'negative'}, 'MiniMaxH3ImageConditioning': {1: 'latent_image'},
    'MOSSImageControl': {1: 'negative'}, 'ComfyMathExpression': {1: 'amount'},
    'SeedVR2TemporalChunk': {1: 'temporal_overlap'}, 'SeedVR2Conditioning': {1: 'negative'},
    'RelayVSRConditioning': {1: 'latent_image'},
    **{name: {1: 'negative', 2: 'latent_image'} for name in (
        'WanImageToVideo', 'WanFirstLastFrameToVideo', 'WanSoundImageToVideo', 'Wan22FunControlToVideo',
        'WanFunInpaintToVideo', 'VOIDInpaintConditioning',
    )},
    'WanAnimateToVideo': {1: 'negative', 2: 'latent_image', 3: 'trim_amount', 4: 'batch_index'},
}


def _one(graph, node_type):
    (key,) = [key for key, node in graph.items() if node['class_type'] == node_type]
    return key


def _check_connected(graph, output='SaveVideo'):
    seen = set()

    def visit(key, active):
        assert key not in active
        if key in seen:
            return
        seen.add(key)
        for socket, link in graph[key]['inputs'].items():
            if not isinstance(link, list):
                continue
            producer, port = link
            assert producer in graph and type(port) is int and port >= 0
            if port:
                assert socket in SECONDARY[graph[producer]['class_type']][port].split()
            visit(producer, active | {key})

    visit(_one(graph, output), set())
    assert seen == set(graph)


@pytest.mark.parametrize('slug', ROLES)
def test_first_party_connections_media_and_models(slug, test_settings):
    meta = catalog()[slug]
    graph, mapping = meta['bundled_graph'], meta['param_mapping']
    _check_connected(graph, {'image': 'SaveImage', 'video': 'SaveVideo', 'model': 'SaveGLB'}[meta['category']])
    assert set(mapping) & MEDIA.keys() == set(ROLES[slug])
    loaders = set()
    for role in ROLES[slug]:
        (target,) = mapping[role]
        key, field = target.split('.', 1)
        assert graph[key]['class_type'] == MEDIA[role] and field in graph[key]['inputs']
        loaders.add(key)
    assert loaders == {k for k, node in graph.items() if node['class_type'] in MEDIA.values()}
    assert len(loaders) == len(ROLES[slug])
    for targets in mapping.values():
        for target in targets:
            key, field = target.split('.', 1)
            assert not isinstance(graph[key]['inputs'][field], list), target  # never overwrite a link
    assert {f"{item['folder']}/{item['name']}" for item in required_models(graph)} == set(meta['downloads'])
    assert len(model_plan([slug])) == len(meta['downloads'])


@pytest.mark.parametrize('slug', ['wan22-14b-s2v', 'wan22-14b-animate', 'wan22-5b-fun-control'])
def test_wan_source_is_trimmed_before_decoding_or_audio_encoding(slug, test_settings):
    meta = catalog()[slug]
    graph = deepcopy(meta['bundled_graph'])
    apply_param_mapping(graph, meta['param_mapping'], {'frames': 49, 'start_sec': 1.25})
    frames = _one(graph, 'PrimitiveInt')
    assert graph[frames]['inputs']['value'] == 49
    math = _one(graph, 'ComfyMathExpression')
    fps = graph[_one(graph, 'CreateVideo')]['inputs']['fps']
    assert graph[math]['inputs'] == {'expression': f'a / {fps}', 'values.a': [frames, 0]}
    if slug.endswith('s2v'):
        trim = _one(graph, 'TrimAudioDuration')
        assert graph[trim]['inputs']['start_index'] == 1.25
        for cls in ('AudioEncoderEncode', 'CreateVideo'):
            assert graph[_one(graph, cls)]['inputs']['audio'] == [trim, 0]
        assert graph[_one(graph, 'ImageFromBatch')]['inputs']['length'] == [frames, 0]
    else:
        trim = _one(graph, 'Video Slice')
        assert graph[trim]['inputs']['start_time'] == 1.25
        assert graph[_one(graph, 'GetVideoComponents')]['inputs']['video'] == [trim, 0]
    assert graph[trim]['inputs']['duration'] == [math, 0]


@pytest.mark.parametrize('mode,method', [('color', 'nearest-exact'), ('depth', 'bilinear')])
def test_moss_map_matches_latent_canvas(mode, method, test_settings):
    meta = catalog()['moss-control-' + mode]
    graph = deepcopy(meta['bundled_graph'])
    apply_param_mapping(graph, meta['param_mapping'], {'width': 640, 'height': 480})
    resize = _one(graph, 'ImageScale')
    assert graph[_one(graph, 'MOSSImageControl')]['inputs'][mode + '_map'] == [resize, 0]
    assert graph[resize]['inputs']['upscale_method'] == method
    for key in (resize, _one(graph, 'EmptyLatentImage')):
        assert (graph[key]['inputs']['width'], graph[key]['inputs']['height']) == (640, 480)


def test_void_removes_the_sam3_foreground_not_its_inverse(test_settings):
    graph = catalog()['void-remove']['bundled_graph']
    # SAM3 already emits 1 = object; VOIDQuadmaskPreprocess is for inverted raw quadmasks only.
    assert graph[_one(graph, 'VOIDInpaintConditioning')]['inputs']['quadmask'] == [_one(graph, 'SAM3_Detect'), 0]
    assert graph[_one(graph, 'VOIDWarpedNoise')]['inputs']['length'] == [_one(graph, 'GetImageSize'), 2]


@pytest.mark.parametrize('slug', sorted(POST_FILTERS))
def test_segment_boundaries_one_upload_one_save_and_filter_order(slug, test_settings):
    graph = deepcopy(catalog()[slug]['bundled_graph'])
    source, save = _one(graph, 'LoadVideo'), _one(graph, 'SaveVideo')
    chain = ['post-rife' if slug != 'post-rife' else 'post-film',
             'post-relayvsr-x2' if slug != 'post-relayvsr-x2' else 'post-relayvsr-x4']
    originals = [deepcopy(catalog()[stage]['bundled_graph']) for stage in chain]
    compose_video(graph, slug, {'duration_sec': 5.25, 'start_sec': 1.75, 'seed': 541}, chain, 2)
    _check_connected(graph)
    assert _one(graph, 'LoadVideo') == source
    concat = _one(graph, 'ConcatenateVideo')
    parts = graph[concat]['inputs']
    assert list(parts) == ['codec', 'videos.video0', 'videos.video1', 'videos.video2']
    for i, expected_duration in enumerate([2, 2, 1.25]):
        video_id, port = parts[f'videos.video{i}']
        assert video_id.startswith(f'seg{i}_') and port == 0
        components_id, audio_port = graph[video_id]['inputs']['audio']
        assert audio_port == 1
        trim_id, _ = graph[components_id]['inputs']['video']
        assert graph[trim_id]['inputs'] == {
            'video': [source, 0], 'start_time': 1.75 + i * 2, 'duration': expected_duration, 'strict_duration': True,
        }
    link = graph[save]['inputs']['video']
    for i in (1, 0):
        assert link[0].startswith(f'filter{i}_')
        components_id, _ = graph[link[0]]['inputs']['audio']
        link = graph[components_id]['inputs']['video']
        assert catalog()[chain[i]]['bundled_graph'] == originals[i]
    assert link == [concat, 0]
    last = {k: v for k, v in graph.items() if k.startswith('filter1_')}
    assert last[_one(last, 'KSampler')]['inputs']['seed'] == 541


@pytest.mark.parametrize('invalid', [None, 'clip.mp4', ['missing', 0], ['99', 0], ['93', -1], ['93', True]])
def test_unconnected_or_invalid_save_video_fails_cleanly(invalid, test_settings):
    graph = deepcopy(catalog()['wan22-5b-t2v']['bundled_graph'])
    graph[_one(graph, 'SaveVideo')]['inputs']['video'] = invalid
    with pytest.raises(WorkflowBuildError, match='SaveVideo'):
        compose_video(graph, 'wan22-5b-t2v', {}, ['post-film'], None)


def test_generator_chain_stays_in_memory_without_reencoding_empty_trims(test_settings):
    slug = 'wan22-5b-t2v'
    graph = deepcopy(catalog()[slug]['bundled_graph'])
    upstream = graph[_one(graph, 'SaveVideo')]['inputs']['video']
    compose_video(graph, slug, {}, ['post-seedvr2-3b-int8', 'post-film', 'post-relayvsr-x2'], None)
    _check_connected(graph)
    assert not any(n['class_type'] in ('LoadVideo', 'Video Slice') for n in graph.values())
    first = {k: v for k, v in graph.items() if k.startswith('filter0_')}
    assert first[_one(first, 'GetVideoComponents')]['inputs']['video'] == upstream


def test_segment_exact_limit_and_passthrough(test_settings):
    graph = deepcopy(catalog()['post-rife']['bundled_graph'])
    assert compose_video(graph, 'post-rife', {}, [], None) == []
    assert graph == catalog()['post-rife']['bundled_graph']
    compose_video(graph, 'post-rife', {'duration_sec': 64}, [], 2)
    parts = graph[_one(graph, 'ConcatenateVideo')]['inputs']
    assert list(parts)[1:] == [f'videos.video{i}' for i in range(32)]
    _check_connected(graph)


@pytest.mark.parametrize('slug,params,chain,segment', [
    ('post-film', {}, [], 2), ('post-film', {'duration_sec': 0}, [], 1),
    ('post-film', {'duration_sec': 32.01}, [], 1), ('post-film', {'duration_sec': 2, 'start_sec': 100000}, [], 1),
    ('post-film', {'duration_sec': 3}, [], 0), ('wan22-5b-i2v', {'duration_sec': 1}, [], 1),
    ('post-film', {}, ['post-sam3'], None), ('post-film', {}, ['post-rife', 'post-rife'], None),
    ('post-film', {}, sorted(POST_FILTERS)[:4], None), ('birefnet-v2', {}, ['post-film'], None),
])
def test_invalid_pipeline_requests_fail_before_graph_mutation(slug, params, chain, segment, test_settings):
    graph = deepcopy(catalog()[slug]['bundled_graph'])
    with pytest.raises(WorkflowBuildError):
        compose_video(graph, slug, params, chain, segment)
    assert graph == catalog()[slug]['bundled_graph']
