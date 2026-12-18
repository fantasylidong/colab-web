"""Compose native VIDEO nodes without a round-trip through /view or another upload."""
from __future__ import annotations

import copy
import math
from typing import Any

from .studio_library import WorkflowBuildError, apply_param_mapping
from .studio_profiles import POST_FILTERS, catalog


def _single(graph: dict, cls: str) -> str:
    ids = [key for key, node in graph.items() if isinstance(node, dict) and node.get('class_type') == cls]
    if len(ids) != 1:
        raise WorkflowBuildError(f'串联要求一个 {cls} 节点，实际为 {len(ids)}')
    return ids[0]


def _video_link(graph: dict, save: str) -> list:
    inputs = graph[save].get('inputs')
    link = inputs.get('video') if isinstance(inputs, dict) else None
    if not (isinstance(link, list) and len(link) == 2 and type(link[0]) in (str, int)
            and str(link[0]) != save and str(link[0]) in graph and type(link[1]) is int and link[1] >= 0):
        raise WorkflowBuildError('SaveVideo 未连接有效的视频输出')
    return [str(link[0]), link[1]]


def _insert(graph: dict, source: list, branch: dict, prefix: str, *, window: tuple[float, float] | None = None) -> list:
    """Wire a trusted postprocessor into the graph and return its unsaved VIDEO link."""
    load = _single(branch, 'LoadVideo')
    save = _single(branch, 'SaveVideo')
    trim = _single(branch, 'Video Slice')
    output, port = _video_link(branch, save)
    # A no-op slice on VideoFromComponents still converts it into an encoded video file.
    # Bypass it on full-clip stages: only the standalone segment needs a trim operation.
    replace = {load} if window else {load, trim}
    for key, node in branch.items():
        if key == save or key in replace:
            continue
        if prefix + key in graph:
            raise WorkflowBuildError('后处理节点名称冲突')
        next_node = copy.deepcopy(node)
        if key == trim and window:
            next_node['inputs'].update(start_time=window[0], duration=window[1], strict_duration=True)
        for name, link in next_node['inputs'].items():
            if isinstance(link, list) and len(link) == 2 and link[0] in branch:
                next_node['inputs'][name] = source if link[0] in replace else [prefix + link[0], link[1]]
        graph[prefix + key] = next_node
    return [prefix + output, port]


def compose_video(graph: dict, slug: str, params: dict[str, Any], chain: list[str], segment: int | None) -> list[str]:
    if not chain and segment is None:
        return []
    if len(chain) > 3 or not set(chain) <= POST_FILTERS or len(set(chain)) != len(chain):
        raise WorkflowBuildError('最多串联三个不同的超分或补帧工作流')
    save = _single(graph, 'SaveVideo')
    output = _video_link(graph, save)
    notes = []
    if segment is not None:
        duration = params.get('duration_sec') or 0
        start = params.get('start_sec') or 0
        if slug not in POST_FILTERS or not 1 <= segment <= 120 or not 0 < duration <= 1000:
            raise WorkflowBuildError('分段仅支持独立补帧或超分，请填写总时长和 1–120 秒的分段时长')
        count = math.ceil(duration / segment)
        if count > 32:
            raise WorkflowBuildError('每次最多处理 32 段，请增大分段时长或缩短总时长')
        if not 0 <= start <= 100000 - (count - 1) * segment:
            raise WorkflowBuildError('每段起点须在 0–100000 秒之间')
        source = _single(graph, 'LoadVideo')
        branch = dict(graph)
        graph.clear()
        graph.update({source: branch[source], save: branch[save]})
        parts = {'codec': 'auto'}
        for i in range(count):
            window = (start + i * segment, min(segment, duration - i * segment))
            parts[f'videos.video{i}'] = _insert(graph, [source, 0], branch, f'seg{i}_', window=window)
        graph['joined'] = {'class_type': 'ConcatenateVideo', 'inputs': parts}
        output = ['joined', 0]
        notes.append(f'按 {segment} 秒分为 {count} 段，原生合并后导出；段落边界独立采样，源视频须覆盖全部时段')
    for i, stage in enumerate(chain):
        meta = catalog()[stage]
        branch = copy.deepcopy(meta['bundled_graph'])
        apply_param_mapping(branch, meta['param_mapping'], {'seed': params.get('seed')})
        output = _insert(graph, output, branch, f'filter{i}_')
        notes.append(f'串联：{meta["name"]}')
    graph[save]['inputs']['video'] = output
    return notes
