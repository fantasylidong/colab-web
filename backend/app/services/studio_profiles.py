"""Studio model plans come from the distribution, never from user-imported graphs or URLs."""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from ..config import get_settings
from ..schemas import NotebookInfo
from .studio_library import MODEL_LOADER_INPUTS, bundle_digest, load_bundled_workflows, required_models

STATION = "ComfyUI_PRO6000_Video_Studio"
EXTRA_PLUGINS = {
    "Lakonik/ComfyUI-piFlow": "f259c78d494b16536626617104383ec0d88c0960",
    "kijai/ComfyUI-MMAudio": "8eaeb72edc3aaf2059b57f2d96a1f6f689f19ae2",
}
GATED_REPOS = {
    'Lightricks/LTX-2.5', 'Lightricks/LTX-2.3-22b-IC-LoRA-In-Outpainting',
    'Lightricks/LTX-2.3-22b-IC-LoRA-Ingredients',
}
STATION_PLUGINS = {
    'Lightricks/ComfyUI-LTXVideo': 'INSTALL_LTX_VIDEO_NODE',
    'kijai/ComfyUI-KJNodes': 'INSTALL_KJNODES',
    'Kosinkadink/ComfyUI-VideoHelperSuite': 'INSTALL_VIDEO_HELPER_SUITE',
}
HF_FILE = re.compile(r"https://huggingface\.co/([\w.-]+/[\w.-]+)/resolve/main/([\w./+-]+\.safetensors)")
POST_FILTERS = {"post-seedvr2-3b-int8", "post-relayvsr-x2", "post-relayvsr-x4", "post-rife", "post-film"}


def dimension_step(slug: str, engine: str) -> int:
    if engine == "ltx25":
        return 32 if any(x in slug for x in ("-single-", "-flf2v-", "-ingredients-")) else 64
    return 32 if engine in {"pi_h3", "h3_pose", "minimax_h3", "wan22"} else 16


@lru_cache(maxsize=4)
def _catalog(directory: Path) -> dict[str, dict[str, Any]]:
    result = {}
    for meta in load_bundled_workflows(directory):
        if meta["source"] != "colab-web":
            continue
        slug = meta["slug"]
        models = required_models(meta["bundled_graph"])
        downloads = dict(meta["downloads"])
        plugins = list(meta["plugins"])
        if meta["engine_family"] == "ltx25":
            for model in models:
                key = f"{model['folder']}/{model['name']}"
                if model['folder'] != 'loras':
                    downloads.setdefault(key, 'https://huggingface.co/Lightricks/LTX-2.5/resolve/main/' + key)
            if any(term in slug for term in ('motion-track', 'ingredients', 'inpaint', 'outpaint', 'union-control', 't2a')):
                plugins.append('Lightricks/ComfyUI-LTXVideo')
            if 'outpaint' in slug:
                plugins.append('kijai/ComfyUI-KJNodes')
        result[slug] = {**meta, 'downloads': downloads, 'plugins': list(dict.fromkeys(plugins)),
                        'digest': bundle_digest(meta['bundled_graph'], meta['param_mapping'])}
    return result


def catalog() -> dict[str, dict[str, Any]]:
    return _catalog(get_settings().studio_workflows_dir)


# A composed run exercises neither the standalone video loader nor the standalone trim.
# Report it separately from end-to-end tests of an individual template.
VERIFIED_RUNS = {
    'ltx25-t2v-distilled-int8': ['L4'],
    'ltx25-i2v-distilled-int8': ['L4'],
    'ltx25-t2v-single-int8': ['A100'],
    'ltx25-i2v-single-int8': ['A100'],
    'ltx25-flf2v-int8': ['A100'],
    'flux2-klein-4b-t2i': ['L4'],
    'z-image-turbo-int8': ['L4'],
    'qwen-edit-2511-int8': ['L4'],
    'birefnet-v2': ['L4'],
    'post-rife': ['T4'],
    'post-film': ['T4'],
    'post-relayvsr-x2': ['T4'],
    'post-relayvsr-x4': ['T4'],
    'post-seedvr2-3b-int8': ['T4'],
    'audio-ace-step-15-turbo': ['L4'],
    'audio-mmaudio-44k-video': ['L4'],
    'hunyuan3d-2': ['L4'],
    'pih3-15-dwd-2step-int8': ['L4'],
    'pih3-15-dwd-4step-int8': ['L4'],
}
VERIFIED_CHAINS = {
    ('wan22-5b-t2v', 'post-film'): 'G4 实测：Wan 2.2 5B 文生视频 → FILM 2×（仅验证此组合）',
}


def preparation(slug: str, digest: str) -> dict[str, Any]:
    meta = catalog().get(slug)
    if not meta or digest != meta['digest']:
        return {}
    return {
        'plugins': meta['plugins'], 'extra_plugins': [p for p in meta['plugins'] if p in EXTRA_PLUGINS],
        'precision_pair': slug.startswith('ltx25-') and all(
            slug.rsplit('-', 1)[0] + suffix in catalog() for suffix in ('-bf16', '-int8')
        ),
        'size_step': dimension_step(slug, meta['engine_family']),
        'verified_on': VERIFIED_RUNS.get(slug, []),
        'verified_chains': [label for chain, label in VERIFIED_CHAINS.items() if slug in chain],
        't4_candidate': t4_candidate(slug),
        'gated_repos': sorted({match[1] for url in meta['downloads'].values()
                               if (match := HF_FILE.fullmatch(url)) and match[1] in GATED_REPOS}),
    }


def t4_candidate(slug: str) -> bool:
    # Only short, low-resolution clips were tested on T4; don't infer support from a chain.
    if slug in POST_FILTERS:
        return 'T4' in VERIFIED_RUNS.get(slug, [])
    return slug.startswith(('flux2-klein-', 'z-image-', 'birefnet-', 'audio-ace-'))


def precision_slug(slug: str, gpu: str, vram_mb: int | None = None, variant: str = '') -> str:
    if not slug.startswith('ltx25-'):
        return slug
    if gpu in {'T4', 'CPU'}:
        raise ValueError('LTX 自动选型最低使用 L4；T4 建议使用轻量图片或补帧任务。')
    bf16 = vram_mb >= 70000 if vram_mb else gpu in {'G4', 'H100'}
    if variant:
        if not variant.startswith(('distilled-bf16', 'distilled-int8')):
            raise ValueError('所选 LTX 工作流要求 Distilled 权重，不能使用 Dev。')
        bf16 = variant.startswith('distilled-bf16')
    target = slug.rsplit('-', 1)[0] + ('-bf16' if bf16 else '-int8')
    return target if target in catalog() else slug


def model_plan(slugs: list[str]) -> list[tuple]:
    """Exact repository paths for the external video station's existing HF download loop."""
    jobs = {}
    for slug in slugs:
        meta = catalog().get(slug)
        if not meta:
            raise ValueError(f'不支持自动准备该工作流：{slug}')
        for m in required_models(meta['bundled_graph']):
            folder, name = m['folder'], m['name']
            key = f'{folder}/{name}'
            match = HF_FILE.fullmatch(meta['downloads'].get(key, ''))
            if (not match or match[2].split('/')[-1] != name
                    or any(part in {'', '.', '..'} for part in (match[1] + '/' + match[2]).split('/'))):
                raise ValueError(f'未找到已核对的模型地址：{key}')
            job = ([match[1]], match[2], [match[2]], folder, name, False)
            if key in jobs and jobs[key] != job:
                raise ValueError(f'模型文件来源冲突：{key}')
            jobs[key] = job
    return list(jobs.values())


def station_params(nb: NotebookInfo, slugs: list[str], params: dict, mount_drive: bool) -> dict:
    """Set defaults for this launch only, not the user's standalone notebook preset."""
    if nb.id != STATION or nb.service_type != 'comfyui' or nb.startup_cells != [1, 2, 3, 4, 6]:
        raise ValueError('工作流准备仅适用于受支持版本的 ComfyUI 视频工作站')
    model_plan(slugs)
    plugins = {p for slug in slugs for p in catalog()[slug]['plugins']}
    required = {STATION_PLUGINS[p] for p in plugins if p in STATION_PLUGINS}
    result = dict(params)
    for field in nb.params:
        if field.cell_index == 4 and field.name.startswith('DOWNLOAD_'):
            result[field.name] = False
        if field.cell_index == 3 and field.name.startswith('INSTALL_'):
            # Don't enable unrelated custom nodes for a native graph. An explicit opt-out
            # can also mean the user already installed the node in their Drive snapshot.
            result.setdefault(field.name, field.name in required)
    if not mount_drive:
        result.update(CACHE_MODELS_ON_DRIVE=False, ENABLE_ENV_SNAPSHOT=False)
    result['SYNC_OFFICIAL_WORKFLOWS'] = False
    return result


def patch_local_storage(lines: list[str]) -> list[str]:
    """Don't create a fake Drive tree or report persistent outputs on a temporary SSD."""
    source = ''.join(lines)
    root = 'drive_root = Path("/content/drive/MyDrive") / DRIVE_ROOT_FOLDER.strip("/")'
    if root not in source:
        raise ValueError('视频站存储单元版本不匹配，无法使用临时 SSD')
    source = source.replace(root, 'drive_root = Path("/content/colab-web-studio")', 1)
    source = source.replace('shutil.disk_usage("/content/drive/MyDrive")', 'shutil.disk_usage(drive_root)')
    source = source.replace('Google Drive 挂载并初始化完成', '临时 SSD 已初始化，停机后本机文件将被清除')
    source = source.replace('Google Drive 剩余空间', '临时 SSD 剩余空间')
    return source.splitlines(keepends=True)


def patch_downloads(lines: list[str], slugs: list[str]) -> list[str]:
    source = ''.join(lines)
    start = '\ntasks = []'
    marker = '\ndeduped = []'
    listing = '\n    chosen_repo = None'
    download = '\n    dest_dir = storage_models_root / target_subdir'
    credential = '\ntoken = HF_TOKEN.strip()'
    markers = [credential, listing, download, start, marker, 'resolve_and_download(*args)']
    if (any(source.count(s) != 1 for s in markers)
            or sorted(markers, key=source.index) != markers):
        raise ValueError('视频站下载单元版本不匹配，已停止模型准备')
    # Keep the station's authenticated hf_hub_download, cache and preheat code, but
    # skip remote repo enumeration/fuzzy matching for our exact, allowlisted paths.
    source = (source[:source.index(listing)] + '\n    chosen_repo, chosen_path = repo_candidates[0], exact_path\n'
              + source[source.index(download):])
    # An explicitly injected Vault token wins over a stale Colab secret. Leave the
    # original Colab/userdata and Hugging Face login fallback intact.
    source = source.replace(credential, '\ntoken = os.environ.get("HF_TOKEN", "").strip()', 1)
    setup = f'''
_cw_models = {model_plan(slugs)!r}
for _job in _cw_models:
    _dir = _job[3]
    _dest = storage_models_root / _dir
    _dest.mkdir(parents=True, exist_ok=True)
    _local = comfy_models_root / _dir
    if cache_on_drive and drive_model_mode != 'ssd_preheat' and not _local.exists() and not _local.is_symlink():
        _local.symlink_to(_dest, target_is_directory=True)
    _cached = _dest / _job[4]
    if _job[0][0] in {sorted(GATED_REPOS)!r} and not token and not (_cached.is_file() and _cached.stat().st_size > 1024 * 1024):
        raise_gated_repo_help(_job[0][0])
tasks = _cw_models
'''
    source = source[:source.index(start)] + setup + source[source.index(marker):]
    source += '''
_cw_model_bytes = 0
for _job in _cw_models:
    _dir, _name = _job[3], _job[4]
    _file = storage_models_root / _dir / _name
    if not _file.is_file():
        raise FileNotFoundError(_name)
    _cw_model_bytes += _file.stat().st_size
    _target = comfy_models_root / _dir / _name
    if not _target.exists():
        _target.parent.mkdir(parents=True, exist_ok=True)
        _target.symlink_to(_file)
colab_web_emit('studio_models_ready', model_bytes=_cw_model_bytes)
'''
    return source.splitlines(keepends=True)


def extra_plugins(slugs: list[str]) -> dict[str, str]:
    selected = {p for slug in slugs for p in catalog()[slug]['plugins']}
    return {p: rev for p, rev in EXTRA_PLUGINS.items() if p in selected}


def plugin_setup(slugs: list[str]) -> list[str]:
    # Only explicit opt-in on the launch request, only these pinned repositories. No URLs from the API.
    repos = extra_plugins(slugs)
    if not repos:
        return []
    return f'''
import sys, subprocess, tempfile, shutil
from pathlib import Path
for _repo, _rev in {repos!r}.items():
    _root = Path(cfg['comfy_dir']) / 'custom_nodes'
    _dest = _root / _repo.split('/')[1]
    if _dest.exists():
        print('Studio: keeping existing plugin', _dest.name)
        continue
    with tempfile.TemporaryDirectory() as _tmp:
        _checkout = Path(_tmp) / 'plugin'
        subprocess.run(['git', 'init', '-q', str(_checkout)], check=True)
        subprocess.run(['git', '-C', str(_checkout), 'fetch', '--depth=1', 'https://github.com/' + _repo + '.git', _rev], check=True)
        subprocess.run(['git', '-C', str(_checkout), 'checkout', '--detach', _rev], check=True)
        if (_checkout / 'requirements.txt').is_file():
            pip_install_safe_requirements(_checkout / 'requirements.txt')
        shutil.move(str(_checkout), str(_dest))
'''.splitlines(keepends=True)


def missing_models(graph: dict, info: dict) -> list[str]:
    """Only declare a file missing when the server actually supplied an enumeration."""
    missing = []
    for node in graph.values():
        cls = node.get('class_type')
        schema = info.get(cls, {}).get('input', {})
        for key, folder in MODEL_LOADER_INPUTS.get(cls, {}).items():
            value = node['inputs'].get(key)
            spec = schema.get('required', {}).get(key) or schema.get('optional', {}).get(key)
            if not isinstance(value, str) or not isinstance(spec, (list, tuple)) or not spec:
                continue
            choices = spec[0] if isinstance(spec[0], list) else None
            if spec[0] == 'COMBO' and len(spec) > 1 and isinstance(spec[1], dict):
                choices = spec[1].get('options')
            if isinstance(choices, list) and value not in choices:
                missing.append(f'{folder}/{value}')
    return missing
