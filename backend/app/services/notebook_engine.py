from __future__ import annotations

import ast
import copy
import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from ..config import get_settings
from . import studio_profiles
from ..schemas import NotebookActionInfo, NotebookInfo, NotebookParamField

logger = logging.getLogger(__name__)

DEFAULT_CU_RATES: Dict[str, float] = {
    "H100": 18.0,
    "G4": 8.7,
    "A100": 10.6,
    "L4": 4.8,
    "T4": 1.9,
    "CPU": 0.1,
}

PARAM_LINE_RE = re.compile(
    r"^(?P<indent>[ \t]*)(?P<var>[A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?P<default>.+?)\s*#\s*@param\b(?P<spec>.*)$"
)
TITLE_LINE_RE = re.compile(r"^\s*#\s*@title\s+(?P<title>.+?)(?:\s*\{[^}]*\})?\s*$")
MARKDOWN_LINE_RE = re.compile(r"^\s*#\s*@markdown\s*(?P<md>.*)$")
TYPE_OPTION_RE = re.compile(r"""\btype\s*:\s*["']([A-Za-z0-9_-]+)["']""")
DRIVE_MOUNT_RE = re.compile(
    r"^(?P<indent>[ \t]*)drive\.mount\((?P<args>.*)\)(?P<trailing>\s*(?:#.*)?)$"
)


def _extract_balanced(text: str, open_ch: str, close_ch: str) -> Optional[Tuple[str, str]]:
    """Extract the first balanced bracketed expression respecting quotes; returns (expr, remainder)."""
    start = text.find(open_ch)
    if start == -1:
        return None
    depth = 0
    in_quote: Optional[str] = None
    escaped = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_quote:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_quote:
                in_quote = None
            continue
        if ch in ("'", '"'):
            in_quote = ch
        elif ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                expr = text[start : idx + 1]
                remainder = (text[:start] + " " + text[idx + 1 :]).strip()
                return expr, remainder
    return None


def _parse_python_literal(raw: str) -> Any:
    cleaned = raw.strip()
    try:
        return ast.literal_eval(cleaned)
    except Exception:
        return cleaned


def _parse_param_spec(default_raw: str, spec_raw: str) -> Tuple[str, Any, List[Any]]:
    default_val = _parse_python_literal(default_raw)
    spec = spec_raw.strip()
    choices: List[Any] = []

    extracted_list = _extract_balanced(spec, "[", "]")
    if extracted_list is not None:
        list_expr, spec = extracted_list
        parsed_choices: Any = None
        try:
            parsed_choices = json.loads(list_expr)
        except Exception:
            try:
                parsed_choices = ast.literal_eval(list_expr)
            except Exception:
                parsed_choices = None
        if isinstance(parsed_choices, list):
            choices = parsed_choices

    raw_type = ""
    extracted_opts = _extract_balanced(spec, "{", "}")
    if extracted_opts is not None:
        opts_expr, _ = extracted_opts
        type_match = TYPE_OPTION_RE.search(opts_expr)
        if type_match:
            raw_type = type_match.group(1).strip().lower()

    if choices:
        param_type = "choice"
    elif raw_type == "string":
        param_type = "string"
    elif raw_type == "integer":
        param_type = "integer"
    elif raw_type in ("number", "slider"):
        param_type = "number"
    elif raw_type == "boolean":
        param_type = "boolean"
    elif raw_type == "raw":
        param_type = "raw"
    else:
        if isinstance(default_val, bool):
            param_type = "boolean"
        elif isinstance(default_val, int):
            param_type = "integer"
        elif isinstance(default_val, float):
            param_type = "number"
        elif isinstance(default_val, str):
            param_type = "string"
        else:
            param_type = "raw"

    return param_type, default_val, choices


def _format_param_value(value: Any, param_type: str, default_val: Any) -> str:
    if value is None:
        return "None"

    if param_type == "boolean" or isinstance(value, bool):
        if isinstance(value, bool):
            return "True" if value else "False"
        if isinstance(value, str):
            return "True" if value.strip().lower() in ("true", "1", "yes", "on") else "False"
        return "True" if bool(value) else "False"

    if param_type == "integer":
        try:
            return str(int(value))
        except (TypeError, ValueError):
            pass

    if param_type == "number":
        try:
            return repr(float(value))
        except (TypeError, ValueError):
            pass

    if param_type == "choice":
        if isinstance(default_val, (int, float)) and not isinstance(default_val, bool):
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return repr(value)
            if isinstance(value, str):
                try:
                    return str(int(value)) if isinstance(default_val, int) else repr(float(value))
                except ValueError:
                    pass
        if isinstance(value, str):
            return json.dumps(value, ensure_ascii=False)
        return repr(value)

    if param_type == "string" or isinstance(value, str):
        return json.dumps(str(value), ensure_ascii=False)

    if isinstance(value, (int, float)):
        return repr(value)

    return repr(value)


def _cell_source_lines(cell: Dict[str, Any]) -> List[str]:
    source = cell.get("source", [])
    if isinstance(source, str):
        return source.splitlines(keepends=True)
    if isinstance(source, list):
        return [str(line) for line in source]
    return []


def _infer_service_type(filename: str) -> str:
    low = filename.lower()
    if "comfy" in low:
        return "comfyui"
    if "vllm" in low:
        return "vllm"
    if "ollama" in low:
        return "ollama"
    if "llama" in low or "gguf" in low:
        return "llamacpp"
    if "speaches" in low or "whisper" in low:
        return "speaches"
    if "infinity" in low:
        return "infinity"
    if "xinference" in low:
        return "xinference"
    return "generic"


# Fallback capabilities when manifests.yaml does not declare them explicitly.
DEFAULT_CAPABILITIES: Dict[str, List[str]] = {
    "comfyui": ["image", "video"],
    "vllm": ["chat", "completions", "anthropic", "responses", "vision", "tools"],
    "llamacpp": ["chat", "completions", "anthropic", "vision", "tools", "embeddings"],
    "ollama": ["chat", "completions", "anthropic", "vision", "tools", "embeddings"],
    "speaches": ["stt", "tts"],
    "infinity": ["embeddings", "rerank"],
    "xinference": ["chat", "vision", "embeddings", "rerank", "image", "stt", "tts"],
}


def _resolve_capabilities(raw: Any, service_type: str) -> List[str]:
    if isinstance(raw, list):
        seen: List[str] = []
        for item in raw:
            cap = str(item).strip().lower()
            if cap and cap not in seen:
                seen.append(cap)
        return seen
    return list(DEFAULT_CAPABILITIES.get(service_type, []))


def _clean_markdown_text(text: str) -> str:
    cleaned = re.sub(r"^\s*>\s*", "", text).strip()
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned)
    cleaned = re.sub(r"\*\*([^*]+)\*\*", r"\1", cleaned)
    cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def _extract_intro_title_and_desc(cells: List[Dict[str, Any]], fallback_title: str) -> Tuple[str, str]:
    title = fallback_title
    desc_lines: List[str] = []
    if cells and cells[0].get("cell_type") == "markdown":
        for raw_line in _cell_source_lines(cells[0]):
            line = raw_line.strip()
            if not line:
                if desc_lines:
                    break
                continue
            if line.startswith("#"):
                if title == fallback_title:
                    heading = line.lstrip("#").strip()
                    if heading:
                        title = heading
                continue
            if line.startswith(">") or line.startswith("*") or line.startswith("-"):
                continue
            desc_lines.append(line)
            if len(" ".join(desc_lines)) >= 200:
                break
    description = " ".join(desc_lines).strip()
    if len(description) > 240:
        description = description[:237].rstrip() + "..."
    return title, description


def _managed_comfy_launch(lines: List[str]) -> List[str]:
    """Adapt the external video station's interactive launcher, never the source notebook.

    Its stdout loop returns only *after* ComfyUI stops. Colab Web needs the opposite:
    start the same command, wait for HTTP readiness, then return so SSH can connect.
    The control plane already provides ingress and owns the runtime's idle timer.
    """
    source = "".join(lines)
    if "rc = comfy_proc.wait()" not in source:
        return lines
    setup, marker, rest = source.partition("\nmethod = ACCESS_METHOD.split(")
    _, cmd, rest = rest.partition("\ncomfy_cmd = [")
    options, end, _ = rest.partition("\ndef get_public_ipv4(")
    if not (marker and cmd and end):
        raise ValueError("Unrecognized ComfyUI foreground launcher; check the video station notebook version")
    # Keep model paths, cleanup and all notebook-specific CLI flags, but not the interactive
    # tunnel, stdout reader or auto-unassign loop. A pipe with no reader can block inference.
    launch = """
_cw_log = Path("/tmp/colab_web_comfyui.log")
print("[Colab Web] Starting ComfyUI:", " ".join(comfy_cmd), flush=True)
with _cw_log.open("w") as _log:
    comfy_proc = subprocess.Popen(comfy_cmd, cwd=str(comfy_dir), stdin=subprocess.DEVNULL,
                                  stdout=_log, stderr=subprocess.STDOUT, start_new_session=True)
_cw_deadline = time.monotonic() + 300
while True:
    if comfy_proc.poll() is not None:
        print(_cw_log.read_text(errors="replace")[-2000:])
        raise RuntimeError(f"ComfyUI exited before startup (exit={comfy_proc.returncode})")
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/system_stats", timeout=2) as _resp:
            if _resp.status == 200 and "system" in json.load(_resp):
                break
    except (OSError, ValueError):
        pass
    if time.monotonic() >= _cw_deadline:
        comfy_proc.terminate()
        raise TimeoutError(f"ComfyUI did not become ready on port {PORT} within 300s; see {_cw_log}")
    time.sleep(1)
print(f"[Colab Web] ComfyUI ready on port {PORT}", flush=True)
"""
    return (setup + cmd + options + launch).splitlines(keepends=True)


class NotebookEngine:
    """Discovers, inspects, uploads, and non-destructively patches Colab .ipynb notebooks."""

    def _load_manifests(self) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, float]]:
        settings = get_settings()
        cu_rates = dict(DEFAULT_CU_RATES)
        notebooks_meta: Dict[str, Dict[str, Any]] = {}

        manifest_file = settings.manifests_path
        if manifest_file.exists():
            try:
                raw = yaml.safe_load(manifest_file.read_text(encoding="utf-8")) or {}
                if isinstance(raw, dict):
                    raw_rates = raw.get("cu_rates_per_hour")
                    if isinstance(raw_rates, dict):
                        for k, v in raw_rates.items():
                            try:
                                cu_rates[str(k).strip().upper()] = float(v)
                            except (TypeError, ValueError):
                                continue
                    raw_nbs = raw.get("notebooks")
                    if isinstance(raw_nbs, dict):
                        for fname, meta in raw_nbs.items():
                            if isinstance(meta, dict):
                                notebooks_meta[str(fname)] = meta
            except Exception as exc:
                logger.warning("Failed to load manifests.yaml from %s: %s", manifest_file, exc)

        return notebooks_meta, cu_rates

    def estimate_cu_rate(self, gpu_type: str) -> float:
        _, cu_rates = self._load_manifests()
        key = (gpu_type or "T4").strip().upper()
        return cu_rates.get(key, 1.9)

    def _parse_notebook_file(
        self,
        path: Path,
        manifests: Dict[str, Dict[str, Any]],
    ) -> NotebookInfo:
        raw_text = path.read_text(encoding="utf-8")
        data = json.loads(raw_text)
        if not isinstance(data, dict) or not isinstance(data.get("cells"), list):
            raise ValueError(f"Invalid notebook structure in {path}")

        cells: List[Dict[str, Any]] = data["cells"]
        params: List[NotebookParamField] = []
        code_cell_indices: List[int] = []

        for cell_idx, cell in enumerate(cells):
            if not isinstance(cell, dict):
                continue
            if cell.get("cell_type") != "code":
                continue
            code_cell_indices.append(cell_idx)
            section = ""
            pending_desc: List[str] = []

            for raw_line in _cell_source_lines(cell):
                line = raw_line.rstrip("\r\n")
                title_match = TITLE_LINE_RE.match(line)
                if title_match:
                    section = title_match.group("title").strip()
                    pending_desc = []
                    continue

                md_match = MARKDOWN_LINE_RE.match(line)
                if md_match:
                    md_text = _clean_markdown_text(md_match.group("md").strip().lstrip("#").strip())
                    if md_text and md_text != "---":
                        pending_desc.append(md_text)
                    continue

                param_match = PARAM_LINE_RE.match(line)
                if param_match:
                    var_name = param_match.group("var")
                    default_raw = param_match.group("default")
                    spec_raw = param_match.group("spec")
                    param_type, default_val, choices = _parse_param_spec(default_raw, spec_raw)
                    description = " ".join(pending_desc).strip()
                    if len(description) > 280:
                        description = description[:277].rstrip() + "..."
                    params.append(
                        NotebookParamField(
                            name=var_name,
                            cell_index=cell_idx,
                            param_type=param_type,
                            default=default_val,
                            choices=choices,
                            section=section,
                            description=description,
                        )
                    )
                    pending_desc = []
                    continue

                if line.strip() and not line.strip().startswith("#"):
                    pending_desc = []

        filename = path.name
        stem = path.stem
        manifest = manifests.get(filename) or manifests.get(stem) or {}

        fallback_title = stem.replace("_", " ").replace("-", " ")
        inferred_title, inferred_desc = _extract_intro_title_and_desc(cells, fallback_title)

        default_port = 8000
        for pf in params:
            if pf.name == "PORT" and isinstance(pf.default, int):
                default_port = pf.default
                break

        raw_startup = manifest.get("startup_cells")
        if isinstance(raw_startup, list) and all(isinstance(i, int) for i in raw_startup):
            startup_cells = [i for i in raw_startup if 0 <= i < len(cells)]
        else:
            startup_cells = code_cell_indices

        raw_actions = manifest.get("actions")
        actions: List[NotebookActionInfo] = []
        if isinstance(raw_actions, list):
            for item in raw_actions:
                if not isinstance(item, dict) or not item.get("name"):
                    continue
                raw_cells = item.get("cells") or []
                valid_cells = [
                    int(c) for c in raw_cells if isinstance(c, int) and 0 <= c < len(cells)
                ]
                raw_defaults = item.get("default_params")
                raw_exposed = item.get("exposed_params")
                actions.append(
                    NotebookActionInfo(
                        name=str(item["name"]).strip(),
                        label=str(item.get("label") or item["name"]).strip(),
                        description=str(item.get("description") or "").strip(),
                        cells=valid_cells,
                        default_params=dict(raw_defaults) if isinstance(raw_defaults, dict) else {},
                        exposed_params=[str(p) for p in raw_exposed] if isinstance(raw_exposed, list) else [],
                    )
                )

        known_params = {pf.name for pf in params}
        gpu_params: Dict[str, Dict[str, Any]] = {}
        raw_gpu_params = manifest.get("gpu_params")
        if isinstance(raw_gpu_params, dict):
            for gpu, values in raw_gpu_params.items():
                if isinstance(values, dict):
                    gpu_params[str(gpu).strip().upper()] = {
                        str(k): v for k, v in values.items() if str(k) in known_params
                    }

        service_type = str(manifest.get("service_type") or _infer_service_type(filename))
        return NotebookInfo(
            id=stem,
            filename=filename,
            title=str(manifest.get("title") or inferred_title),
            description=str(manifest.get("description") or inferred_desc or f"Colab Notebook ({filename})"),
            path=str(path.resolve()),
            service_type=service_type,
            capabilities=_resolve_capabilities(manifest.get("capabilities"), service_type),
            default_gpu=str(manifest.get("default_gpu") or "T4"),
            default_port=int(manifest.get("default_port") or default_port),
            health_path=str(manifest.get("health_path") or "/health"),
            requires_drive=bool(manifest.get("requires_drive", False)),
            startup_cells=startup_cells,
            cell_count=len(cells),
            params=params,
            actions=actions,
            gpu_params=gpu_params,
        )

    def list_notebooks(self) -> List[NotebookInfo]:
        settings = get_settings()
        manifests, _ = self._load_manifests()
        manifest_order = {name: idx for idx, name in enumerate(manifests.keys())}

        seen_filenames: set[str] = set()
        discovered: List[NotebookInfo] = []

        for search_dir in settings.notebook_search_dirs:
            if not search_dir.exists() or not search_dir.is_dir():
                continue
            for ipynb_path in sorted(search_dir.glob("*.ipynb"), key=lambda p: p.name.lower()):
                if not ipynb_path.is_file():
                    continue
                if ipynb_path.name in seen_filenames:
                    continue
                try:
                    info = self._parse_notebook_file(ipynb_path, manifests)
                except Exception as exc:
                    logger.warning("Skipping unreadable notebook %s: %s", ipynb_path, exc)
                    continue
                seen_filenames.add(ipynb_path.name)
                discovered.append(info)

        discovered.sort(
            key=lambda nb: (
                0 if nb.filename in manifest_order else 1,
                manifest_order.get(nb.filename, 999),
                nb.filename.lower(),
            )
        )
        return discovered

    def get_notebook(self, notebook_id: str) -> NotebookInfo:
        target = (notebook_id or "").strip()
        target_stem = Path(target).stem if target.endswith(".ipynb") else target
        for nb in self.list_notebooks():
            if nb.id == target or nb.filename == target or nb.id == target_stem:
                return nb
        raise KeyError(f"Notebook not found: {notebook_id}")

    def save_uploaded_notebook(self, filename: str, content: bytes) -> NotebookInfo:
        try:
            decoded = content.decode("utf-8")
            parsed = json.loads(decoded)
        except Exception as exc:
            raise ValueError("Uploaded file is not valid UTF-8 JSON") from exc

        if not isinstance(parsed, dict) or not isinstance(parsed.get("cells"), list):
            raise ValueError("Uploaded JSON must be a valid .ipynb notebook containing a 'cells' list")

        for cell in parsed["cells"]:
            if not isinstance(cell, dict) or "cell_type" not in cell:
                raise ValueError("Every entry in notebook 'cells' must be a valid cell object")

        raw_name = Path(filename or "uploaded.ipynb").name
        sanitized = re.sub(r"[^A-Za-z0-9._-]", "_", raw_name).lstrip(".")
        if not sanitized:
            raise ValueError("Invalid notebook filename")
        if not sanitized.lower().endswith(".ipynb"):
            sanitized = f"{sanitized}.ipynb"
        if Path(sanitized).stem in ("", "."):
            raise ValueError("Invalid notebook filename")

        settings = get_settings()
        uploads_dir = settings.data_dir / "uploads"
        uploads_dir.mkdir(parents=True, exist_ok=True)
        dest_path = uploads_dir / sanitized
        dest_path.write_bytes(content)

        manifests, _ = self._load_manifests()
        return self._parse_notebook_file(dest_path, manifests)

    @staticmethod
    def validate_studio_station(nb: NotebookInfo, slugs: List[str], mount_drive: bool, install_plugins: bool) -> None:
        """Fail before requesting paid hardware if the external notebook no longer matches."""
        cells = json.loads(Path(nb.path).read_text(encoding='utf-8'))['cells']
        if len(cells) <= 6 or any(cells[i].get('cell_type') != 'code' for i in nb.startup_cells):
            raise ValueError('视频站启动单元版本不匹配')
        if not mount_drive:
            studio_profiles.patch_local_storage(_cell_source_lines(cells[2]))
        if install_plugins and studio_profiles.extra_plugins(slugs):
            if 'def pip_install_safe_requirements(' not in ''.join(_cell_source_lines(cells[3])):
                raise ValueError('视频站插件安装单元版本不匹配')
        studio_profiles.patch_downloads(_cell_source_lines(cells[4]), slugs)
        launch = _cell_source_lines(cells[6])
        if _managed_comfy_launch(launch) is launch:
            raise ValueError('视频站启动脚本版本不匹配')

    def build_patched_notebook(
        self,
        notebook_id: str,
        params: Dict[str, Any],
        env_inject: Dict[str, str],
        output_path: Path,
        selected_cells: Optional[List[int]] = None,
        skip_drive_mount: bool = False,
        studio_workflows: Optional[List[str]] = None,
        studio_install_plugins: bool = False,
        studio_mount_drive: bool = True,
    ) -> Path:
        nb_info = self.get_notebook(notebook_id)
        original_path = Path(nb_info.path)
        nb_data = json.loads(original_path.read_text(encoding="utf-8"))
        patched_nb = copy.deepcopy(nb_data)

        orig_cells: List[Dict[str, Any]] = patched_nb.get("cells", [])
        indices = selected_cells if selected_cells is not None else nb_info.startup_cells
        chosen_indices: List[int] = []
        seen_idx: set[int] = set()
        for idx in indices:
            if isinstance(idx, int) and 0 <= idx < len(orig_cells) and idx not in seen_idx:
                seen_idx.add(idx)
                chosen_indices.append(idx)

        param_overrides = params or {}
        if studio_workflows:
            if not studio_mount_drive:
                skip_drive_mount = True
            param_overrides = studio_profiles.station_params(nb_info, studio_workflows, param_overrides, studio_mount_drive)
            # Keep credential-like notebook defaults out of the generated launch copy.
            param_overrides.update(HF_TOKEN='', NGROK_AUTHTOKEN='')
        new_cells: List[Dict[str, Any]] = []

        # Prepend Cell 0 for isolated environment variable injection
        merged_env: Dict[str, str] = {"COLAB_WEB_MANAGED": "1"}
        for k, v in (env_inject or {}).items():
            key_str = str(k).strip()
            if key_str:
                merged_env[key_str] = str(v)

        env_cell_lines: List[str] = [
            "# [Colab Web] Runtime environment injection & structured event emitter\n",
            "import json, os\n",
            "def colab_web_emit(event, **data):\n",
            "    print('@@COLAB_WEB_EVENT:' + json.dumps({'event': event, 'data': data}, ensure_ascii=False), flush=True)\n",
        ]
        for k, v in merged_env.items():
            env_cell_lines.append(f"os.environ[{json.dumps(k)}] = {json.dumps(v)}\n")
        # Unattended runs have nobody to answer prompts: fail fast with a clear message instead of hanging.
        env_cell_lines.extend(
            [
                "def _colab_web_no_prompt(prompt='', *args, **kwargs):\n",
                "    raise RuntimeError('[Colab Web] 无人值守运行不支持交互输入（' + str(prompt).strip() + '）。'\n",
                "                       '请改用启动参数或「密钥与配置库」注入环境变量。')\n",
                "try:\n",
                "    import builtins as _cw_builtins, getpass as _cw_getpass\n",
                "    _cw_builtins.input = _colab_web_no_prompt\n",
                "    _cw_getpass.getpass = _colab_web_no_prompt\n",
                "except Exception:\n",
                "    pass\n",
            ]
        )
        env_cell_lines.append(
            "colab_web_emit('env_ready', notebook="
            + json.dumps(nb_info.id)
            + ", keys=sorted(k for k in os.environ if k.startswith('COLAB_WEB_')))\n"
        )

        new_cells.append(
            {
                "cell_type": "code",
                "id": "colab-web-env-inject",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": env_cell_lines,
            }
        )

        expected_cell_reports = 0
        for idx in chosen_indices:
            cell = copy.deepcopy(orig_cells[idx])
            if cell.get("cell_type") == "code":
                updated_lines: List[str] = []
                for raw_line in _cell_source_lines(cell):
                    newline = "\n" if raw_line.endswith("\n") else ""
                    body = raw_line[:-1] if newline else raw_line
                    if body.endswith("\r"):
                        body = body[:-1]

                    param_match = PARAM_LINE_RE.match(body)
                    if param_match:
                        var_name = param_match.group("var")
                        if var_name in param_overrides:
                            param_type, default_val, _ = _parse_param_spec(
                                param_match.group("default"),
                                param_match.group("spec"),
                            )
                            rendered = _format_param_value(
                                param_overrides[var_name],
                                param_type,
                                default_val,
                            )
                            indent = param_match.group("indent")
                            spec = param_match.group("spec")
                            updated_lines.append(f"{indent}{var_name} = {rendered} #@param{spec}{newline}")
                            continue

                    drive_match = DRIVE_MOUNT_RE.match(body)
                    if drive_match:
                        indent = drive_match.group("indent")
                        args = drive_match.group("args")
                        trailing = drive_match.group("trailing")
                        if skip_drive_mount:
                            updated_lines.append(
                                f"{indent}pass  # [Colab Web] drive.mount skipped{newline}"
                            )
                        else:
                            updated_lines.append(
                                f'{indent}if not __import__("os").path.isdir("/content/drive/MyDrive"):\n'
                            )
                            updated_lines.append(
                                f"{indent}    drive.mount({args}){trailing}{newline}"
                            )
                        continue

                    updated_lines.append(raw_line)
                if nb_info.id == studio_profiles.STATION and studio_workflows:
                    if idx == 2 and not studio_mount_drive:
                        updated_lines = studio_profiles.patch_local_storage(updated_lines)
                    if idx == 3 and studio_install_plugins:
                        updated_lines.extend(studio_profiles.plugin_setup(studio_workflows))
                    if idx == 4:
                        updated_lines = studio_profiles.patch_downloads(updated_lines, studio_workflows)
                if nb_info.id == studio_profiles.STATION and idx == 6:
                    updated_lines = _managed_comfy_launch(updated_lines)
                # `colab exec` exits 0 even when a cell raised, so each cell announces that it ran to
                # its end; a missing announcement is how a failed cell is detected.
                if not "".join(updated_lines).lstrip().startswith("%%"):
                    expected_cell_reports += 1
                    if updated_lines and not updated_lines[-1].endswith("\n"):
                        updated_lines[-1] += "\n"
                    updated_lines.append(f"colab_web_emit('cell_ok', index={expected_cell_reports})\n")
                cell["source"] = updated_lines
                cell["outputs"] = []
                cell["execution_count"] = None
            new_cells.append(cell)

        patched_nb["cells"] = new_cells
        patched_nb.setdefault("metadata", {})["colab_web"] = {"expected_cell_reports": expected_cell_reports}
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(patched_nb, indent=2, ensure_ascii=False), encoding="utf-8")
        return output_path


notebook_engine = NotebookEngine()
