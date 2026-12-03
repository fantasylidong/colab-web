#!/usr/bin/env python3
"""Build the Colab Web "station" notebooks in ../../notebooks from the *.station.py sources here.

Each *.station.py is written in the jupytext "percent" format (`# %%` starts a code cell,
`# %% [markdown]` a markdown cell). The builder inserts a first code cell that embeds the shared
helper library (cw_station.py) and the auth proxy (colab_web_auth_proxy.py) verbatim, so every
generated notebook is self-contained and also runs by hand in the Colab UI.

    python templates/station/build_notebooks.py          # (re)generate notebooks/
    python templates/station/build_notebooks.py --check  # exit 1 if notebooks/ is out of date
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
OUTPUT_DIR = HERE.parent.parent / "notebooks"
EMBEDDED_FILES = ("cw_station.py", "colab_web_auth_proxy.py")

BOOTSTRAP_MARKER = "# @@BOOTSTRAP"
BOOTSTRAP = '''import os as _os, sys as _sys
_sys.path.insert(0, _os.environ.get("CW_STATION_HOME", "/content"))
try:
    import cw_station as cw
except ModuleNotFoundError:
    raise RuntimeError("❌ 请先运行第 1️⃣ 步「环境检查与公共组件」。") from None'''

SETUP_CELL_TEMPLATE = '''#@title 1️⃣ 环境检查与公共组件（每次新开机先运行这一步） {{ display-mode: "form" }}
# 本单元格把 Colab Web 工作站的公共库与 API Key 鉴权代理写入本机，后续步骤都依赖它们。
import importlib
import os
import sys
from pathlib import Path

_CW_HOME = Path(os.environ.get("CW_STATION_HOME", "/content"))
_CW_HOME.mkdir(parents=True, exist_ok=True)
_CW_FILES = {{
{files}
}}
for _name, _source in _CW_FILES.items():
    (_CW_HOME / _name).write_text(_source, encoding="utf-8")
if str(_CW_HOME) not in sys.path:
    sys.path.insert(0, str(_CW_HOME))
import cw_station as cw

importlib.reload(cw)

_gpu = cw.gpu_summary()
print(f"Python {{sys.version.split()[0]}} | GPU: {{_gpu or '未检测到（将以 CPU 运行，速度较慢）'}}")
print("运行方式:", "Colab Web 托管" if cw.managed() else "手动运行")
cw.emit("env_checked", gpu=_gpu, managed=cw.managed())
'''


def _embedded_files_literal() -> str:
    entries: List[str] = []
    for name in EMBEDDED_FILES:
        source = (HERE / name).read_text(encoding="utf-8")
        if "'''" in source:
            raise ValueError(f"{name} must not contain ''' (it is embedded in a raw triple-quoted string)")
        if source.rstrip("\n").endswith("\\"):
            raise ValueError(f"{name} must not end with a backslash")
        entries.append(f"    {name!r}: r'''{source}''',")
    return "\n".join(entries)


def _to_source(text: str) -> List[str]:
    lines = text.split("\n")
    return [line + "\n" for line in lines[:-1]] + ([lines[-1]] if lines[-1] else [])


def _cell(kind: str, text: str, cell_id: str) -> Dict[str, Any]:
    cell: Dict[str, Any] = {"cell_type": kind, "id": cell_id, "metadata": {}, "source": _to_source(text)}
    if kind == "code":
        cell["metadata"] = {"cellView": "form"}
        cell["execution_count"] = None
        cell["outputs"] = []
    return cell


def parse_station(path: Path) -> Dict[str, Any]:
    raw = path.read_text(encoding="utf-8")
    first, _, rest = raw.partition("\n")
    if not first.startswith("# station:"):
        raise ValueError(f"{path.name}: first line must be '# station: <NotebookName>'")
    name = first.split(":", 1)[1].strip()

    cells: List[Dict[str, str]] = []
    current: Dict[str, Any] = {}
    for line in rest.split("\n"):
        if line.startswith("# %%"):
            if current:
                cells.append(current)
            current = {"kind": "markdown" if "[markdown]" in line else "code", "lines": []}
            continue
        if current:
            current["lines"].append(line)
    if current:
        cells.append(current)

    parsed: List[Dict[str, str]] = []
    for cell in cells:
        lines = cell["lines"]
        if cell["kind"] == "markdown":
            lines = [ln[2:] if ln.startswith("# ") else ln.lstrip("#") for ln in lines]
        text = "\n".join(lines).strip("\n")
        if cell["kind"] == "code":
            if BOOTSTRAP_MARKER not in text:
                raise ValueError(f"{path.name}: every code cell needs a '{BOOTSTRAP_MARKER}' line")
            text = text.replace(BOOTSTRAP_MARKER, BOOTSTRAP)
        parsed.append({"kind": cell["kind"], "text": text})
    if not parsed or parsed[0]["kind"] != "markdown":
        raise ValueError(f"{path.name}: the first cell must be the markdown introduction")
    return {"name": name, "cells": parsed}


def build_notebook(station: Dict[str, Any]) -> Dict[str, Any]:
    slug = station["name"].lower().replace("_", "-")
    setup_text = SETUP_CELL_TEMPLATE.format(files=_embedded_files_literal())
    cells = [_cell("markdown", station["cells"][0]["text"], f"{slug}-intro")]
    cells.append(_cell("code", setup_text, f"{slug}-setup"))
    for index, cell in enumerate(station["cells"][1:], start=2):
        cells.append(_cell(cell["kind"], cell["text"], f"{slug}-cell-{index}"))
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": [], "toc_visible": True},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "cells": cells,
    }


def render(station_path: Path) -> tuple[str, str]:
    station = parse_station(station_path)
    notebook = build_notebook(station)
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), f"{station['name']}:{cell['id']}", "exec")
    return station["name"], json.dumps(notebook, indent=1, ensure_ascii=False) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true", help="verify notebooks/ matches the sources")
    args = parser.parse_args()

    stale: List[str] = []
    for station_path in sorted(HERE.glob("*.station.py")):
        name, content = render(station_path)
        target = OUTPUT_DIR / f"{name}.ipynb"
        if args.check:
            if not target.exists() or target.read_text(encoding="utf-8") != content:
                stale.append(target.name)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        print(f"wrote {target.relative_to(OUTPUT_DIR.parent)}")

    if stale:
        print("out of date (run build_notebooks.py): " + ", ".join(stale), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
