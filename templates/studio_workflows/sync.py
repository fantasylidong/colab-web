#!/usr/bin/env python3
"""Refresh the bundled Studio workflows from a Drawing Studio checkout.

    git clone --depth 1 https://github.com/TizenryA/drawing-studio-release /tmp/drawing-studio
    python3 templates/studio_workflows/sync.py /tmp/drawing-studio

Each ``workflows/*.json`` of that project is copied here with only the fields Colab Web reads:
the API-format node graph, the parameter mapping and the notes. ``source_workflow`` (a verbatim
duplicate of ``workflow``) and the per-install bookkeeping fields are dropped. Files that vanished
upstream are removed, so the directory always mirrors one upstream release; workflows written for
Colab Web itself (``"source": "colab-web"``) are left alone.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

KEEP_FIELDS = ("id", "name", "mode", "workflow", "mapping", "model_fields", "import_notes")
HERE = Path(__file__).resolve().parent


def upstream_revision(checkout: Path) -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(checkout), "log", "-1", "--format=%H %cs %s"],
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    checkout = Path(sys.argv[1]).expanduser()
    source = checkout / "workflows"
    if not source.is_dir():
        print(f"No workflows/ directory in {checkout}", file=sys.stderr)
        return 1

    written = []
    for path in sorted(source.glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        graph = record.get("workflow")
        if not isinstance(graph, dict) or not graph or not record.get("id"):
            print(f"skip {path.name}: no API-format graph")
            continue
        slim = {key: record[key] for key in KEEP_FIELDS if key in record}
        target = HERE / f"{record['id']}.json"
        if target.parent != HERE or target.is_symlink():
            raise ValueError(f"Invalid workflow id: {record['id']}")
        if target.exists() and json.loads(target.read_text(encoding="utf-8")).get("source") == "colab-web":
            raise ValueError(f"Refusing to replace first-party workflow {target.name}")
        target.write_text(json.dumps(slim, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        written.append(target.name)

    for stale in sorted(set(p.name for p in HERE.glob("*.json")) - set(written)):
        if json.loads((HERE / stale).read_text(encoding="utf-8")).get("source") == "colab-web":
            continue
        (HERE / stale).unlink()
        print(f"removed {stale} (no longer upstream)")

    (HERE / "SOURCE").write_text(
        "https://github.com/TizenryA/drawing-studio-release\n" + upstream_revision(checkout) + "\n",
        encoding="utf-8",
    )
    print(f"{len(written)} workflows written to {HERE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
