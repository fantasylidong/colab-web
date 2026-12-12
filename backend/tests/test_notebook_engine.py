from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict

import httpx
import pytest

from app.services.notebook_engine import notebook_engine


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_discover_real_and_sample_notebooks(test_settings) -> None:
    notebooks = notebook_engine.list_notebooks()
    by_filename = {nb.filename: nb for nb in notebooks}

    expected_files = {
        "ComfyUI_PRO6000_Video_Studio.ipynb",
        "LlamaCPP_H100_GGUF_Station.ipynb",
        "vLLM_H100_Coding_Station.ipynb",
        "hello_gpu_test.ipynb",
    }
    assert expected_files.issubset(by_filename.keys()), (
        f"Missing expected notebooks; discovered: {sorted(by_filename.keys())}"
    )

    comfy = by_filename["ComfyUI_PRO6000_Video_Studio.ipynb"]
    assert comfy.service_type == "comfyui"
    assert comfy.default_gpu == "G4"
    assert comfy.default_port == 8188
    assert comfy.requires_drive is True
    comfy_param_names = {p.name for p in comfy.params}
    assert {"DRIVE_ROOT_FOLDER", "AUTO_FIX_BLACKWELL_PYTORCH", "DRIVE_MODEL_MODE"}.issubset(
        comfy_param_names
    )

    vllm = by_filename["vLLM_H100_Coding_Station.ipynb"]
    assert vllm.service_type == "vllm"
    assert vllm.default_gpu == "H100"
    assert vllm.default_port == 8000
    vllm_params = {p.name: p for p in vllm.params}
    assert "MODEL_INPUT" in vllm_params
    assert vllm_params["MODEL_INPUT"].param_type == "string"
    assert "MOUNT_GOOGLE_DRIVE" in vllm_params
    assert vllm_params["MOUNT_GOOGLE_DRIVE"].param_type == "boolean"
    assert "MAX_MODEL_LEN" in vllm_params
    assert len(vllm_params["MAX_MODEL_LEN"].choices) >= 3

    llamacpp = by_filename["LlamaCPP_H100_GGUF_Station.ipynb"]
    assert llamacpp.service_type == "llamacpp"
    assert llamacpp.default_gpu == "H100"
    port_param = next(p for p in llamacpp.params if p.name == "PORT")
    assert llamacpp.default_port == port_param.default == 18081
    assert any(p.name == "MODEL_PRESET" for p in llamacpp.params)

    hello = by_filename["hello_gpu_test.ipynb"]
    assert hello.default_gpu == "T4"
    assert hello.default_port == 8000
    hello_param_names = {p.name for p in hello.params}
    assert {"GREETING", "PORT"}.issubset(hello_param_names)

    # Verify CU/hour estimates
    assert notebook_engine.estimate_cu_rate("H100") == pytest.approx(18.0)
    assert notebook_engine.estimate_cu_rate("G4") == pytest.approx(8.7)
    assert notebook_engine.estimate_cu_rate("T4") == pytest.approx(1.9)


def test_build_patched_notebook_does_not_mutate_original(
    test_settings,
    tmp_path: Path,
) -> None:
    vllm = next(
        nb for nb in notebook_engine.list_notebooks() if nb.filename == "vLLM_H100_Coding_Station.ipynb"
    )
    original_path = Path(vllm.path)
    original_hash_before = _sha256(original_path)

    patched_path = tmp_path / "patched_vllm.ipynb"
    result_path = notebook_engine.build_patched_notebook(
        notebook_id=vllm.id,
        params={
            "MODEL_INPUT": "Qwen/Qwen2.5-Coder-32B-Instruct",
            "MOUNT_GOOGLE_DRIVE": False,
            "MAX_MODEL_LEN": 131072,
        },
        env_inject={
            "HF_TOKEN": "hf_secret_test_token_001",
            "API_KEY": "sk-colab-runtime-key",
            "CLOUDFLARED_TUNNEL_TOKEN": "cf-tunnel-token-xyz",
            "COLAB_WEB_MANAGED": "1",
        },
        output_path=patched_path,
    )

    assert result_path == patched_path
    assert patched_path.exists()

    # Original notebook file must remain 100% untouched byte-for-byte
    assert _sha256(original_path) == original_hash_before

    patched_nb = json.loads(patched_path.read_text(encoding="utf-8"))
    cells = patched_nb["cells"]
    assert len(cells) >= 2

    # Cell 0 must inject all provided environment variables
    cell0_src = "".join(cells[0].get("source", []))
    assert "os.environ" in cell0_src
    assert "hf_secret_test_token_001" in cell0_src
    assert "cf-tunnel-token-xyz" in cell0_src
    assert "COLAB_WEB_MANAGED" in cell0_src

    # Overridden #@param assignments must appear across the remaining cells
    all_src = "\n".join("".join(c.get("source", [])) for c in cells[1:])
    assert 'MODEL_INPUT = "Qwen/Qwen2.5-Coder-32B-Instruct"' in all_src
    assert "MOUNT_GOOGLE_DRIVE = False" in all_src
    assert "MAX_MODEL_LEN = 131072" in all_src


@pytest.mark.asyncio
async def test_notebook_upload_and_presets_api(
    client: httpx.AsyncClient,
    admin_headers: Dict[str, str],
) -> None:
    list_resp = await client.get("/api/notebooks", headers=admin_headers)
    assert list_resp.status_code == 200
    filenames = {n["filename"] for n in list_resp.json()}
    assert "hello_gpu_test.ipynb" in filenames
    assert "vLLM_H100_Coding_Station.ipynb" in filenames

    custom_nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {},
        "cells": [
            {
                "cell_type": "code",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
                "source": [
                    "#@title Custom Inference Params\n",
                    'CUSTOM_MODEL = "demo/model-7b" #@param {type:"string"}\n',
                    "BATCH_SIZE = 4 #@param {type:\"integer\"}\n",
                    "USE_FP16 = True #@param {type:\"boolean\"}\n",
                ],
            }
        ],
    }

    upload_resp = await client.post(
        "/api/notebooks/upload",
        headers=admin_headers,
        files={
            "file": (
                "my_custom_station.ipynb",
                json.dumps(custom_nb).encode("utf-8"),
                "application/json",
            )
        },
    )
    assert upload_resp.status_code in (200, 201), upload_resp.text
    uploaded = upload_resp.json()
    assert uploaded["filename"] == "my_custom_station.ipynb"
    uploaded_params = {p["name"] for p in uploaded["params"]}
    assert {"CUSTOM_MODEL", "BATCH_SIZE", "USE_FP16"}.issubset(uploaded_params)

    # Fetch uploaded notebook by ID
    get_resp = await client.get(f"/api/notebooks/{uploaded['id']}", headers=admin_headers)
    assert get_resp.status_code == 200
    assert get_resp.json()["filename"] == "my_custom_station.ipynb"

    # Reject invalid JSON upload
    bad_upload = await client.post(
        "/api/notebooks/upload",
        headers=admin_headers,
        files={"file": ("broken.ipynb", b"not valid json!", "application/json")},
    )
    assert bad_upload.status_code in (400, 422)

    # Create, list, and delete a preset
    preset_resp = await client.post(
        "/api/presets",
        headers=admin_headers,
        json={
            "name": "H100 Qwen Coding Preset",
            "notebook_id": uploaded["id"],
            "gpu_type": "H100",
            "high_mem": True,
            "mount_drive": False,
            "subdomain": "coder",
            "idle_timeout_minutes": 20,
            "params": {"CUSTOM_MODEL": "demo/model-32b", "BATCH_SIZE": 8},
            "env_secrets": {"HF_TOKEN": "hf_preset_secret"},
            "description": "Reusable preset",
        },
    )
    assert preset_resp.status_code in (200, 201), preset_resp.text
    preset = preset_resp.json()
    assert preset["name"] == "H100 Qwen Coding Preset"
    assert preset["has_env_secrets"] is True
    assert "hf_preset_secret" not in preset_resp.text

    presets_list = await client.get("/api/presets", headers=admin_headers)
    assert presets_list.status_code == 200
    assert any(p["id"] == preset["id"] for p in presets_list.json())

    del_preset = await client.delete(f"/api/presets/{preset['id']}", headers=admin_headers)
    assert del_preset.status_code in (200, 204)
