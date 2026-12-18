"""Studio task lifecycle beyond the dispatch call: late ComfyUI results and non-runnable graphs."""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import httpx
import pytest

from app.models import RuntimeInstance, StudioTask
from app.schemas import ComfyOutputArtifact
from app.services.comfyui_service import comfyui_service
from app.services.comfy_graph import graph_is_executable as _graph_is_executable
from app.services.studio_service import studio_service


async def _comfy_runtime(client: httpx.AsyncClient, admin_headers: Dict[str, str], db_session) -> RuntimeInstance:
    account = (
        await client.post(
            "/api/accounts/import-adc",
            headers=admin_headers,
            json={
                "name": "acct-comfy",
                "email": "comfy@colab.test",
                "tier": "ultra",
                "adc_json": json.dumps(
                    {
                        "type": "authorized_user",
                        "client_id": "c.apps.googleusercontent.com",
                        "client_secret": "s",
                        "refresh_token": "1//r",
                    }
                ),
            },
        )
    ).json()
    runtime = RuntimeInstance(
        session_name="cw-comfy-late",
        account_id=account["id"],
        notebook_id="comfyui-lifecycle-test",
        gpu_type="G4",
        status="running",
        service_type="comfyui",
        remote_port=8188,
        public_url="https://comfy.example.test",
    )
    db_session.add(runtime)
    await db_session.commit()
    await db_session.refresh(runtime)
    return runtime


def test_graph_executability_detection() -> None:
    placeholder = {
        "1": {"class_type": "CLIPTextEncode", "inputs": {"text": "a cat"}},
        "4": {"class_type": "KSampler", "inputs": {"seed": 1, "steps": 20}},
    }
    wired = {
        "1": {"class_type": "CLIPTextEncode", "inputs": {"text": "a cat", "clip": ["2", 1]}},
        "2": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "x.safetensors"}},
    }
    assert _graph_is_executable(placeholder) is False
    assert _graph_is_executable(wired) is True
    # A two-element list that does not reference an existing node is a plain value, not a link.
    assert _graph_is_executable({"1": {"inputs": {"size": [512, 512]}}}) is False
    assert _graph_is_executable(None) is False


@pytest.mark.asyncio
async def test_late_comfyui_results_are_collected_after_dispatch(
    client: httpx.AsyncClient, admin_headers: Dict[str, str], db_session
) -> None:
    runtime = await _comfy_runtime(client, admin_headers, db_session)
    await studio_service.ensure_seeded(db_session)

    task = StudioTask(
        account_id=runtime.account_id,
        runtime_id=runtime.id,
        workflow_slug="wan22-t2v-14b",
        workflow_name="Wan 2.2",
        title="slow render",
        status="running",
        prompt="a slow render",
        remote_prompt_id="prompt-slow-1",
        progress_pct=75,
        params_snapshot_json=json.dumps({"width": 832, "height": 480}),
    )
    db_session.add(task)
    await db_session.commit()
    await db_session.refresh(task)

    job_key = f"{runtime.id}:prompt-slow-1"
    comfyui_service._mock_jobs[job_key] = {"status": "running", "outputs": [], "messages": []}
    try:
        # Still rendering: nothing changes, and polling is safe to repeat.
        task = await studio_service.refresh_task(db_session, task)
        assert task.status == "running"
        listed = (await client.get("/api/studio/tasks", headers=admin_headers)).json()
        assert listed[0]["status"] == "running" and listed[0]["asset_ids"] == []

        comfyui_service._mock_jobs[job_key] = {
            "status": "completed",
            "outputs": [
                ComfyOutputArtifact(
                    node_id="9",
                    kind="video",
                    filename="slow_render.mp4",
                    view_url="https://comfy.example.test/view?filename=slow_render.mp4",
                )
            ],
            "messages": [],
        }
        # Listing tasks (what the Studio page polls) now picks up the finished job.
        listed = (await client.get("/api/studio/tasks", headers=admin_headers)).json()
        assert listed[0]["status"] == "completed" and listed[0]["progress_pct"] == 100
        assert len(listed[0]["asset_ids"]) == 1

        # Polling again must not archive the same output twice.
        again = (await client.get("/api/studio/tasks", headers=admin_headers)).json()
        assert again[0]["asset_ids"] == listed[0]["asset_ids"]

        # A failed job is surfaced instead of spinning forever.
        failing = StudioTask(
            account_id=runtime.account_id,
            runtime_id=runtime.id,
            workflow_slug="wan22-t2v-14b",
            workflow_name="Wan 2.2",
            title="bad render",
            status="running",
            remote_prompt_id="prompt-bad-1",
        )
        db_session.add(failing)
        await db_session.commit()
        comfyui_service._mock_jobs[f"{runtime.id}:prompt-bad-1"] = {
            "status": "error",
            "outputs": [],
            "messages": ["CUDA out of memory"],
        }
        failing = await studio_service.refresh_task(db_session, failing)
        assert failing.status == "failed" and "CUDA out of memory" in failing.error_message
    finally:
        comfyui_service._mock_jobs.pop(job_key, None)
        comfyui_service._mock_jobs.pop(f"{runtime.id}:prompt-bad-1", None)


class FakeComfyUI:
    """In-process stand-in for a ComfyUI server (httpx.MockTransport) that records what it receives."""

    def __init__(self, workflow_files: Dict[str, Any], object_info: Dict[str, Any]) -> None:
        self.workflow_files = workflow_files
        self.object_info = object_info
        self.official_templates: Dict[str, Any] = {}  # served at /templates/<name>.json
        self.pack_examples: Dict[str, Dict[str, Any]] = {}  # node pack -> {workflow name: json}
        self.prompts: List[Dict[str, Any]] = []
        self.uploads: List[str] = []
        self.raw_paths: List[str] = []
        self.reject_with: Optional[Dict[str, Any]] = None
        self.client = httpx.AsyncClient(transport=httpx.MockTransport(self._handle))

    def _handle(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        self.raw_paths.append(request.url.raw_path.decode())
        if path == "/api/userdata":
            return httpx.Response(200, json=sorted(self.workflow_files))
        if path.startswith("/api/userdata/workflows/"):
            name = path[len("/api/userdata/workflows/") :]
            if name in self.workflow_files:
                return httpx.Response(200, json=self.workflow_files[name])
            return httpx.Response(404, json={"error": "not found"})
        if path.startswith("/templates/") and path.endswith(".json"):
            name = path[len("/templates/") : -len(".json")]
            if name in self.official_templates:
                return httpx.Response(200, json=self.official_templates[name])
            return httpx.Response(404, json={"error": "not found"})
        if path == "/workflow_templates":
            return httpx.Response(200, json={pack: sorted(items) for pack, items in self.pack_examples.items()})
        if path.startswith("/api/workflow_templates/") and path.endswith(".json"):
            pack, _, name = path[len("/api/workflow_templates/") : -len(".json")].partition("/")
            if name in self.pack_examples.get(pack, {}):
                return httpx.Response(200, json=self.pack_examples[pack][name])
            return httpx.Response(404, json={"error": "not found"})
        if path == "/object_info":
            return httpx.Response(200, json=self.object_info)
        if path == "/view":
            return httpx.Response(200, content=b"test-mp4", headers={"content-type": "video/mp4"})
        if path == "/upload/image":
            filename = request.content.split(b'filename="')[1].split(b'"')[0].decode()
            self.uploads.append(filename)
            return httpx.Response(200, json={"name": filename, "subfolder": "", "type": "input"})
        if path == "/prompt":
            if self.reject_with is not None:
                return httpx.Response(400, json=self.reject_with)
            self.prompts.append(json.loads(request.content)["prompt"])
            return httpx.Response(200, json={"prompt_id": f"real-prompt-{len(self.prompts)}", "number": 1})
        if path.startswith("/history/"):
            prompt_id = path.rsplit("/", 1)[1]
            return httpx.Response(
                200,
                json={
                    prompt_id: {
                        "status": {"status_str": "success", "completed": True, "messages": []},
                        "outputs": {"20": {"images": [{"filename": "ComfyUI_00001.mp4", "subfolder": "video", "type": "output"}]}},
                    }
                },
            )
        return httpx.Response(404, json={"error": f"unexpected {path}"})


@pytest.fixture
def fake_comfy():
    from .test_comfy_graph import OBJECT_INFO, build_workflow

    fake = FakeComfyUI({"01_Wan2.2_14B_T2V_PRO6000.json": build_workflow()}, OBJECT_INFO)
    comfyui_service.set_http_client(fake.client)
    comfyui_service._object_info_cache.clear()
    yield fake
    comfyui_service.set_http_client(None)
    comfyui_service._object_info_cache.clear()


@pytest.mark.asyncio
async def test_builtin_workflow_runs_the_template_saved_on_comfyui(
    client: httpx.AsyncClient, admin_headers: Dict[str, str], db_session, test_settings, fake_comfy: FakeComfyUI
) -> None:
    """A built-in workflow has no embedded graph: on a real ComfyUI it converts and runs the
    engine's workflow file found on that machine, with the task's parameters applied."""
    runtime = await _comfy_runtime(client, admin_headers, db_session)
    test_settings.colab_provider = "real"

    reference = await client.post(
        "/api/studio/gallery/upload",
        headers=admin_headers,
        files={"file": ("first_frame.png", b"\x89PNG fake image bytes", "image/png")},
    )
    assert reference.status_code in (200, 201), reference.text
    reference_id = reference.json()["id"]

    created = await client.post(
        "/api/studio/tasks",
        headers=admin_headers,
        json={
            "workflow_slug": "wan22-t2v-14b",
            "prompt": "a red fox running through snow",
            "negative_prompt": "blurry, watermark",
            "runtime_id": runtime.id,
            "width": 832,
            "height": 480,
            "frames": 49,
            "seed": 4242,
            "reference_asset_ids": [reference_id],
            "node_overrides": {"10:9.inputs.cfg": 3.5},
        },
    )
    assert created.status_code == 201, created.text
    task = created.json()
    assert task["status"] == "completed", task["error_message"]
    assert task["remote_prompt_id"] == "real-prompt-1"
    assert len(task["asset_ids"]) == 1

    # The workflow file was fetched with its path encoded as a single URL segment.
    assert "/api/userdata/workflows%2F01_Wan2.2_14B_T2V_PRO6000.json" in fake_comfy.raw_paths

    # What ComfyUI received is an executable API graph carrying the task's parameters.
    sent = fake_comfy.prompts[0]
    assert _graph_is_executable(sent)
    assert sent["10:6"]["inputs"]["text"] == "a red fox running through snow"
    assert sent["10:7"]["inputs"]["text"] == "blurry, watermark"
    assert sent["10:8"]["inputs"] == {"width": 832, "height": 480, "length": 49, "batch_size": 1}
    assert sent["10:9"]["inputs"]["seed"] == 4242
    assert sent["10:9"]["inputs"]["cfg"] == 3.5  # node_overrides survive until dispatch
    assert sent["20"]["inputs"]["video"] == ["10:15", 0]

    # The reference image was uploaded to ComfyUI and wired into the workflow's image loader.
    assert len(fake_comfy.uploads) == 1 and fake_comfy.uploads[0].endswith("first_frame.png")
    assert sent["2"]["inputs"]["image"] == fake_comfy.uploads[0]

    notes = " ".join(task["alignment_notes"])
    assert "01_Wan2.2_14B_T2V_PRO6000.json" in notes and "first_frame.png" in notes

    gallery = (await client.get("/api/studio/gallery", headers=admin_headers)).json()
    asset = next(a for a in gallery if a["id"] == task["asset_ids"][0])
    assert asset["remote_url"].startswith("https://comfy.example.test/view?filename=ComfyUI_00001.mp4")
    assert asset["kind"] == "video" and asset["mime_type"] == "video/mp4"


@pytest.mark.asyncio
async def test_editor_format_workflow_can_be_imported_and_run(
    client: httpx.AsyncClient, admin_headers: Dict[str, str], db_session, test_settings, fake_comfy: FakeComfyUI
) -> None:
    """Users can import the JSON the ComfyUI editor saves; no manual "Export (API)" step."""
    from .test_comfy_graph import build_workflow

    runtime = await _comfy_runtime(client, admin_headers, db_session)
    test_settings.colab_provider = "real"

    imported = await client.post(
        "/api/studio/workflows",
        headers=admin_headers,
        json={"slug": "my-editor-flow", "name": "我的工作流", "category": "video", "workflow_json": build_workflow()},
    )
    assert imported.status_code == 201, imported.text

    created = await client.post(
        "/api/studio/tasks",
        headers=admin_headers,
        json={"workflow_slug": "my-editor-flow", "prompt": "city at night", "runtime_id": runtime.id},
    )
    assert created.status_code == 201, created.text
    assert created.json()["status"] == "completed", created.json()["error_message"]
    assert fake_comfy.prompts[0]["10:6"]["inputs"]["text"] == "city at night"
    assert not any("userdata/workflows" in p for p in fake_comfy.raw_paths)  # no template lookup needed

    # ComfyUI's own validation errors are surfaced with the offending node, not a bare HTTP 400.
    fake_comfy.reject_with = {
        "error": {"type": "prompt_outputs_failed_validation", "message": "Prompt outputs failed validation"},
        "node_errors": {
            "10:14": {
                "class_type": "UNETLoader",
                "errors": [{"message": "Value not in list", "details": "unet_name: 'unet.safetensors' not in []"}],
            }
        },
    }
    rejected = await client.post(
        "/api/studio/tasks",
        headers=admin_headers,
        json={"workflow_slug": "my-editor-flow", "prompt": "city at night", "runtime_id": runtime.id},
    )
    body = rejected.json()
    assert body["status"] == "failed"
    assert "10:14" in body["error_message"] and "UNETLoader" in body["error_message"]
    assert "unet.safetensors" in body["error_message"]


@pytest.mark.asyncio
async def test_missing_template_and_missing_nodes_fail_with_actionable_messages(
    client: httpx.AsyncClient, admin_headers: Dict[str, str], db_session, test_settings, fake_comfy: FakeComfyUI
) -> None:
    runtime = await _comfy_runtime(client, admin_headers, db_session)
    test_settings.colab_provider = "real"

    # No workflow file for this engine on the machine: say which file name is expected.
    no_template = await client.post(
        "/api/studio/tasks",
        headers=admin_headers,
        json={"workflow_slug": "hunyuan15-720p", "prompt": "a cat", "runtime_id": runtime.id},
    )
    body = no_template.json()
    assert body["status"] == "failed"
    assert "06_Hunyuan1.5_720p_T2V_PRO6000.json" in body["error_message"]

    # A workflow with neither a graph nor a template to look for must be given one by the user.
    await client.post(
        "/api/studio/workflows",
        headers=admin_headers,
        json={"slug": "empty-flow", "name": "空工作流", "category": "custom", "workflow_json": {}},
    )
    unmapped = await client.post(
        "/api/studio/tasks",
        headers=admin_headers,
        json={"workflow_slug": "empty-flow", "prompt": "a cat", "runtime_id": runtime.id},
    )
    assert unmapped.json()["status"] == "failed" and "导入节点图" in unmapped.json()["error_message"]

    # The template exists but this ComfyUI lacks a node pack it needs.
    fake_comfy.object_info = {k: v for k, v in fake_comfy.object_info.items() if k != "ComfyMathExpression"}
    comfyui_service._object_info_cache.clear()
    missing_nodes = await client.post(
        "/api/studio/tasks",
        headers=admin_headers,
        json={"workflow_slug": "wan22-t2v-14b", "prompt": "a cat", "runtime_id": runtime.id},
    )
    assert missing_nodes.json()["status"] == "failed"
    assert "ComfyMathExpression" in missing_nodes.json()["error_message"]
    assert fake_comfy.prompts == []  # nothing was ever queued


@pytest.mark.asyncio
async def test_workflow_graph_source_and_replacement(
    client: httpx.AsyncClient, admin_headers: Dict[str, str], db_session, test_settings, fake_comfy: FakeComfyUI
) -> None:
    from .test_comfy_graph import build_workflow

    workflows = {w["slug"]: w for w in (await client.get("/api/studio/workflows", headers=admin_headers)).json()}
    wan = workflows["wan22-t2v-14b"]
    assert wan["graph_source"] == "comfy_template"
    assert wan["comfy_templates"][0] == "01_Wan2.2_14B_T2V_PRO6000.json"
    # Every built-in preset now has somewhere to get a runnable graph from; the workflows bundled
    # under templates/studio_workflows all ship theirs.
    bundled = {slug for slug, w in workflows.items() if {"Drawing Studio", "Colab Web"} & set(w["tags"])}
    assert bundled and all(workflows[slug]["graph_source"] == "api" for slug in bundled)
    assert {slug: w["graph_source"] for slug, w in workflows.items() if slug not in bundled} == {
        "minimax-h3-fl2va-t2v": "comfy_template",
        "minimax-h3-ref2va": "comfy_template",
        "minimax-h3-continue": "comfy_template",
        "minimax-h3-2k-regen": "comfy_template",
        "wan22-t2v-14b": "comfy_template",
        "ltx25-av-22b": "comfy_template",
        "hunyuan15-720p": "comfy_template",
        "moss-image-sft": "comfy_template",
        "seedvr2-upscale": "comfy_template",
        "sdxl-inpaint": "api",
    }
    assert workflows["moss-image-sft"]["comfy_templates"] == ["image_moss_image_t2i.json"]

    created_empty = await client.post(
        "/api/studio/workflows",
        headers=admin_headers,
        json={"slug": "no-graph-yet", "name": "待导入", "category": "custom", "workflow_json": {}},
    )
    inpaint = created_empty.json()
    assert inpaint["graph_source"] == "none" and inpaint["comfy_templates"] == []

    graph_url = f"/api/studio/workflows/{inpaint['id']}/graph"
    # A graph without any node links cannot run and is refused up front.
    unwired = {"1": {"class_type": "KSampler", "inputs": {"seed": 1}}}
    assert (await client.put(graph_url, headers=admin_headers, json={"workflow_json": unwired})).status_code == 400
    assert (await client.put(graph_url, json={"workflow_json": {}})).status_code == 401
    missing = await client.put(
        "/api/studio/workflows/nope/graph", headers=admin_headers, json={"workflow_json": {}}
    )
    assert missing.status_code == 404

    # Built-in presets accept an API-format graph...
    api_graph = {
        "3": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "sdxl.safetensors"}},
        "6": {"class_type": "CLIPTextEncode", "_meta": {"title": "Positive"}, "inputs": {"text": "x", "clip": ["3", 1]}},
        "7": {"class_type": "CLIPTextEncode", "_meta": {"title": "Negative"}, "inputs": {"text": "y", "clip": ["3", 1]}},
        "8": {"class_type": "KSampler", "inputs": {"seed": 1, "steps": 20, "positive": ["6", 0], "negative": ["7", 0]}},
    }
    replaced = await client.put(graph_url, headers=admin_headers, json={"workflow_json": api_graph})
    assert replaced.status_code == 200 and replaced.json()["graph_source"] == "api"

    # ...which is then what a real ComfyUI receives, with the task's parameters applied.
    runtime = await _comfy_runtime(client, admin_headers, db_session)
    test_settings.colab_provider = "real"
    created = await client.post(
        "/api/studio/tasks",
        headers=admin_headers,
        json={"workflow_slug": "no-graph-yet", "prompt": "a lighthouse", "seed": 77, "runtime_id": runtime.id},
    )
    assert created.json()["status"] == "completed", created.json()["error_message"]
    sent = fake_comfy.prompts[-1]
    assert sent["6"]["inputs"]["text"] == "a lighthouse" and sent["8"]["inputs"]["seed"] == 77

    # ...or the editor's saved JSON; an empty object removes the graph again.
    editor = await client.put(
        f"/api/studio/workflows/{wan['id']}/graph", headers=admin_headers, json={"workflow_json": build_workflow()}
    )
    assert editor.json()["graph_source"] == "editor"
    cleared = await client.put(
        f"/api/studio/workflows/{wan['id']}/graph", headers=admin_headers, json={"workflow_json": {}}
    )
    assert cleared.json()["graph_source"] == "comfy_template"


@pytest.mark.asyncio
async def test_workflows_are_found_in_official_templates_and_node_pack_examples(
    client: httpx.AsyncClient, admin_headers: Dict[str, str], db_session, test_settings, fake_comfy: FakeComfyUI
) -> None:
    """When the machine has no saved copy, ComfyUI's bundled templates and the example workflows of
    installed node packs are used; the template variant follows the task's parameters."""
    from .test_comfy_graph import build_workflow

    runtime = await _comfy_runtime(client, admin_headers, db_session)
    test_settings.colab_provider = "real"
    fake_comfy.workflow_files = {}

    def tagged(tag: str) -> Dict[str, Any]:
        workflow = build_workflow()
        next(n for n in workflow["nodes"] if n["id"] == 20)["widgets_values"][0] = f"out/{tag}"
        workflow["nodes"] = [n for n in workflow["nodes"] if n["id"] != 50]  # drop the prefix override
        next(n for n in workflow["nodes"] if n["id"] == 20)["inputs"][1]["link"] = None
        return workflow

    fake_comfy.official_templates = {
        "image_moss_image_t2i": tagged("moss-sft"),
        "image_moss_image_base_t2i": tagged("moss-base"),
    }
    fake_comfy.pack_examples = {"ComfyUI-OpenH3Regenerate2KIC": {"open_h3_regenerate_2k_ic": tagged("regen")}}

    async def submit(payload: Dict[str, Any]) -> Dict[str, Any]:
        resp = await client.post(
            "/api/studio/tasks", headers=admin_headers, json={"runtime_id": runtime.id, "prompt": "p", **payload}
        )
        body = resp.json()
        assert body["status"] == "completed", body["error_message"]
        return body

    sft = await submit({"workflow_slug": "moss-image-sft"})
    assert fake_comfy.prompts[-1]["20"]["inputs"]["filename_prefix"] == "out/moss-sft"
    assert "官方模板「image_moss_image_t2i」" in " ".join(sft["alignment_notes"])

    await submit({"workflow_slug": "moss-image-sft", "moss_variant": "base"})
    assert fake_comfy.prompts[-1]["20"]["inputs"]["filename_prefix"] == "out/moss-base"

    regen = await submit({"workflow_slug": "minimax-h3-2k-regen"})
    assert fake_comfy.prompts[-1]["20"]["inputs"]["filename_prefix"] == "out/regen"
    assert "ComfyUI-OpenH3Regenerate2KIC" in " ".join(regen["alignment_notes"])

    # A saved copy on the machine still wins over the bundled template.
    fake_comfy.workflow_files = {"image_moss_image_t2i.json": tagged("saved-copy")}
    await submit({"workflow_slug": "moss-image-sft"})
    assert fake_comfy.prompts[-1]["20"]["inputs"]["filename_prefix"] == "out/saved-copy"


@pytest.mark.asyncio
async def test_builtin_inpaint_graph_receives_image_mask_and_parameters(
    client: httpx.AsyncClient, admin_headers: Dict[str, str], db_session, test_settings, fake_comfy: FakeComfyUI
) -> None:
    runtime = await _comfy_runtime(client, admin_headers, db_session)
    test_settings.colab_provider = "real"

    async def upload(name: str) -> str:
        resp = await client.post(
            "/api/studio/gallery/upload",
            headers=admin_headers,
            files={"file": (name, b"\x89PNG fake", "image/png")},
        )
        return resp.json()["id"]

    source_id, mask_id = await upload("portrait.png"), await upload("mask.png")
    created = await client.post(
        "/api/studio/tasks",
        headers=admin_headers,
        json={
            "workflow_slug": "sdxl-inpaint",
            "prompt": "a hand with five fingers",
            "negative_prompt": "extra fingers",
            "runtime_id": runtime.id,
            "seed": 9,
            "steps": 30,
            "cfg": 6.5,
            "denoise": 0.5,
            "grow_mask_by": 20,
            "reference_asset_ids": [source_id],
            "mask_asset_id": mask_id,
        },
    )
    task = created.json()
    assert task["status"] == "completed", task["error_message"]

    sent = fake_comfy.prompts[-1]
    assert sent["4"]["inputs"]["text"] == "a hand with five fingers"
    assert sent["5"]["inputs"]["text"] == "extra fingers"
    sampler = sent["7"]["inputs"]
    assert (sampler["seed"], sampler["steps"], sampler["cfg"], sampler["denoise"]) == (9, 30, 6.5, 0.5)
    assert sent["6"]["inputs"]["grow_mask_by"] == 20
    assert sent["6"]["inputs"]["mask"] == ["3", 0]  # wiring is untouched

    # The mask goes to the mask loader and the reference image to the image loader, never swapped.
    uploads = {name.split("_", 1)[1]: name for name in fake_comfy.uploads}
    assert sent["3"]["inputs"]["image"] == uploads["mask.png"]
    assert sent["2"]["inputs"]["image"] == uploads["portrait.png"]
    notes = " ".join(task["alignment_notes"])
    assert "蒙版已上传并接入节点 3" in notes and "portrait.png" in notes

    # A mask sent to a workflow that has nowhere to put it is reported, not silently dropped.
    no_slot = await client.post(
        "/api/studio/tasks",
        headers=admin_headers,
        json={"workflow_slug": "wan22-t2v-14b", "prompt": "p", "runtime_id": runtime.id, "mask_asset_id": mask_id},
    )
    assert no_slot.json()["status"] == "completed"
    assert "蒙版未使用" in " ".join(no_slot.json()["alignment_notes"])


@pytest.mark.asyncio
async def test_forwarded_ltx_video_survives_shutdown(
    client: httpx.AsyncClient, admin_headers: Dict[str, str], db_session, test_settings, fake_comfy: FakeComfyUI
) -> None:
    import io
    import zipfile

    runtime = await _comfy_runtime(client, admin_headers, db_session)
    runtime.public_url = ""
    runtime.local_upstream_url = "http://127.0.0.1:33131"
    await db_session.commit()
    test_settings.colab_provider = "real"
    fake_comfy.object_info = {}
    task = (await client.post(
        "/api/studio/tasks", headers=admin_headers,
        json={"runtime_id": runtime.id, "workflow_slug": "ltx25-t2v-distilled-int8", "prompt": "a forest"},
    )).json()
    assert task["status"] == "completed", task["error_message"]
    assert any(p.startswith("/view?") for p in fake_comfy.raw_paths)
    runtime.status = "stopped"
    await db_session.commit()
    comfyui_service.set_http_client(None)
    asset_id, = task["asset_ids"]
    assets = (await client.get("/api/studio/gallery", headers=admin_headers)).json()
    asset = next(a for a in assets if a["id"] == asset_id)
    assert asset["kind"] == "video" and asset["remote_url"] == ""
    assert asset["file_size_bytes"] == len(b"test-mp4")
    media = await client.get(asset["media_url"], headers=admin_headers)
    assert media.status_code == 200 and media.content == b"test-mp4"
    exported = await client.post("/api/studio/gallery/zip", headers=admin_headers, json={"asset_ids": [asset_id]})
    with zipfile.ZipFile(io.BytesIO(exported.content)) as zf:
        assert zf.read(f"{asset_id}_ComfyUI_00001.mp4") == media.content
