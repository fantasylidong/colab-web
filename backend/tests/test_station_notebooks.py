"""Station notebooks: generated artifacts stay in sync, the embedded auth proxy really guards a keyless
service, the Universal launcher runs end to end, and the orchestrator owns the managed parameters."""
from __future__ import annotations

import asyncio
import importlib.util
import json
import socket
import subprocess
import sys
from pathlib import Path
from typing import Dict

import httpx
import pytest
from sqlalchemy import select

from app.models import RuntimeInstance
from app.services.notebook_engine import notebook_engine
from app.services.orchestrator import RuntimeOrchestrator

REPO_ROOT = Path(__file__).resolve().parents[2]
STATION_DIR = REPO_ROOT / "templates" / "station"
STATION_NOTEBOOKS = {
    "Ollama_Multimodal_Station": ("ollama", 11434),
    "Speaches_Audio_Station": ("speaches", 8000),
    "Infinity_Embedding_Rerank_Station": ("infinity", 7997),
    "Xinference_AllInOne_Station": ("xinference", 9997),
    "Universal_App_Launcher": ("generic", 7860),
}


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_generated_notebooks_are_in_sync_with_their_sources() -> None:
    result = subprocess.run(
        [sys.executable, str(STATION_DIR / "build_notebooks.py"), "--check"], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_station_notebooks_parse_compile_and_follow_the_managed_param_convention(test_settings) -> None:
    for notebook_id, (service_type, port) in STATION_NOTEBOOKS.items():
        nb = notebook_engine.get_notebook(notebook_id)
        assert nb.service_type == service_type and nb.default_port == port
        assert nb.requires_drive is False  # auto-wake cannot answer an interactive Drive prompt
        assert nb.startup_cells == [1, 2, 3]

        # The control plane owns these two form fields (see RuntimeOrchestrator._apply_managed_params).
        by_name = {p.name: p for p in nb.params}
        assert by_name["API_KEY"].default == "" and by_name["PORT"].default == port
        assert len(by_name) == len(nb.params), f"{notebook_id}: duplicate #@param names"

        for action in nb.actions:
            assert action.cells, f"{notebook_id}:{action.name} runs no cells"
            for param in [*action.exposed_params, *action.default_params]:
                assert param in by_name, f"{notebook_id}:{action.name} references unknown param {param}"
            for name, value in action.default_params.items():
                choices = by_name[name].choices
                assert not choices or value in choices, f"{notebook_id}:{action.name} invalid {name}={value!r}"

        raw = json.loads(Path(nb.path).read_text(encoding="utf-8"))
        for cell in raw["cells"]:
            if cell["cell_type"] == "code":
                source = "".join(cell["source"])
                compile(source, f"{notebook_id}:{cell['id']}", "exec")
                # Unattended runs must never block on a prompt.
                assert "getpass(" not in source and "input(" not in source


@pytest.fixture
def tmp_notebook_with_tunnel_param(test_settings) -> str:
    """A minimal uploaded notebook exposing the CLOUDFLARE_HOSTNAME form field."""
    notebook = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {},
        "cells": [
            {
                "cell_type": "code",
                "metadata": {},
                "outputs": [],
                "execution_count": None,
                "source": [
                    'CLOUDFLARE_HOSTNAME = "stale.example.com" #@param {type:"string"}\n',
                    'API_KEY = "" #@param {type:"string"}\n',
                ],
            }
        ],
    }
    info = notebook_engine.save_uploaded_notebook("tunnel_param_demo.ipynb", json.dumps(notebook).encode("utf-8"))
    return info.id


def test_managed_params_fill_api_key_and_tunnel_hostname_without_touching_user_values(
    test_settings, tmp_notebook_with_tunnel_param
) -> None:
    apply = RuntimeOrchestrator._apply_managed_params

    filled = apply("Ollama_Multimodal_Station", {"MODELS": "qwen3:8b"}, service_api_key="sk-cw-generated")
    assert filled == {"MODELS": "qwen3:8b", "API_KEY": "sk-cw-generated"}

    pinned = apply("Ollama_Multimodal_Station", {"API_KEY": "sk-user-pinned"}, service_api_key="sk-cw-generated")
    assert pinned["API_KEY"] == "sk-user-pinned"

    # CLOUDFLARE_HOSTNAME (used by notebooks that start their own named tunnel) follows the ingress
    # provisioned for the runtime; a leftover default without any token is blanked so the notebook
    # never prompts for one. The WebUI always submits the notebook default, hence the explicit value.
    tunnel_nb = tmp_notebook_with_tunnel_param
    submitted = {"CLOUDFLARE_HOSTNAME": "stale.example.com"}
    assert apply(tunnel_nb, submitted, "k", cf_hostname="gpu.example.com")["CLOUDFLARE_HOSTNAME"] == "gpu.example.com"
    assert apply(tunnel_nb, submitted, "k")["CLOUDFLARE_HOSTNAME"] == ""
    assert apply(tunnel_nb, submitted, "k", has_own_tunnel_token=True)["CLOUDFLARE_HOSTNAME"] == "stale.example.com"
    assert submitted == {"CLOUDFLARE_HOSTNAME": "stale.example.com"}  # caller's dict is not mutated

    # Notebooks without an API_KEY field are left alone; unknown notebooks do not raise.
    assert apply("hello_gpu_test", {"GREETING": "hi"}, service_api_key="k") == {"GREETING": "hi"}
    assert apply("no_such_notebook", {"A": 1}, service_api_key="k") == {"A": 1}


@pytest.mark.asyncio
async def test_launch_follows_port_and_api_key_overrides(
    client: httpx.AsyncClient, admin_headers: Dict[str, str], db_session
) -> None:
    account = (
        await client.post(
            "/api/accounts/import-adc",
            headers=admin_headers,
            json={
                "name": "acct-launch",
                "email": "launch@colab.test",
                "tier": "pro",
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

    async def launch(params: Dict[str, object]) -> RuntimeInstance:
        resp = await client.post(
            "/api/runtimes/launch",
            headers=admin_headers,
            json={
                "account_id": account["id"],
                "notebook_id": "Infinity_Embedding_Rerank_Station",
                "gpu_type": "T4",
                "mount_drive": False,
                "params": params,
            },
        )
        assert resp.status_code in (200, 201), resp.text
        return (
            await db_session.execute(select(RuntimeInstance).where(RuntimeInstance.id == resp.json()["id"]))
        ).scalar_one()

    default_rt = await launch({})
    assert default_rt.remote_port == 7997
    assert default_rt.service_api_key.startswith("sk-cw-")
    # The generated key is injected at launch time only; it must not be persisted into the stored
    # (and later "remembered") parameters, or the next launch would mistake it for a user-pinned key.
    assert "API_KEY" not in json.loads(default_rt.params_json)

    custom_rt = await launch({"PORT": 9123, "API_KEY": "sk-user-pinned-key"})
    assert custom_rt.remote_port == 9123
    assert custom_rt.service_api_key == "sk-user-pinned-key"


def _load_proxy_module():
    spec = importlib.util.spec_from_file_location("colab_web_auth_proxy", STATION_DIR / "colab_web_auth_proxy.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.asyncio
async def test_auth_proxy_guards_a_keyless_upstream() -> None:
    aiohttp = pytest.importorskip("aiohttp")
    from aiohttp import web

    proxy_module = _load_proxy_module()
    seen: Dict[str, object] = {}

    async def echo(request: web.Request) -> web.Response:
        seen["authorization"] = request.headers.get("Authorization")
        seen["x_api_key"] = request.headers.get("x-api-key")
        seen["body"] = await request.read()
        return web.json_response({"path": request.path_qs, "method": request.method})

    async def stream(request: web.Request) -> web.StreamResponse:
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        for index in range(3):
            await response.write(f"data: chunk-{index}\n\n".encode())
            await asyncio.sleep(0.01)
        return response

    async def websocket(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        async for msg in ws:
            await ws.send_str(f"echo:{msg.data}")
        return ws

    upstream_app = web.Application()
    upstream_app.router.add_route("*", "/echo", echo)
    upstream_app.router.add_get("/stream", stream)
    upstream_app.router.add_get("/ws", websocket)

    async def health(request: web.Request) -> web.Response:
        return web.json_response({"ok": True})

    upstream_app.router.add_get("/health", health)

    upstream_port, proxy_port = _free_port(), _free_port()
    api_key = "sk-proxy-secret"
    runners = []
    try:
        for app, port in (
            (upstream_app, upstream_port),
            (proxy_module.build_app(api_key, f"http://127.0.0.1:{upstream_port}", ["/health"]), proxy_port),
        ):
            runner = web.AppRunner(app)
            await runner.setup()
            await web.TCPSite(runner, "127.0.0.1", port).start()
            runners.append(runner)

        base = f"http://127.0.0.1:{proxy_port}"
        async with httpx.AsyncClient(base_url=base) as http:
            # No key / wrong key -> rejected before reaching the upstream
            assert (await http.get("/echo")).status_code == 401
            wrong = await http.get("/echo", headers={"Authorization": "Bearer nope"})
            assert wrong.status_code == 401 and wrong.json()["error"]["code"] == "invalid_api_key"
            assert seen == {}

            # Explicitly opened paths (health checks) need no key; nothing else is implicitly open
            assert (await http.get("/health")).status_code == 200
            assert (await http.get("/healthz")).status_code == 401

            # Bearer and x-api-key both work; the credential is stripped before the upstream sees it
            ok = await http.post("/echo?x=1", headers={"Authorization": f"Bearer {api_key}"}, content=b"payload")
            assert ok.status_code == 200 and ok.json() == {"path": "/echo?x=1", "method": "POST"}
            assert seen["authorization"] is None and seen["body"] == b"payload"
            assert (await http.get("/echo", headers={"x-api-key": api_key})).status_code == 200
            assert seen["x_api_key"] is None

            # Streaming responses pass through
            streamed = await http.get("/stream", headers={"Authorization": f"Bearer {api_key}"})
            assert streamed.text == "data: chunk-0\n\ndata: chunk-1\n\ndata: chunk-2\n\n"

            # Browser bootstrap: ?cw_token=<key> sets a cookie and redirects to the clean URL
            boot = await http.get(f"/echo?cw_token={api_key}&keep=1")
            assert boot.status_code == 302 and boot.headers["location"] == "/echo?keep=1"
            assert "cw_token=" in boot.headers["set-cookie"] and "HttpOnly" in boot.headers["set-cookie"]
            # The client's cookie jar now holds the cookie, so a plain request is authorized.
            assert (await http.get("/echo")).status_code == 200

        async with httpx.AsyncClient(base_url=base) as fresh:
            assert (await fresh.get("/echo?cw_token=wrong")).status_code == 401

        # WebSocket traffic is relayed too (Gradio / ComfyUI style UIs), and is key-protected
        async with aiohttp.ClientSession() as session:
            async with session.ws_connect(f"{base}/ws", headers={"Authorization": f"Bearer {api_key}"}) as ws:
                await ws.send_str("ping")
                assert (await ws.receive_str(timeout=5)) == "echo:ping"
            with pytest.raises(aiohttp.WSServerHandshakeError):
                await session.ws_connect(f"{base}/ws")
    finally:
        for runner in runners:
            await runner.cleanup()


def test_universal_launcher_runs_end_to_end(tmp_path: Path, monkeypatch, test_settings) -> None:
    """Execute the real notebook cells (patched by the engine exactly like a launch would) on this
    machine: start a demo server behind the auth proxy, verify the key is enforced, then stop it."""
    pytest.importorskip("aiohttp")
    home = tmp_path / "station"
    home.mkdir()
    monkeypatch.setenv("CW_STATION_HOME", str(home))
    monkeypatch.delenv("COLAB_WEB_MANAGED", raising=False)
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.syspath_prepend(str(home))
    sys.modules.pop("cw_station", None)

    port = _free_port()
    api_key = "sk-launcher-test-key"
    patched = tmp_path / "patched.ipynb"
    notebook_engine.build_patched_notebook(
        "Universal_App_Launcher",
        params={
            "USE_ISOLATED_VENV": False,
            "ENABLE_PUBLIC_TUNNEL": False,
            "PORT": port,
            "API_KEY": api_key,
            "START_COMMAND": f"{sys.executable} -m http.server {{PORT}} --bind 127.0.0.1",
            "WAIT_TIMEOUT_MINUTES": 1,
            "ACTION": "停止应用",
        },
        env_inject={},
        output_path=patched,
        selected_cells=[1, 2, 3, 4],
    )
    cells = ["".join(c["source"]) for c in json.loads(patched.read_text(encoding="utf-8"))["cells"]]
    setup_cell, install_cell, start_cell, ops_cell = cells[1:]  # cells[0] is the env-injection cell

    completed_cells = []

    def run_cell(source: str) -> None:
        # The env-injection cell normally defines colab_web_emit; stand in for it here.
        emit = lambda event, **data: completed_cells.append(data.get("index")) if event == "cell_ok" else None
        exec(compile(source, "<notebook-cell>", "exec"), {"__name__": "__main__", "colab_web_emit": emit})

    run_cell(setup_cell)
    import cw_station as cw

    try:
        run_cell(install_cell)
        run_cell(start_cell)

        state = cw.read_state("app")
        assert state["port"] == port and state["app_port"] == port + 1 and state["auth_proxy"] is True
        assert cw.pid_alive(state["pids"]["server"]) and cw.pid_alive(state["pids"]["proxy"])

        public = f"http://127.0.0.1:{port}/"
        assert cw.http_request(public)[0] == 401
        assert cw.http_request(public, headers={"Authorization": "Bearer wrong"})[0] == 401
        status, body = cw.http_request(public, headers=cw.auth_headers(api_key))
        assert status == 200 and b"Directory listing" in body
        # Announcing readiness must not hand the key back to the cell (it would be echoed to the logs).
        assert cw.announce("probe", port, api_key) is None
    finally:
        run_cell(ops_cell)  # ACTION = 停止应用
        sys.modules.pop("cw_station", None)

    assert cw.http_request(f"http://127.0.0.1:{port}/", headers=cw.auth_headers(api_key))[0] == 0
    assert not cw.pid_alive(state["pids"]["proxy"])
    # Each cell announced that it ran to its end, in order.
    assert completed_cells == [1, 2, 3, 4]


@pytest.mark.asyncio
async def test_real_cli_commands_for_cpu_runtimes_and_long_silent_cells(test_settings, monkeypatch, tmp_path) -> None:
    """The colab CLI takes no --gpu for a CPU runtime, and its `exec` aborts after 30 s without
    output unless a timeout is passed, which package installs and model downloads routinely exceed."""
    from contextlib import asynccontextmanager

    from app.services.colab_provider import RealColabCLIProvider

    provider = RealColabCLIProvider()
    commands = []

    @asynccontextmanager
    async def fake_env(_account):
        yield "colab", tmp_path / "sessions.json", {}

    async def fake_run(cmd, _env, _on_log, idle_timeout=None):
        commands.append(list(cmd))
        return 0, []

    async def on_log(_line: str) -> None:
        return None

    monkeypatch.setattr(provider, "_isolated_cli_env", fake_env)
    monkeypatch.setattr(provider, "_run_streaming", fake_run)
    account = type("Account", (), {"name": "acct-cli", "id": "a1"})()

    await provider.create_session(account=account, session_name="s-cpu", gpu_type="CPU", high_mem=False, on_log=on_log)
    await provider.create_session(account=account, session_name="s-gpu", gpu_type="T4", high_mem=True, on_log=on_log)
    assert "--gpu" not in commands[0]
    assert commands[1][commands[1].index("--gpu") + 1] == "T4" and "--high-mem" in commands[1]

    notebook = tmp_path / "nb.ipynb"
    notebook.write_text("{}", encoding="utf-8")
    await provider.exec_notebook(account=account, session_name="s-gpu", notebook_path=notebook, on_log=on_log)
    exec_cmd = commands[2]
    assert exec_cmd[exec_cmd.index("--timeout") + 1] == "1800"  # far above the CLI's 30 s default

    test_settings.colab_exec_idle_timeout_seconds = 900
    await provider.exec_notebook(account=account, session_name="s-gpu", notebook_path=notebook, on_log=on_log)
    assert commands[3][commands[3].index("--timeout") + 1] == "900"


@pytest.mark.asyncio
async def test_high_ram_shape_falls_back_and_cli_errors_are_readable(test_settings, monkeypatch, tmp_path) -> None:
    """Observed on Colab: T4 with the high-RAM shape answers 503 while the standard T4 is free."""
    from contextlib import asynccontextmanager

    from app.services.colab_provider import RealColabCLIProvider, _summarize_cli_failure

    traceback_lines = [
        "[colab] Creating session 's'...",
        "╭───────────────────── Traceback (most recent call last) ──────────────────────╮",
        "│   241 │   │   │   │   response=response,                                     │",
        "╰──────────────────────────────────────────────────────────────────────────────╯",
        "ColabRequestError: Failed to issue request POST ",
        "https://colab.research.google.com/tun/m/assign?nbh=abc&variant=GPU&accelerator=T4&shape=hm: Service Unavailable",
    ]
    summary = _summarize_cli_failure(traceback_lines)
    assert summary.startswith("ColabRequestError: Failed to issue request POST")
    assert summary.endswith("Service Unavailable") and "│" not in summary
    assert _summarize_cli_failure([]) == "no output"

    provider = RealColabCLIProvider()
    commands, logs = [], []

    @asynccontextmanager
    async def fake_env(_account):
        yield "colab", tmp_path / "sessions.json", {}

    envs = []

    async def fake_run(cmd, env, _on_log, idle_timeout=None):
        commands.append(list(cmd))
        envs.append(dict(env))
        return (1, traceback_lines) if "--high-mem" in cmd else (0, ["[colab] Session READY."])

    async def on_log(line: str) -> None:
        logs.append(line)

    monkeypatch.setattr(provider, "_isolated_cli_env", fake_env)
    monkeypatch.setattr(provider, "_run_streaming", fake_run)
    account = type("Account", (), {"name": "acct-cli", "id": "a1"})()

    await provider.create_session(account=account, session_name="s", gpu_type="T4", high_mem=True, on_log=on_log)
    assert "--high-mem" in commands[0] and "--high-mem" not in commands[1]
    assert any("standard shape" in line for line in logs)
    # The high-RAM attempt fails fast; the fallback keeps the CLI's normal retry behaviour.
    assert envs[0].get("COLAB_CLI_ASSIGN_RETRIES") == "0" and "COLAB_CLI_ASSIGN_RETRIES" not in envs[1]

    # CLI 0.8.x words the same refusal differently; it must still fall back.
    cli_08_refusal = [
        "[colab] Creating session 's'...",
        "[colab] Backend returned HTTP 503 while allocating T4. If this is a newly entitled or first-time "
        "Colab account, open https://colab.research.google.com/ once in a browser to accept the Colab Terms",
    ]
    commands.clear()

    async def fake_run_08(cmd, env, _on_log, idle_timeout=None):
        commands.append(list(cmd))
        return (1, cli_08_refusal) if "--high-mem" in cmd else (0, ["[colab] Session READY."])

    monkeypatch.setattr(provider, "_run_streaming", fake_run_08)
    await provider.create_session(account=account, session_name="s", gpu_type="T4", high_mem=True, on_log=on_log)
    assert len(commands) == 2 and "--high-mem" not in commands[1]

    # While the scheduler is polling for a free GPU, every attempt fails fast (no CLI-side retries).
    envs.clear()

    async def fake_run_envs(cmd, env, _on_log, idle_timeout=None):
        envs.append(dict(env))
        return 0, ["[colab] Session READY."]

    monkeypatch.setattr(provider, "_run_streaming", fake_run_envs)
    await provider.create_session(
        account=account, session_name="s", gpu_type="A100", high_mem=False, on_log=on_log, fail_fast=True
    )
    await provider.create_session(account=account, session_name="s", gpu_type="A100", high_mem=False, on_log=on_log)
    assert envs[0].get("COLAB_CLI_ASSIGN_RETRIES") == "0" and "COLAB_CLI_ASSIGN_RETRIES" not in envs[1]

    # G4 and H100 exist in one shape only: Colab answers HTTP 400 to their high-RAM shape even on an
    # entitled account (the CLI words that as a missing entitlement), so the flag is never sent.
    commands.clear()
    logs.clear()

    async def fake_run_ok(cmd, env, _on_log, idle_timeout=None):
        commands.append(list(cmd))
        return 0, ["[colab] Session READY."]

    monkeypatch.setattr(provider, "_run_streaming", fake_run_ok)
    for gpu in ("G4", "h100", "L4"):
        await provider.create_session(account=account, session_name="s", gpu_type=gpu, high_mem=True, on_log=on_log)
    assert len(commands) == 3 and not any("--high-mem" in cmd for cmd in commands)
    assert any("single machine shape" in line for line in logs)

    # Any other accelerator whose high-RAM shape is refused with a 400 is retried without it...
    rejection = [
        "[colab] Creating session 's'...",
        "[colab] Backend rejected accelerator 'X9'. You may not have quota or entitlement for this "
        "accelerator on your account. Try a different one (e.g. --gpu T4) or omit --gpu/--tpu for a CPU runtime.",
    ]
    commands.clear()
    logs.clear()

    async def fake_run_400(cmd, env, _on_log, idle_timeout=None):
        commands.append(list(cmd))
        return (1, rejection) if "--high-mem" in cmd else (0, ["[colab] Session READY."])

    monkeypatch.setattr(provider, "_run_streaming", fake_run_400)
    await provider.create_session(account=account, session_name="s", gpu_type="X9", high_mem=True, on_log=on_log)
    assert len(commands) == 2 and "--high-mem" in commands[0] and "--high-mem" not in commands[1]
    assert any("refused the high-RAM shape of X9" in line for line in logs)

    # ...and an account that really lacks the accelerator is refused without the flag too: that is final.
    commands.clear()

    async def fake_run_no_entitlement(cmd, env, _on_log, idle_timeout=None):
        commands.append(list(cmd))
        return 1, rejection

    monkeypatch.setattr(provider, "_run_streaming", fake_run_no_entitlement)
    with pytest.raises(RuntimeError, match="rejected accelerator"):
        await provider.create_session(account=account, session_name="s", gpu_type="X9", high_mem=True, on_log=on_log)
    assert len(commands) == 2

    # A genuine failure still surfaces, with the readable reason.
    async def always_fail(cmd, _env, _on_log, idle_timeout=None):
        return 1, [line.replace("&shape=hm", "") for line in traceback_lines]

    monkeypatch.setattr(provider, "_run_streaming", always_fail)
    with pytest.raises(RuntimeError) as excinfo:
        await provider.create_session(account=account, session_name="s", gpu_type="L4", high_mem=False, on_log=on_log)
    assert "Service Unavailable" in str(excinfo.value) and "│" not in str(excinfo.value)


@pytest.mark.asyncio
async def test_exec_retries_a_dropped_kernel_connection_and_never_hangs(test_settings, monkeypatch, tmp_path) -> None:
    """Observed on Colab: right after a VM is assigned, `colab exec` can print "Connection was lost."
    before the first cell and then never exit."""
    import sys as _sys
    from contextlib import asynccontextmanager

    from app.services import colab_provider
    from app.services.colab_provider import RealColabCLIProvider

    provider = RealColabCLIProvider()
    account = type("Account", (), {"name": "acct-cli", "id": "a1"})()
    notebook = tmp_path / "nb.ipynb"
    notebook.write_text("{}", encoding="utf-8")
    logs = []

    async def on_log(line: str) -> None:
        logs.append(line)

    @asynccontextmanager
    async def fake_env(_account):
        yield "colab", tmp_path / "sessions.json", {}

    monkeypatch.setattr(provider, "_isolated_cli_env", fake_env)
    monkeypatch.setattr(colab_provider.asyncio, "sleep", lambda *_a, **_k: _noop())

    # 1. Dropped before any cell ran: retried, then succeeds.
    outcomes = [
        (1, ["[colab] Parsing notebook 'nb.ipynb'...", "RuntimeError: Connection was lost."]),
        (0, ["[colab] Executing cell 1/2...", "done"]),
    ]

    async def flaky(cmd, _env, _on_log, idle_timeout=None):
        return outcomes.pop(0)

    monkeypatch.setattr(provider, "_run_streaming", flaky)
    await provider.exec_notebook(account=account, session_name="s", notebook_path=notebook, on_log=on_log)
    assert outcomes == [] and any("retrying (1/2)" in line for line in logs)

    # 2. Dropped after a cell started: not retried (the cell may have had side effects).
    async def mid_run(cmd, _env, _on_log, idle_timeout=None):
        return 1, ["[colab] Executing cell 1/2...", "RuntimeError: Connection was lost."]

    monkeypatch.setattr(provider, "_run_streaming", mid_run)
    with pytest.raises(RuntimeError, match="Connection was lost"):
        await provider.exec_notebook(account=account, session_name="s", notebook_path=notebook, on_log=on_log)

    # 3. The streaming runner itself stops a CLI that reports the loss and then hangs.
    monkeypatch.undo()
    monkeypatch.setattr(colab_provider, "_FATAL_EXIT_GRACE_SECONDS", 0.5)
    hang = [_sys.executable, "-c", "import time; print('RuntimeError: Connection was lost.', flush=True); time.sleep(60)"]
    rc, lines = await RealColabCLIProvider()._run_streaming(hang, {}, on_log)
    assert rc == colab_provider._ABORTED_EXIT_CODE
    assert "did not exit after losing the kernel connection" in lines[-1]

    # ...and one that simply goes silent for longer than the idle limit.
    silent = [_sys.executable, "-c", "import time; print('started', flush=True); time.sleep(60)"]
    rc, lines = await RealColabCLIProvider()._run_streaming(silent, {}, on_log, idle_timeout=0.5)
    assert rc == colab_provider._ABORTED_EXIT_CODE and "No output for" in lines[-1]


@pytest.mark.asyncio
async def test_cancelling_streaming_cli_reaps_pending_allocation(monkeypatch) -> None:
    from app.services.colab_provider import RealColabCLIProvider

    # Use a real, local process so a missing kill/wait can't hide behind a mocked CLI.
    started = asyncio.Event()
    child = await asyncio.create_subprocess_exec(
        sys.executable, '-c', "import time; print('waiting', flush=True); time.sleep(60)",
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
    )

    async def spawn(*args, **kwargs):
        return child

    async def on_log(line: str) -> None:
        if line == 'waiting':
            started.set()

    monkeypatch.setattr(asyncio, 'create_subprocess_exec', spawn)
    task = asyncio.create_task(RealColabCLIProvider()._run_streaming(['colab', 'new'], {}, on_log))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=5)
        assert child.returncode is not None
    finally:
        if child.returncode is None:
            child.kill()
            await child.wait()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def _noop() -> None:
    return None


def test_failed_notebook_cells_are_detected_despite_exit_code_zero(tmp_path, test_settings) -> None:
    """Observed on Colab: a cell raised (the server crashed on start) while `colab exec` exited 0,
    so the machine was reported as running with nothing listening."""
    from app.services.colab_provider import _raise_if_cell_failed

    patched = tmp_path / "patched.ipynb"
    notebook_engine.build_patched_notebook(
        "Speaches_Audio_Station", params={}, env_inject={}, output_path=patched, selected_cells=[1, 2, 3]
    )
    nb = json.loads(patched.read_text(encoding="utf-8"))
    assert nb["metadata"]["colab_web"] == {"expected_cell_reports": 3}
    # The completion event is the last statement of every executed cell (not of the env cell).
    sources = ["".join(c["source"]) for c in nb["cells"]]
    assert "cell_ok" not in sources[0]
    assert [src.rstrip().splitlines()[-1] for src in sources[1:]] == [
        "colab_web_emit('cell_ok', index=1)",
        "colab_web_emit('cell_ok', index=2)",
        "colab_web_emit('cell_ok', index=3)",
    ]
    for src in sources:
        compile(src, "<patched>", "exec")

    def ok(index: int) -> str:
        return '@@COLAB_WEB_EVENT:{"event": "cell_ok", "data": {"index": %d}}' % index

    _raise_if_cell_failed(patched, [ok(1), "installing...", ok(2), ok(3)])  # all good: no error

    failing_output = [
        ok(1),
        ok(2),
        "  [Speaches] ValueError: Key backend: 'module://x' is not a valid value for backend",
        "\x1b[0;31mRuntimeError\x1b[0m: Speaches启动失败，详见上方日志",
        "[colab] Saving notebook with outputs to 'out.ipynb'...",
    ]
    with pytest.raises(RuntimeError) as excinfo:
        _raise_if_cell_failed(patched, failing_output)
    message = str(excinfo.value)
    assert message.startswith("Notebook cell 3 of 3 did not finish: RuntimeError: Speaches启动失败")
    assert "\x1b" not in message

    # Notebooks that were not patched by the engine are left alone.
    plain = tmp_path / "plain.ipynb"
    plain.write_text(json.dumps({"cells": [], "metadata": {}}), encoding="utf-8")
    _raise_if_cell_failed(plain, [])
    _raise_if_cell_failed(tmp_path / "missing.ipynb", [])


def test_station_child_processes_do_not_inherit_kernel_only_settings(tmp_path, monkeypatch) -> None:
    spec = importlib.util.spec_from_file_location("cw_station_probe", STATION_DIR / "cw_station.py")
    cw = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cw)

    monkeypatch.setenv("MPLBACKEND", "module://matplotlib_inline.backend_inline")
    monkeypatch.setenv("CW_UNRELATED_SETTING", "stays")
    env = cw.child_env()
    assert "MPLBACKEND" not in env
    assert env["CW_UNRELATED_SETTING"] == "stays"
    explicit = cw.child_env({"MPLBACKEND": "x", "A": "1"})
    assert explicit == {"A": "1"}

    # ...including for programs started through the helpers.
    out = tmp_path / "env.txt"
    proc = cw.start_background(
        [sys.executable, "-c", "import os; print(os.environ.get('MPLBACKEND', 'unset'))"], out
    )
    proc.wait(timeout=20)
    assert out.read_text().strip() == "unset"


def test_speaches_station_patches_the_mandarin_language_code(tmp_path) -> None:
    """Kokoro tags Mandarin voices "zh"; espeak-ng only accepts "cmn" (seen failing on a T4)."""
    source = (STATION_DIR / "speaches.station.py").read_text(encoding="utf-8")
    start = source.index("kokoro_py = repo_dir")
    end = source.index("print(\"🔧", start)
    end = source.index("\n", end) + 1
    patch_snippet = source[start:end]

    upstream = (
        "    def handle_speech_request(self, request):\n"
        "        voice_language = next(v.language for v in VOICES if v.name == request.voice)\n"
        "        with self.load_model(request.model) as tts:\n"
        "            stream = tts.create_stream(request.text, request.voice, lang=voice_language)\n"
    )
    kokoro = tmp_path / "src" / "speaches" / "executors" / "kokoro.py"
    kokoro.parent.mkdir(parents=True)
    kokoro.write_text(upstream, encoding="utf-8")

    for _ in range(2):  # idempotent
        exec(compile(patch_snippet, "<patch>", "exec"), {"repo_dir": tmp_path})
    patched = kokoro.read_text(encoding="utf-8")
    assert patched.count("colab-web: espeak") == 1

    namespace = {"VOICES": [type("V", (), {"name": "zf_xiaoxiao", "language": "zh"})(),
                            type("V", (), {"name": "af_heart", "language": "en-us"})()]}
    exec(compile("class Executor:\n" + patched, "kokoro.py", "exec"), namespace)
    handle = namespace["Executor"].handle_speech_request
    seen = {}

    class Tts:
        def create_stream(self, text, voice, lang):
            seen[voice] = lang

    class Mgr:
        def load_model(self, _model):
            import contextlib
            return contextlib.nullcontext(Tts())

    for voice in ("zf_xiaoxiao", "af_heart"):
        handle(Mgr(), type("R", (), {"voice": voice, "model": "m", "text": "t"})())
    assert seen == {"zf_xiaoxiao": "cmn", "af_heart": "en-us"}


def test_ollama_station_explains_failed_pulls_and_oversized_models(tmp_path, monkeypatch) -> None:
    """New-architecture models (qwen4...) need a recent Ollama and a big GPU: say so instead of guessing."""
    source = (STATION_DIR / "ollama.station.py").read_text(encoding="utf-8")
    start = source.index("def explain_pull_failure")
    helpers: Dict[str, object] = {}
    exec(compile(source[start : source.index("models = cw.split_list(MODELS)")], "<ollama>", "exec"), helpers)
    explain, fit = helpers["explain_pull_failure"], helpers["vram_fit_warnings"]

    too_old = explain(
        "qwen4",
        "pull model manifest: 412: \n\nThe model you are attempting to pull requires a newer version of Ollama.",
        "0.40.12",
    )
    assert "0.40.12" in too_old and "OLLAMA_VERSION 留空" in too_old
    assert "核对名称" in explain("qwen9", "pull model manifest: file does not exist", "0.40.21")
    assert "磁盘空间不足" in explain("qwen4", "write /root/x: no space left on device", "0.40.21")
    assert explain("qwen4", "", "0.40.21").startswith("模型 qwen4 拉取失败：原因未知")

    gib = 1024**3
    warnings = fit([("qwen4:latest", 37 * gib), ("nomic-embed-text", int(0.3 * gib))], 22.5)
    assert len(warnings) == 1 and "qwen4:latest" in warnings[0] and "37.0 GB" in warnings[0]
    assert fit([("qwen4:latest", 37 * gib)], 79.6) == []
    assert fit([("qwen4:latest", 37 * gib)], 0.0) == []  # no GPU visible: nothing to compare against

    # The VRAM figure comes from nvidia-smi.
    spec = importlib.util.spec_from_file_location("cw_station_gpu_probe", STATION_DIR / "cw_station.py")
    cw = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cw)
    fake = tmp_path / "nvidia-smi"
    fake.write_text("#!/bin/sh\necho 81559\n", encoding="utf-8")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")
    assert round(cw.gpu_memory_gib(), 1) == 79.6
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    assert cw.gpu_memory_gib() == 0.0


def test_external_llm_stations_offer_qwen4(test_settings) -> None:
    """The vLLM and llama.cpp stations expose what a Qwen4 launch needs as form fields."""
    vllm = {p.name: p for p in notebook_engine.get_notebook("vLLM_H100_Coding_Station").params}
    assert "qwen4" in vllm["TOOL_CALL_PARSER"].choices and "qwen4" in vllm["REASONING_PARSER"].choices
    assert "nvfp4" in vllm["KV_CACHE_DTYPE"].choices
    assert vllm["ENABLE_MTP_SPECULATIVE"].default is True and vllm["AUTO_UPGRADE_VLLM_FOR_NEW_ARCH"].default is True
    # Existing presets keep working: the defaults are the same strings as before.
    assert vllm["TOOL_CALL_PARSER"].default.startswith("auto") and vllm["REASONING_PARSER"].default.startswith("none")

    llama = {p.name: p for p in notebook_engine.get_notebook("LlamaCPP_H100_GGUF_Station").params}
    qwen4_presets = [c for c in llama["MODEL_PRESET"].choices if c.startswith("Qwen4-35B-A3B")]
    assert len(qwen4_presets) == 2 and llama["MODEL_PRESET"].default.startswith("DavidAU")
    assert llama["QWEN4_PROFILE"].default.startswith("stable") and len(llama["QWEN4_PROFILE"].choices) == 2
    assert llama["BINARY_CACHE_MAX_AGE_DAYS"].default == 7


def test_gpu_profile_follows_the_assigned_card() -> None:
    from app.services.orchestrator import params_for_gpu

    profiles = {"A100": {"LTX25_VARIANT": "int8", "VRAM_MODE": "auto"}, "G4": {"LTX25_VARIANT": "bf16"}}
    merged, applied = params_for_gpu(profiles, "a100", {"LTX25_VARIANT": "bf16", "PORT": 8188})
    assert merged == {"LTX25_VARIANT": "int8", "VRAM_MODE": "auto", "PORT": 8188}
    assert applied == {"LTX25_VARIANT": "int8", "VRAM_MODE": "auto"}
    # A value the user chose for this launch wins over the profile.
    merged, applied = params_for_gpu(profiles, "A100", {"LTX25_VARIANT": "bf16"}, pinned=["LTX25_VARIANT"])
    assert merged["LTX25_VARIANT"] == "bf16" and applied == {"VRAM_MODE": "auto"}
    assert params_for_gpu(profiles, "T4", {"X": 1}) == ({"X": 1}, {})


def test_comfyui_gpu_profiles_name_real_notebook_choices(test_settings) -> None:
    """Every per-GPU value in the manifest is one of the ComfyUI notebook's own form choices."""
    nb = notebook_engine.get_notebook("ComfyUI_PRO6000_Video_Studio")
    fields = {p.name: p for p in nb.params}
    assert {"G4", "H100", "A100", "L4"} <= set(nb.gpu_params)
    assert nb.gpu_params["A100"]["LTX25_VARIANT"].startswith("distilled-int8")
    assert nb.gpu_params["G4"]["LTX25_VARIANT"].startswith("distilled-bf16")
    for gpu, values in nb.gpu_params.items():
        for name, value in values.items():
            assert value in fields[name].choices, (gpu, name, value)


def test_managed_comfy_launch_finishes_at_readiness(test_settings, tmp_path: Path) -> None:
    """The interactive station used to block `colab exec` until it had unassigned the GPU."""
    nb = notebook_engine.get_notebook("ComfyUI_PRO6000_Video_Studio")
    original = Path(nb.path).read_bytes()
    result = notebook_engine.build_patched_notebook(
        nb.id, nb.gpu_params["L4"], {}, tmp_path / "managed.ipynb", selected_cells=[6]
    )
    patched = json.loads(result.read_text())
    source = "".join(patched["cells"][1]["source"])
    compile(source, "managed-launch", "exec")
    assert Path(nb.path).read_bytes() == original
    assert 'VRAM_MODE = "--lowvram' in source and 'comfy_cmd.append("--lowvram")' in source
    assert "start_new_session=True" in source
    assert "comfy_proc.wait()" not in source and "runtime.unassign()" not in source
    assert "wait_and_expose" not in source and "idle_watchdog" not in source
    assert source.index("/system_stats") < source.index("colab_web_emit('cell_ok'")
    assert patched["metadata"]["colab_web"]["expected_cell_reports"] == 1


@pytest.mark.asyncio
async def test_comfy_fallback_persists_profile_only_on_runtime(db_session, monkeypatch) -> None:
    from app.models import ColabAccount, NotebookLastConfig
    from app.schemas import RuntimeLaunchRequest
    from app.services.colab_provider import get_colab_provider
    from app.services.orchestrator import orchestrator

    account = ColabAccount(name="fallback-test")
    db_session.add(account)
    await db_session.commit()
    nb = notebook_engine.get_notebook("ComfyUI_PRO6000_Video_Studio")
    defaults = {p.name: p.default for p in nb.params if p.name in ("LTX25_VARIANT", "VRAM_MODE")}
    provider = get_colab_provider()
    attempts = []
    launched = []
    cli_outputs = []

    async def allocate(**kwargs):
        attempts.append(kwargs["gpu_type"])
        if kwargs["gpu_type"] == "G4":
            raise RuntimeError("GPU unavailable")

    async def capture(**kwargs):
        notebook = kwargs["notebook_path"]
        cli_output = notebook.with_name(f"{notebook.stem}_output.ipynb")
        cli_output.write_text("simulated CLI output")
        cli_outputs.append(cli_output)
        data = json.loads(notebook.read_text())
        launched.append("".join(line for c in data["cells"] for line in c["source"]))

    monkeypatch.setattr(provider, "create_session", allocate)
    monkeypatch.setattr(provider, "exec_notebook", capture)
    request = RuntimeLaunchRequest(
        account_id=account.id, notebook_id=nb.id, gpu_type="G4", gpu_strategy="fallback",
        gpu_candidates=["G4", "L4"], mount_drive=False, params=defaults,
    )
    rt = await orchestrator.launch_runtime(db_session, request)
    running = await orchestrator.wait_until_running(rt.id, timeout_seconds=5)
    assert attempts == ["G4", "L4"] and running.gpu_type == "L4"
    assert not cli_outputs[0].exists()
    effective = json.loads(running.params_json)
    assert effective["LTX25_VARIANT"].startswith("distilled-int8")
    assert effective["VRAM_MODE"].startswith("--lowvram")
    assert 'LTX25_VARIANT = "distilled-int8' in launched[0] and 'VRAM_MODE = "--lowvram' in launched[0]
    remembered = await db_session.get(NotebookLastConfig, nb.id)
    assert json.loads(remembered.params_json) == defaults
