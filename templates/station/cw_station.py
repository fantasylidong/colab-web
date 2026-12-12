"""Shared helpers for Colab Web "station" notebooks (embedded verbatim into each notebook's first cell).

Works both when the notebook is launched unattended by Colab Web (COLAB_WEB_MANAGED=1: the control
plane injects API_KEY, owns the public tunnel and reads @@COLAB_WEB_EVENT lines) and when a human runs
the cells by hand in the Colab UI (a random key is generated and an optional quick tunnel is opened).
"""
import json
import os
import re
import secrets
import shlex
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HOME = Path(os.environ.get("CW_STATION_HOME", "/content"))
STATE_DIR = HOME / ".colab_web_station"
PROXY_SCRIPT = HOME / "colab_web_auth_proxy.py"


def managed():
    """True when launched by the Colab Web control plane rather than by hand."""
    return os.environ.get("COLAB_WEB_MANAGED") == "1"


def emit(event, **data):
    """Structured telemetry line picked up by Colab Web (harmless plain output otherwise)."""
    print("@@COLAB_WEB_EVENT:" + json.dumps({"event": event, "data": data}, ensure_ascii=False), flush=True)


# ---------------------------------------------------------------- state


def write_state(name, data):
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    (STATE_DIR / f"{name}.json").write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def read_state(name, default=None):
    path = STATE_DIR / f"{name}.json"
    if not path.exists():
        return {} if default is None else default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return {} if default is None else default


def resolve_api_key(param_value, station):
    """Key precedence: explicit form value > key injected by Colab Web > key from a previous run > new."""
    key = (param_value or "").strip() or os.environ.get("API_KEY", "").strip()
    if not key:
        key = str(read_state(station).get("api_key") or "")
    if not key:
        key = "sk-colab-" + secrets.token_urlsafe(18)
    return key


def mask(secret):
    return secret[:8] + "…" + secret[-4:] if len(secret) > 14 else "***"


def split_list(raw):
    """'a, b\\nc' -> ['a', 'b', 'c'] (commas / newlines / semicolons, blanks dropped)."""
    return [item.strip() for item in re.split(r"[,;\n]+", raw or "") if item.strip()]


# ---------------------------------------------------------------- processes


# Set by the notebook kernel for itself. A separate program (often in its own virtualenv) that
# inherits them breaks: MPLBACKEND names the kernel's inline backend, which matplotlib elsewhere
# rejects at import time.
_KERNEL_ONLY_ENV = ("MPLBACKEND",)


def child_env(env=None):
    """Environment for a child process: the given one (or ours) without kernel-only variables."""
    cleaned = dict(os.environ if env is None else env)
    for name in _KERNEL_ONLY_ENV:
        cleaned.pop(name, None)
    return cleaned


def run(cmd, env=None, cwd=None, check=True):
    """Run a command, streaming its output; raises on failure when check=True."""
    shown = cmd if isinstance(cmd, str) else " ".join(shlex.quote(str(c)) for c in cmd)
    print("▶", shown, flush=True)
    return subprocess.run(cmd, shell=isinstance(cmd, str), env=child_env(env), cwd=cwd, check=check)


def start_background(cmd, log_path, env=None, cwd=None):
    """Start a detached long-running process whose output goes to log_path."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_fp = open(log_path, "w", encoding="utf-8")
    return subprocess.Popen(
        cmd,
        shell=isinstance(cmd, str),
        stdout=log_fp,
        stderr=subprocess.STDOUT,
        env=child_env(env),
        cwd=cwd,
        start_new_session=True,
    )


def stop_pid(pid, grace_seconds=8):
    """Terminate a process group started by start_background (TERM, then KILL)."""
    if not pid:
        return False
    try:
        pgid = os.getpgid(int(pid))
    except (ProcessLookupError, PermissionError, ValueError):
        return False
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(pgid, sig)
        except (ProcessLookupError, PermissionError):
            return True
        deadline = time.time() + grace_seconds
        while time.time() < deadline:
            try:
                os.killpg(pgid, 0)
            except (ProcessLookupError, PermissionError):
                # Group is gone (some kernels answer EPERM for a group of already-reaped processes).
                return True
            time.sleep(0.3)
    return True


def pid_alive(pid):
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
        return True
    except (ProcessLookupError, PermissionError, ValueError):
        return False


def tail(log_path, lines=40):
    path = Path(log_path)
    if not path.exists():
        return ""
    return "\n".join(path.read_text(encoding="utf-8", errors="ignore").splitlines()[-lines:])


# ---------------------------------------------------------------- HTTP


def http_request(url, method="GET", headers=None, json_body=None, data=None, timeout=30):
    """Small urllib wrapper -> (status, body_bytes). Never raises: HTTP errors return their status,
    connection failures (server not up yet, timeout) return status 0 with the reason as body."""
    hdrs = dict(headers or {})
    if json_body is not None:
        data = json.dumps(json_body).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()
    except (urllib.error.URLError, OSError) as exc:
        return 0, str(exc).encode("utf-8")


def multipart_body(fields, files):
    """Encode a multipart/form-data body. files: {field: (filename, bytes, content_type)}."""
    boundary = "----cwstation" + secrets.token_hex(12)
    chunks = []
    for name, value in (fields or {}).items():
        chunks.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode("utf-8")
        )
    for name, (filename, content, content_type) in (files or {}).items():
        chunks.append(
            (
                f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'
                f"Content-Type: {content_type}\r\n\r\n"
            ).encode("utf-8")
            + content
            + b"\r\n"
        )
    chunks.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def auth_headers(api_key):
    return {"Authorization": f"Bearer {api_key}"} if api_key else {}


def model_list(body):
    """Normalise a /v1/models answer to a list of dicts (accepts OpenAI lists and uid-keyed maps)."""
    try:
        payload = json.loads(body)
    except ValueError:
        return []
    if isinstance(payload, dict) and isinstance(payload.get("data"), list):
        return [m for m in payload["data"] if isinstance(m, dict)]
    if isinstance(payload, dict):
        return [{"id": uid, **meta} for uid, meta in payload.items() if isinstance(meta, dict)]
    if isinstance(payload, list):
        return [m for m in payload if isinstance(m, dict)]
    return []


def wait_http(urls, headers=None, timeout_minutes=10, proc=None, log_path=None, label="服务"):
    """Poll until any URL answers 200. Fails fast (with the log tail) if the process dies."""
    urls = [urls] if isinstance(urls, str) else list(urls)
    deadline = time.time() + timeout_minutes * 60
    shown = 0
    while time.time() < deadline:
        if log_path and Path(log_path).exists():
            text = Path(log_path).read_text(encoding="utf-8", errors="ignore")
            for line in text[shown:].splitlines():
                if re.search(r"error|traceback|download|loading|listening|started|running on", line, re.I):
                    print(f"  [{label}]", line[:180], flush=True)
            shown = len(text)
        if proc is not None and proc.poll() is not None:
            print(f"\n❌ {label}进程提前退出（exit={proc.returncode}），最后 40 行日志：\n{tail(log_path)}")
            raise RuntimeError(f"{label}启动失败，详见上方日志")
        for url in urls:
            status, _ = http_request(url, headers=headers, timeout=3)
            if status == 200:
                return url
        time.sleep(2)
    print(f"\n❌ 等待 {timeout_minutes} 分钟仍未就绪，最后 40 行日志：\n{tail(log_path)}")
    raise TimeoutError(f"{label}在 {timeout_minutes} 分钟内未就绪")


# ---------------------------------------------------------------- tooling


def ensure_uv():
    """uv gives each server its own isolated virtualenv so Colab's preinstalled stack is never touched."""
    if shutil.which("uv"):
        return shutil.which("uv")
    run([sys.executable, "-m", "pip", "install", "-q", "uv"])
    return shutil.which("uv") or str(Path(sys.executable).with_name("uv"))


def ensure_venv(venv_dir, python_version="3.12"):
    venv_dir = Path(venv_dir)
    if not (venv_dir / "bin" / "python").exists():
        run([ensure_uv(), "venv", str(venv_dir), "--python", python_version])
    return venv_dir


def venv_pip_install(venv_dir, packages, extra_args=()):
    run([ensure_uv(), "pip", "install", "--python", str(Path(venv_dir) / "bin" / "python"), *extra_args, *packages])


def nvidia_library_path(venv_dir):
    """LD_LIBRARY_PATH entries for CUDA libs shipped as pip wheels (needed by ctranslate2 / onnxruntime)."""
    libs = sorted(str(p) for p in Path(venv_dir).glob("lib/python*/site-packages/nvidia/*/lib"))
    current = os.environ.get("LD_LIBRARY_PATH", "")
    return ":".join(libs + ([current] if current else []))


def gpu_summary():
    """One-line GPU description, or '' when no NVIDIA GPU is visible."""
    if not shutil.which("nvidia-smi"):
        return ""
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        capture_output=True,
        text=True,
    )
    return out.stdout.strip().splitlines()[0] if out.returncode == 0 and out.stdout.strip() else ""


def gpu_memory_gib():
    """Total memory of the first NVIDIA GPU in GiB, or 0.0 when there is none."""
    if not shutil.which("nvidia-smi"):
        return 0.0
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
    )
    try:
        return float(out.stdout.strip().splitlines()[0]) / 1024.0 if out.returncode == 0 else 0.0
    except (IndexError, ValueError):
        return 0.0


def free_port(port):
    """Kill whatever still listens on a TCP port (stale server from a previous run)."""
    if shutil.which("fuser"):
        subprocess.run(["fuser", "-k", f"{int(port)}/tcp"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(1)


# ---------------------------------------------------------------- auth proxy & public tunnel


def start_auth_proxy(listen_port, upstream_port, api_key, open_paths=(), python=None):
    """Guard a keyless service on upstream_port with api_key, exposed on listen_port."""
    if not PROXY_SCRIPT.exists():
        raise RuntimeError(f"缺少 {PROXY_SCRIPT}，请先运行第 1 步。")
    python = python or sys.executable
    probe = subprocess.run([python, "-c", "import aiohttp"], capture_output=True)
    if probe.returncode != 0:
        run([python, "-m", "pip", "install", "-q", "aiohttp"])
    free_port(listen_port)
    cmd = [python, str(PROXY_SCRIPT), "--listen-port", str(listen_port), "--upstream", f"http://127.0.0.1:{upstream_port}"]
    for path in open_paths:
        cmd += ["--open-path", path]
    env = dict(os.environ, CW_PROXY_API_KEY=api_key)
    return start_background(cmd, STATE_DIR / f"auth_proxy_{listen_port}.log", env=env)


def open_public_tunnel(port, enabled=True):
    """Hand-run notebooks get a temporary trycloudflare URL. Under Colab Web the control plane owns
    ingress (named tunnel / SSH forward), so nothing is started here."""
    if managed() or not enabled:
        return ""
    binary = Path("/usr/local/bin/cloudflared")
    if not binary.exists():
        run(
            [
                "curl", "-fsSL", "-o", str(binary),
                "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
            ]
        )
        binary.chmod(0o755)
    log_path = STATE_DIR / f"cloudflared_{port}.log"
    subprocess.run(["pkill", "-f", f"cloudflared tunnel.*127.0.0.1:{port}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    start_background([str(binary), "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{port}"], log_path)
    pattern = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")
    for _ in range(40):
        match = pattern.search(log_path.read_text(encoding="utf-8", errors="ignore")) if log_path.exists() else None
        if match:
            return match.group(0)
        time.sleep(1)
    print("⚠️ 未能获取临时公网地址，可查看日志：", log_path)
    return ""


def announce(station, port, api_key, public_url="", routes=(), extra=None):
    """Persist runtime info, tell Colab Web the service is ready, and print how to connect."""
    info = {
        "station": station,
        "port": int(port),
        "api_key": api_key,
        "local_base_url": f"http://127.0.0.1:{port}",
        "public_url": public_url,
        "routes": list(routes),
        "started_at": int(time.time()),
    }
    info.update(extra or {})
    write_state(station, info)
    emit("service_ready", station=station, port=int(port), routes=list(routes), public_url=public_url, **(extra or {}))
    print("\n" + "=" * 72)
    print(f"✅ {station} 已就绪  |  本机端口 {port}")
    if public_url:
        print(f"🌐 临时公网地址 : {public_url}")
    if managed():
        print("🔐 API Key      : 由 Colab Web 控制面托管（请使用控制面签发的 cw_ 虚拟 Key 访问网关）")
    else:
        print(f"🔐 API Key      : {api_key}")
    for route in routes:
        print(f"   · {route}")
    print("=" * 72)
    # Deliberately returns nothing: as the last expression of a cell, a returned dict would be echoed
    # into the output (and the control plane's logs) together with the service key.
