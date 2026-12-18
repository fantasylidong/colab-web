from __future__ import annotations

import asyncio
import json
import math
import os
import re
import shlex
import shutil
import socket
import uuid
from abc import ABC, abstractmethod
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Awaitable, Callable, Dict, List, Literal, Optional, Tuple

from ..config import get_settings
from ..models import ColabAccount, utcnow
from ..schemas import AccountUsageResponse, RuntimeMetricsResponse
from .oauth_service import oauth_service

LogCallback = Callable[[str], Awaitable[None]]
AuthUrlCallback = Callable[[str], Awaitable[None]]
WaitForCodeCallback = Callable[[], Awaitable[str]]

GOOGLE_AUTH_URL_RE = re.compile(r"(https://accounts\.google\.com/[^\s\"'<>]+)")
_USAGE_TIMEOUT_SECONDS = 15.0
_USAGE_NUMBER = r"([+-]?[0-9]+(?:\.[0-9]+)?)"
_USAGE_BALANCE = re.compile(rf"Current balance:\s*{_USAGE_NUMBER}\s+compute units")
_USAGE_RATE = re.compile(rf"Usage rate:\s*{_USAGE_NUMBER}\s*/hr")
_ANSI_STYLE = re.compile(r"\x1b\[[0-9;]*m")


class ColabUsageError(RuntimeError):
    """Safe, coarse failure reason for an account usage query."""

    def __init__(self, reason: Literal["credentials", "unavailable", "timeout", "upstream"]) -> None:
        super().__init__(reason)
        self.reason = reason


def _parse_colab_usage(stdout: bytes) -> AccountUsageResponse:
    # `colab usage` only offers a human-readable report (no JSON mode in 0.7.5).
    lines = _ANSI_STYLE.sub("", stdout.decode("utf-8", errors="replace")).splitlines()

    def number(pattern: re.Pattern[str]) -> Optional[float]:
        for line in lines:
            match = pattern.fullmatch(line.strip())
            if match:
                value = float(match[1])
                return value if math.isfinite(value) else None
        return None

    balance = number(_USAGE_BALANCE)
    if balance is None:
        raise ColabUsageError("upstream")
    return AccountUsageResponse(
        balance_cu=balance,
        usage_rate_cu_per_hour=number(_USAGE_RATE),
        checked_at=utcnow(),
    )


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _extract_last_user_text(messages: List[Dict[str, Any]]) -> str:
    """Extract readable text from the latest user message (OpenAI or Anthropic format)."""
    if not messages:
        return ""

    def _flatten_content(content: Any) -> str:
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts: List[str] = []
            for block in content:
                if isinstance(block, str):
                    parts.append(block)
                elif isinstance(block, dict):
                    text = block.get("text") or block.get("content") or ""
                    if isinstance(text, str):
                        parts.append(text)
            return " ".join(p.strip() for p in parts if p and p.strip())
        return str(content).strip()

    for msg in reversed(messages):
        if isinstance(msg, dict) and msg.get("role") == "user":
            text = _flatten_content(msg.get("content", ""))
            if text:
                return text

    last = messages[-1]
    if isinstance(last, dict):
        return _flatten_content(last.get("content", ""))
    return str(last)


def _ephemeral_adc_base_dir() -> Path:
    """Prefer RAM-backed /dev/shm on Linux when writable, else settings.data_dir/tmp."""
    if os.name == "posix":
        shm = Path("/dev/shm")
        if shm.is_dir() and os.access(shm, os.W_OK):
            base = shm / "colab-web-adc"
            base.mkdir(parents=True, exist_ok=True)
            return base
    base = get_settings().data_dir / "tmp"
    base.mkdir(parents=True, exist_ok=True)
    return base


class BaseColabProvider(ABC):
    """Abstract interface for executing Colab sessions (real CLI or local mock)."""

    async def get_account_usage(self, account: ColabAccount) -> Optional[AccountUsageResponse]:
        """Return None when this provider cannot query a real balance."""
        return None

    @abstractmethod
    async def create_session(
        self,
        account: ColabAccount,
        session_name: str,
        gpu_type: str,
        high_mem: bool,
        on_log: LogCallback,
        fail_fast: bool = False,
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    async def mount_drive(
        self,
        account: ColabAccount,
        session_name: str,
        on_log: LogCallback,
        on_auth_url: AuthUrlCallback,
        wait_for_code: WaitForCodeCallback,
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    async def exec_notebook(
        self,
        account: ColabAccount,
        session_name: str,
        notebook_path: Path,
        on_log: LogCallback,
        cf_tunnel_token: str = "",
        cf_mode: str = "none",
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    async def exec_code(
        self,
        account: ColabAccount,
        session_name: str,
        code: str,
        on_log: LogCallback,
    ) -> Tuple[int, str]:
        raise NotImplementedError

    @abstractmethod
    async def start_port_forward(
        self,
        account: ColabAccount,
        session_name: str,
        remote_port: int,
        on_log: LogCallback,
    ) -> Tuple[int, Optional[asyncio.subprocess.Process]]:
        raise NotImplementedError

    @abstractmethod
    async def probe_gpu_metrics(
        self,
        account: ColabAccount,
        session_name: str,
        runtime_id: str = "",
        gpu_type: str = "",
    ) -> RuntimeMetricsResponse:
        raise NotImplementedError

    @abstractmethod
    async def stop_session(
        self,
        account: ColabAccount,
        session_name: str,
        on_log: LogCallback,
    ) -> None:
        raise NotImplementedError


# Colab's SSH endpoint only accepts root; the host name is a label (the CLI bridges the transport).
_COLAB_SSH_TARGET = "root@colab-runtime"
_PORT_FORWARD_READY_SECONDS = 60.0
_ssh_identity_lock = asyncio.Lock()


async def _ensure_ssh_identity() -> Path:
    """A dedicated SSH key for reaching Colab runtimes, created on first use.

    The CLI otherwise looks for ~/.ssh/id_ed25519(.pub), which a fresh server or container does not
    have, so port forwards (and remote one-shot commands) would fail there.
    """
    key_path = get_settings().data_dir / "ssh" / "id_ed25519"
    async with _ssh_identity_lock:
        if not key_path.exists() or not key_path.with_name(key_path.name + ".pub").exists():
            key_path.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.chmod(key_path.parent, 0o700)
            except OSError:
                pass
            for stale in (key_path, key_path.with_name(key_path.name + ".pub")):
                stale.unlink(missing_ok=True)
            proc = await asyncio.create_subprocess_exec(
                "ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "colab-web", "-f", str(key_path),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
            output, _ = await proc.communicate()
            if proc.returncode != 0:
                raise RuntimeError(
                    f"ssh-keygen failed (is openssh-client installed?): {output.decode(errors='replace')[-300:]}"
                )
    return key_path


async def _port_accepts_connections(port: int) -> bool:
    try:
        _reader, writer = await asyncio.wait_for(asyncio.open_connection("127.0.0.1", port), timeout=1.0)
    except (OSError, asyncio.TimeoutError):
        return False
    writer.close()
    try:
        await writer.wait_closed()
    except OSError:
        pass
    return True


_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_PYTHON_ERROR_RE = re.compile(r"^([A-Za-z_][\w.]*(?:Error|Exception|Interrupt|Exit))\b:?\s*(.*)$")


def _raise_if_cell_failed(notebook_path: Path, lines: List[str]) -> None:
    """`colab exec` exits 0 even when a notebook cell raised. Every patched cell prints a completion
    event as its last statement, so fewer events than cells means one of them failed."""
    try:
        meta = json.loads(notebook_path.read_text(encoding="utf-8")).get("metadata", {})
        expected = int((meta.get("colab_web") or {}).get("expected_cell_reports") or 0)
    except (OSError, ValueError, TypeError):
        return
    if expected <= 0:
        return
    completed = sum(1 for line in lines if '"event": "cell_ok"' in line and "@@COLAB_WEB_EVENT:" in line)
    if completed >= expected:
        return

    reason = ""
    for raw in reversed(lines):
        text = _ANSI_ESCAPE_RE.sub("", raw).strip()
        match = _PYTHON_ERROR_RE.match(text)
        if match:
            reason = f"{match.group(1)}: {match.group(2)}".rstrip(": ")
            break
    raise RuntimeError(
        f"Notebook cell {completed + 1} of {expected} did not finish"
        + (f": {reason[:500]}" if reason else " (see the log above for the error).")
    )


_TRACEBACK_FRAME_CHARS = "│╭╰─❱┃┏┗━"
# Messages after which the kernel connection is gone and the command cannot make progress.
_FATAL_CLI_MARKERS = ("Connection was lost.", "before the code finished.")
_FATAL_EXIT_GRACE_SECONDS = 20.0
_ABORTED_EXIT_CODE = -9
_EXEC_CONNECTION_RETRIES = 2


def _is_capacity_refusal(cli_output_lower: str) -> bool:
    """Colab declined to allocate the requested machine shape (as opposed to a usage/auth error).

    CLI 0.7.x printed "shape=hm ... Service Unavailable"; 0.8.x prints
    "Backend returned HTTP 503 while allocating <GPU>".
    """
    return ("shape=hm" in cli_output_lower and "service unavailable" in cli_output_lower) or (
        "http 503" in cli_output_lower and "allocating" in cli_output_lower
    )


# Accelerators Colab offers in one machine shape only, so --high-mem is never sent for them.
# G4 / H100: asking for the high-RAM shape is answered with HTTP 400 before any allocation is
# attempted (checked against /tun/m/assign for an account whose ccu-info lists both as eligible).
# L4: the CLI drops the flag itself, so sending it only made the "standard shape" retry repeat the
# very same request.
_SINGLE_SHAPE_GPUS = frozenset({"G4", "H100", "L4"})


def _is_shape_rejection(cli_output_lower: str) -> bool:
    """Colab answered HTTP 400 to an allocation request that asked for the high-RAM shape.

    The CLI words every 400 as "Backend rejected accelerator ... You may not have quota or
    entitlement", but that is a guess: G4 and H100 answer 400 to ``--high-mem`` on an account that
    is entitled to them, and accept the same request without it (seen on a Pro+ account: 400 within
    two seconds with the flag, a normal allocation attempt without).
    """
    return "backend rejected accelerator" in cli_output_lower


def _summarize_cli_failure(lines: List[str]) -> str:
    """The reason a CLI call failed, without the boxed traceback the CLI prints around it."""
    meaningful = [
        line.strip()
        for line in lines
        if line.strip() and line.strip()[0] not in _TRACEBACK_FRAME_CHARS and not line.startswith("[colab] ")
    ]
    tail = meaningful[-4:] or [line.strip() for line in lines[-3:] if line.strip()]
    # The CLI wraps long messages; rejoin them into one sentence.
    return " ".join(tail)[:600] if tail else "no output"


def _exec_timeout_args() -> List[str]:
    """`colab exec` gives up after 30 s without output by default. Installing packages or downloading
    model weights is routinely silent for longer, so the limit is set explicitly (0 = no limit)."""
    return ["--timeout", str(max(0, int(get_settings().colab_exec_idle_timeout_seconds)))]


async def _communicate_cli(
    proc: asyncio.subprocess.Process, data: Optional[bytes] = None, *, timeout: Optional[float] = None,
) -> bytes:
    """Keep draining the CLI pipes until it exits, before the ADC directory is removed."""
    read = asyncio.create_task(proc.communicate(data))
    try:
        stdout, _ = await asyncio.wait_for(asyncio.shield(read), timeout)
        return stdout
    except (asyncio.TimeoutError, asyncio.CancelledError):
        if proc.returncode is None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
        await read
        raise


class RealColabCLIProvider(BaseColabProvider):
    """Wraps google-colab-cli with strict per-account ADC & session config isolation."""

    def _sessions_config_path(self, account: ColabAccount) -> Path:
        account_dir = get_settings().data_dir / "accounts" / account.id
        account_dir.mkdir(parents=True, exist_ok=True)
        return account_dir / "sessions.json"

    @asynccontextmanager
    async def _isolated_cli_env(
        self, account: ColabAccount, *, temporary_config: bool = False
    ) -> AsyncIterator[Tuple[str, Path, Dict[str, str]]]:
        settings = get_settings()
        tmp_dir = _ephemeral_adc_base_dir() / f"adc_{account.id}_{uuid.uuid4().hex[:10]}"
        tmp_dir.mkdir(mode=0o700)
        try:
            adc_path = oauth_service.materialize_adc_file(account, tmp_dir)
            sessions_path = tmp_dir / "sessions.json" if temporary_config else self._sessions_config_path(account)
            env = os.environ.copy()
            env["GOOGLE_APPLICATION_CREDENTIALS"] = str(adc_path)
            env["PYTHONUNBUFFERED"] = "1"
            yield settings.colab_cli_bin, sessions_path, env
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    async def get_account_usage(self, account: ColabAccount) -> AccountUsageResponse:
        try:
            async with self._isolated_cli_env(account, temporary_config=True) as (cli_bin, config, env):
                env["NO_COLOR"] = "1"
                proc = await asyncio.create_subprocess_exec(
                    cli_bin, "--auth=adc", "--config", str(config), "usage",
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.DEVNULL,
                    env=env,
                )
                try:
                    stdout = await _communicate_cli(proc, timeout=_USAGE_TIMEOUT_SECONDS)
                except asyncio.TimeoutError:
                    raise ColabUsageError("timeout") from None
                if proc.returncode != 0:
                    raise ColabUsageError("upstream")
                return _parse_colab_usage(stdout)
        except ValueError:
            raise ColabUsageError("credentials") from None
        except OSError:
            raise ColabUsageError("unavailable") from None

    async def _run_streaming(
        self,
        cmd: List[str],
        env: Dict[str, str],
        on_log: LogCallback,
        idle_timeout: Optional[float] = None,
    ) -> Tuple[int, List[str]]:
        """Run a CLI command, streaming its output line by line.

        ``idle_timeout`` bounds how long the command may stay silent. Independently of it, once the
        CLI reports that it lost the kernel it gets a short grace period to exit: observed against
        Colab, it can print "Connection was lost." and then never return.
        """
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            env=env,
        )
        lines: List[str] = []
        assert proc.stdout is not None
        fatal_seen = False
        try:
            while True:
                wait_for = _FATAL_EXIT_GRACE_SECONDS if fatal_seen else idle_timeout
                try:
                    raw = await asyncio.wait_for(proc.stdout.readline(), timeout=wait_for)
                except asyncio.TimeoutError:
                    note = (
                        "[colab-cli] The CLI did not exit after losing the kernel connection; stopped it."
                        if fatal_seen
                        else f"[colab-cli] No output for {wait_for:.0f}s; stopped the command."
                    )
                    lines.append(note)
                    await on_log(note)
                    return _ABORTED_EXIT_CODE, lines
                if not raw:
                    return await proc.wait(), lines
                line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                if line:
                    lines.append(line)
                    await on_log(line)
                    if any(marker in line for marker in _FATAL_CLI_MARKERS):
                        fatal_seen = True
        finally:
            # A cancelled `colab new` must not keep requesting a GPU after we stop tracking it.
            # Drain the pipe too: wait() alone can hang when the subprocess filled stdout.
            if proc.returncode is None:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
                await proc.communicate()

    async def create_session(
        self,
        account: ColabAccount,
        session_name: str,
        gpu_type: str,
        high_mem: bool,
        on_log: LogCallback,
        fail_fast: bool = False,
    ) -> None:
        async with self._isolated_cli_env(account) as (cli_bin, sessions_path, env):
            base_cmd = [
                cli_bin,
                "--auth=adc",
                "--config",
                str(sessions_path),
                "new",
                "-s",
                session_name,
            ]
            # A CPU runtime is requested by omitting --gpu; the CLI only accepts accelerator names.
            if (gpu_type or "").strip().upper() not in ("", "CPU", "NONE"):
                base_cmd += ["--gpu", gpu_type]
            if fail_fast:
                # The caller polls its GPU candidates itself: one refusal should move it on to the
                # next candidate at once, not after the CLI's own minutes of retries.
                env = {**env, "COLAB_CLI_ASSIGN_RETRIES": "0"}
            cmd = list(base_cmd)
            first_env = env
            if high_mem and (gpu_type or "").strip().upper() in _SINGLE_SHAPE_GPUS:
                await on_log(f"[colab-cli] {gpu_type} comes in a single machine shape; not requesting high-RAM.")
                high_mem = False
            if high_mem:
                cmd.append("--high-mem")
                # The CLI retries a 503 for minutes; the high-RAM attempt should fail fast because
                # there is a fallback (the standard shape) to try next.
                first_env = {**env, "COLAB_CLI_ASSIGN_RETRIES": "0"}

            await on_log(
                f"[colab-cli] Creating session '{session_name}' (gpu={gpu_type}, high_mem={high_mem}) for account '{account.name}'"
            )
            rc, lines = await self._run_streaming(cmd, first_env, on_log)

            if rc != 0 and high_mem:
                combined = "\n".join(lines).lower()
                if "high-mem" in combined and (
                    "unrecognized" in combined
                    or "no such option" in combined
                    or "unknown" in combined
                    or "usage:" in combined
                ):
                    await on_log(
                        "[colab-cli] CLI version does not support --high-mem; retrying without --high-mem..."
                    )
                    rc, lines = await self._run_streaming(base_cmd, env, on_log)
                elif _is_capacity_refusal(combined):
                    # The high-RAM shape of this accelerator is not on offer right now (or for this
                    # plan); the standard shape often is, and a machine beats no machine.
                    await on_log(
                        f"[colab-cli] High-RAM shape of {gpu_type} is unavailable; retrying with the standard shape..."
                    )
                    rc, lines = await self._run_streaming(base_cmd, env, on_log)
                elif _is_shape_rejection(combined):
                    # Not necessarily a missing entitlement: some accelerators simply have no
                    # high-RAM shape to ask for. Only a refusal of the plain request is final.
                    await on_log(
                        f"[colab-cli] Colab refused the high-RAM shape of {gpu_type} (HTTP 400); "
                        "retrying with the standard shape..."
                    )
                    rc, lines = await self._run_streaming(base_cmd, env, on_log)

            if rc != 0:
                raise RuntimeError(f"colab new failed (exit {rc}): {_summarize_cli_failure(lines)}")

    async def mount_drive(
        self,
        account: ColabAccount,
        session_name: str,
        on_log: LogCallback,
        on_auth_url: AuthUrlCallback,
        wait_for_code: WaitForCodeCallback,
    ) -> None:
        async with self._isolated_cli_env(account) as (cli_bin, sessions_path, env):
            cmd = [
                cli_bin,
                "--auth=adc",
                "--config",
                str(sessions_path),
                "drivemount",
                "-s",
                session_name,
            ]
            await on_log(f"[colab-cli] Mounting Google Drive for session '{session_name}'...")
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                env=env,
            )
            assert proc.stdout is not None
            assert proc.stdin is not None

            lines: List[str] = []
            auth_triggered = False
            code_task: Optional[asyncio.Task[None]] = None

            async def _deliver_auth_code() -> None:
                code = await wait_for_code()
                if not code or not code.strip():
                    raise ValueError("Drive authorization code cannot be empty")
                if proc.stdin is not None and not proc.stdin.is_closing():
                    proc.stdin.write((code.strip() + "\n").encode("utf-8"))
                    await proc.stdin.drain()
                    await on_log("[colab-cli] Submitted Google Drive authorization code.")

            try:
                buffer = ""
                while True:
                    chunk = await proc.stdout.read(1024)
                    if not chunk:
                        if buffer.strip():
                            lines.append(buffer.strip())
                            await on_log(buffer.strip())
                        break
                    decoded = chunk.decode("utf-8", errors="replace")
                    buffer += decoded

                    while "\n" in buffer or "\r" in buffer:
                        split_idx = min(
                            i for i in (buffer.find("\n"), buffer.find("\r")) if i != -1
                        )
                        line = buffer[:split_idx].strip()
                        buffer = buffer[split_idx + 1 :]
                        if not line:
                            continue
                        lines.append(line)
                        await on_log(line)
                        if not auth_triggered:
                            match = GOOGLE_AUTH_URL_RE.search(line)
                            if match:
                                auth_triggered = True
                                url = match.group(1)
                                await on_auth_url(url)
                                code_task = asyncio.create_task(_deliver_auth_code())

                    if not auth_triggered:
                        match = GOOGLE_AUTH_URL_RE.search(buffer)
                        if match:
                            auth_triggered = True
                            url = match.group(1)
                            await on_log(buffer.strip())
                            lines.append(buffer.strip())
                            buffer = ""
                            await on_auth_url(url)
                            code_task = asyncio.create_task(_deliver_auth_code())

                if code_task is not None:
                    await code_task
                rc = await proc.wait()
            except BaseException:
                if code_task is not None and not code_task.done():
                    code_task.cancel()
                if proc.returncode is None:
                    try:
                        proc.kill()
                        await proc.wait()
                    except ProcessLookupError:
                        pass
                raise

            if rc != 0:
                raise RuntimeError(f"colab drivemount failed (exit {rc}): {_summarize_cli_failure(lines)}")

    async def exec_notebook(
        self,
        account: ColabAccount,
        session_name: str,
        notebook_path: Path,
        on_log: LogCallback,
        cf_tunnel_token: str = "",
        cf_mode: str = "none",
    ) -> None:
        async with self._isolated_cli_env(account) as (cli_bin, sessions_path, env):
            cmd = [
                cli_bin,
                "--auth=adc",
                "--config",
                str(sessions_path),
                "exec",
                "-s",
                session_name,
                "-f",
                str(notebook_path),
                *_exec_timeout_args(),
            ]
            await on_log(
                f"[colab-cli] Executing patched notebook '{notebook_path.name}' on session '{session_name}'..."
            )
            idle_limit = float(get_settings().colab_exec_idle_timeout_seconds) or None
            # Leave the CLI a little longer than its own idle limit so it reports the timeout itself.
            watchdog = idle_limit + 60 if idle_limit else None
            for attempt in range(_EXEC_CONNECTION_RETRIES + 1):
                rc, lines = await self._run_streaming(cmd, env, on_log, idle_timeout=watchdog)
                if rc == 0:
                    break
                # A freshly assigned VM sometimes drops the kernel socket before the first cell
                # starts. Nothing has run yet, so running the notebook again is safe.
                lost_before_start = any("Connection was lost." in line for line in lines) and not any(
                    "Executing cell" in line for line in lines
                )
                if lost_before_start and attempt < _EXEC_CONNECTION_RETRIES:
                    await on_log(
                        f"[colab-cli] Kernel connection dropped before the notebook started; retrying "
                        f"({attempt + 1}/{_EXEC_CONNECTION_RETRIES})..."
                    )
                    await asyncio.sleep(5)
                    continue
                raise RuntimeError(f"colab exec failed (exit {rc}): {_summarize_cli_failure(lines)}")

            _raise_if_cell_failed(notebook_path, lines)

            if cf_tunnel_token and cf_mode == "direct_tunnel":
                combined = "\n".join(lines).lower()
                already_started = any(
                    marker in combined
                    for marker in (
                        "registered tunnel connection",
                        "cloudflared tunnel run",
                        "colab_web_cf_started",
                    )
                )
                if not already_started:
                    await on_log(
                        "[colab-cli] Ensuring remote cloudflared direct tunnel is running in Colab VM..."
                    )
                    quoted_token = shlex.quote(cf_tunnel_token)
                    remote_script = (
                        "if ! command -v cloudflared >/dev/null 2>&1; then "
                        "curl -fsSL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 "
                        "-o /usr/local/bin/cloudflared && chmod +x /usr/local/bin/cloudflared; fi; "
                        "if ! pgrep -f 'cloudflared tunnel' >/dev/null 2>&1; then "
                        f"nohup cloudflared tunnel --no-autoupdate run --token {quoted_token} "
                        ">/tmp/colab_web_cloudflared.log 2>&1 & fi; echo CLOUDFLARED_READY"
                    )
                    identity = await _ensure_ssh_identity()
                    ssh_cmd = [
                        cli_bin,
                        "--auth=adc",
                        "--config",
                        str(sessions_path),
                        "ssh",
                        "-s",
                        session_name,
                        "--identity",
                        str(identity),
                        "--",
                        "bash",
                        "-lc",
                        remote_script,
                    ]
                    cf_rc, _ = await self._run_streaming(ssh_cmd, env, on_log)
                    if cf_rc != 0:
                        await on_log(
                            f"[colab-cli] Warning: remote cloudflared startup returned exit code {cf_rc}"
                        )

    async def exec_code(
        self,
        account: ColabAccount,
        session_name: str,
        code: str,
        on_log: LogCallback,
    ) -> Tuple[int, str]:
        async with self._isolated_cli_env(account) as (cli_bin, sessions_path, env):
            cmd = [
                cli_bin,
                "--auth=adc",
                "--config",
                str(sessions_path),
                "exec",
                "-s",
                session_name,
                *_exec_timeout_args(),
            ]
            await on_log(
                f"[colab-cli] Executing ad-hoc code ({len(code)} chars) on session '{session_name}'..."
            )
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                env=env,
            )
            assert proc.stdin is not None and proc.stdout is not None
            proc.stdin.write(code.encode("utf-8"))
            if not code.endswith("\n"):
                proc.stdin.write(b"\n")
            await proc.stdin.drain()
            proc.stdin.close()

            lines: List[str] = []
            while True:
                raw = await proc.stdout.readline()
                if not raw:
                    break
                line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                if line:
                    lines.append(line)
                    await on_log(line)
            rc = await proc.wait()
            return rc, "\n".join(lines)

    async def start_port_forward(
        self,
        account: ColabAccount,
        session_name: str,
        remote_port: int,
        on_log: LogCallback,
    ) -> Tuple[int, Optional[asyncio.subprocess.Process]]:
        settings = get_settings()
        local_port = _find_free_port()
        sessions_path = self._sessions_config_path(account)
        identity = await _ensure_ssh_identity()

        tmp_dir = _ephemeral_adc_base_dir() / f"pf_{account.id}_{uuid.uuid4().hex[:10]}"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        try:
            adc_path = oauth_service.materialize_adc_file(account, tmp_dir)
            env = os.environ.copy()
            env["GOOGLE_APPLICATION_CREDENTIALS"] = str(adc_path)

            # The CLI bridges SSH over a WebSocket and tells Colab which public key to trust. It
            # derives that key with `ssh-keygen -y -f <identity>`, so --identity must name the
            # private key (passing the .pub file makes ssh-keygen exit 255).
            proxy_cmd = (
                f'"{settings.colab_cli_bin}" --auth=adc '
                f'--config "{sessions_path}" ssh --proxy-mode -s {session_name} '
                f'--identity "{identity}"'
            )
            ssh_cmd = [
                "ssh",
                "-i",
                str(identity),
                "-o",
                "IdentitiesOnly=yes",
                "-o",
                "BatchMode=yes",
                "-o",
                "StrictHostKeyChecking=no",
                "-o",
                "UserKnownHostsFile=/dev/null",
                "-o",
                "ExitOnForwardFailure=yes",
                "-o",
                "ServerAliveInterval=30",
                "-o",
                "ConnectTimeout=30",
                "-o",
                f"ProxyCommand={proxy_cmd}",
                "-N",
                "-L",
                f"127.0.0.1:{local_port}:127.0.0.1:{remote_port}",
                _COLAB_SSH_TARGET,
            ]
            await on_log(
                f"[colab-cli] Opening SSH port forward 127.0.0.1:{local_port} -> remote:{remote_port}"
            )
            proc = await asyncio.create_subprocess_exec(
                *ssh_cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
            )
        except Exception:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise

        # Attach temp directory cleanup watcher once process terminates
        async def _cleanup_on_exit() -> None:
            try:
                await proc.wait()
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)

        asyncio.create_task(_cleanup_on_exit())
        setattr(proc, "_colab_adc_tmp_dir", tmp_dir)

        # ssh only starts listening once the WebSocket bridge and key exchange are done (several
        # seconds). Wait for the local port instead of assuming success, so a dead tunnel is an
        # error here rather than a "running" machine nobody can reach.
        deadline = asyncio.get_running_loop().time() + _PORT_FORWARD_READY_SECONDS
        while True:
            if proc.returncode is not None:
                stderr_bytes = await proc.stderr.read() if proc.stderr else b""
                stderr_text = stderr_bytes.decode("utf-8", errors="replace").strip()
                raise RuntimeError(
                    f"SSH port forward exited (code {proc.returncode}): {stderr_text[-600:] or 'no output'}"
                )
            if await _port_accepts_connections(local_port):
                break
            if asyncio.get_running_loop().time() >= deadline:
                proc.terminate()
                raise RuntimeError(
                    f"SSH port forward did not become ready within {_PORT_FORWARD_READY_SECONDS:.0f}s"
                )
            await asyncio.sleep(0.5)

        return local_port, proc

    async def probe_gpu_metrics(
        self,
        account: ColabAccount,
        session_name: str,
        runtime_id: str = "",
        gpu_type: str = "",
    ) -> RuntimeMetricsResponse:
        # Colab allows a single SSH connection per runtime and the port forward already holds it,
        # so metrics are read through the kernel instead of `colab ssh -- nvidia-smi`.
        code = (
            "import subprocess\n"
            "try:\n"
            "    _r = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.used,memory.total,utilization.gpu',"
            " '--format=csv,noheader,nounits'], capture_output=True, text=True)\n"
            "    print('CW_GPU|' + (_r.stdout.strip() or _r.stderr.strip() or 'nvidia-smi returned no output'))\n"
            "except FileNotFoundError:\n"
            "    print('CW_GPU|NO_GPU')\n"
        )
        async with self._isolated_cli_env(account) as (cli_bin, sessions_path, env):
            cmd = [
                cli_bin,
                "--auth=adc",
                "--config",
                str(sessions_path),
                "exec",
                "-s",
                session_name,
                "--timeout",
                "60",
            ]
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                env=env,
            )
            stdout_bytes = await _communicate_cli(proc, code.encode("utf-8"))
            # Only the line the probe printed counts; anything else is CLI chatter or a traceback.
            raw = next(
                (
                    line.split("CW_GPU|", 1)[1].strip()
                    for line in stdout_bytes.decode("utf-8", errors="replace").splitlines()
                    if line.startswith("CW_GPU|")
                ),
                "",
            )
            if raw == "NO_GPU":
                return RuntimeMetricsResponse(runtime_id=runtime_id, gpu_name="", raw_output="No GPU on this runtime")

            gpu_name = ""
            vram_used: Optional[int] = None
            vram_total: Optional[int] = None
            gpu_util: Optional[int] = None

            for line in raw.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 4:
                    gpu_name = parts[0]
                    try:
                        vram_used = int(float(parts[1]))
                    except ValueError:
                        vram_used = None
                    try:
                        vram_total = int(float(parts[2]))
                    except ValueError:
                        vram_total = None
                    try:
                        gpu_util = int(float(parts[3]))
                    except ValueError:
                        gpu_util = None
                    break

            return RuntimeMetricsResponse(
                runtime_id=runtime_id,
                gpu_name=gpu_name,
                vram_used_mb=vram_used,
                vram_total_mb=vram_total,
                gpu_util_pct=gpu_util,
                raw_output=raw,
            )

    async def stop_session(
        self,
        account: ColabAccount,
        session_name: str,
        on_log: LogCallback,
    ) -> None:
        async with self._isolated_cli_env(account) as (cli_bin, sessions_path, env):
            cmd = [
                cli_bin,
                "--auth=adc",
                "--config",
                str(sessions_path),
                "stop",
                "-s",
                session_name,
            ]
            await on_log(f"[colab-cli] Stopping session '{session_name}'...")
            rc, lines = await self._run_streaming(cmd, env, on_log)
            if rc != 0:
                tail = " | ".join(lines[-3:]) if lines else "no output"
                await on_log(
                    f"[colab-cli] Warning: colab stop exited with {rc}: {tail}"
                )


class MockColabProvider(BaseColabProvider):
    """Deterministic, fast local simulator for development and automated testing."""

    _GPU_SPECS: Dict[str, Tuple[str, int, int, int]] = {
        "G4": ("NVIDIA RTX PRO 6000 96GB", 98304, 18432, 34),
        "H100": ("NVIDIA H100 80GB HBM3", 81920, 42150, 62),
        "A100": ("NVIDIA A100-SXM4-80GB", 81920, 31200, 48),
        "L4": ("NVIDIA L4 24GB", 24576, 9216, 41),
        "T4": ("Tesla T4 16GB", 15360, 4096, 27),
        "CPU": ("Intel Xeon CPU (No GPU)", 0, 0, 12),
    }

    _session_registry: Dict[str, Dict[str, Any]] = {}

    @classmethod
    def _gpu_info(cls, gpu_type: str) -> Tuple[str, int, int, int]:
        key = (gpu_type or "H100").strip().upper()
        if key in cls._GPU_SPECS:
            return cls._GPU_SPECS[key]
        return (f"NVIDIA {key} GPU", 24576, 6144, 30)

    async def create_session(
        self,
        account: ColabAccount,
        session_name: str,
        gpu_type: str,
        high_mem: bool,
        on_log: LogCallback,
        fail_fast: bool = False,
    ) -> None:
        gpu_name, vram_total, vram_used, gpu_util = self._gpu_info(gpu_type)
        self._session_registry[session_name] = {
            "account_id": account.id,
            "account_name": account.name,
            "account_email": account.email,
            "gpu_type": gpu_type,
            "gpu_name": gpu_name,
            "vram_total": vram_total,
            "vram_used": vram_used,
            "gpu_util": gpu_util,
            "high_mem": high_mem,
            "drive_mounted": False,
        }
        await on_log(
            f"[mock] Authenticating isolated account '{account.name}' ({account.email or 'mock@colab.local'})..."
        )
        await asyncio.sleep(0.02)
        await on_log(
            f"[mock] Provisioning Colab runtime '{session_name}' (gpu={gpu_type}, high_mem={high_mem})..."
        )
        await asyncio.sleep(0.02)
        await on_log(f"[mock] Assigned GPU: {gpu_name} ({vram_total} MiB VRAM)")
        await on_log(f"[mock] Session '{session_name}' provisioned successfully.")

    async def mount_drive(
        self,
        account: ColabAccount,
        session_name: str,
        on_log: LogCallback,
        on_auth_url: AuthUrlCallback,
        wait_for_code: WaitForCodeCallback,
    ) -> None:
        auth_url = (
            f"https://accounts.google.com/o/oauth2/auth"
            f"?mock_drive_session={session_name}&account={account.id}"
        )
        await on_log(f"[mock] Requesting Google Drive mount for session '{session_name}'...")
        await on_log(f"[mock] Open this URL to authorize Drive access: {auth_url}")
        await on_auth_url(auth_url)

        code = await wait_for_code()
        if not code or not code.strip():
            raise ValueError("Google Drive authorization code cannot be empty")

        await on_log(
            f"[mock] Verified Drive OAuth code ({len(code.strip())} chars) for account '{account.name}'."
        )
        await asyncio.sleep(0.02)
        if session_name in self._session_registry:
            self._session_registry[session_name]["drive_mounted"] = True
        await on_log("[mock] /content/drive/MyDrive mounted successfully.")

    async def exec_notebook(
        self,
        account: ColabAccount,
        session_name: str,
        notebook_path: Path,
        on_log: LogCallback,
        cf_tunnel_token: str = "",
        cf_mode: str = "none",
    ) -> None:
        cell_count = 0
        detected_port = "8000"
        has_api_key = False
        try:
            data = json.loads(notebook_path.read_text(encoding="utf-8"))
            cells = data.get("cells", [])
            cell_count = len(cells)
            raw_text = json.dumps(cells)
            port_match = re.search(r"COLAB_WEB_PORT['\"]?\s*\]\s*=\s*['\"](\d+)['\"]", raw_text)
            if port_match:
                detected_port = port_match.group(1)
            has_api_key = "API_KEY" in raw_text
        except Exception:
            pass

        await on_log(
            f"[mock] Uploading patched notebook '{notebook_path.name}' ({cell_count} cells) to '{session_name}'..."
        )
        await asyncio.sleep(0.02)
        await on_log(f"[mock] Running startup cells on '{session_name}'...")
        await asyncio.sleep(0.02)
        api_note = "API key injected" if has_api_key else "no API key"
        await on_log(
            f"[mock] Remote service listening on port {detected_port} ({api_note})."
        )
        if cf_tunnel_token and cf_mode == "direct_tunnel":
            await on_log(
                "[mock] Cloudflare direct tunnel agent connected (COLAB_WEB_CF_STARTED)."
            )
        await on_log(
            '@@COLAB_WEB_EVENT:{"event":"service_ready","data":'
            + json.dumps({"session": session_name, "port": int(detected_port)})
            + "}"
        )

    async def exec_code(
        self,
        account: ColabAccount,
        session_name: str,
        code: str,
        on_log: LogCallback,
    ) -> Tuple[int, str]:
        meta = self._session_registry.get(session_name, {})
        gpu_name = meta.get("gpu_name") or "NVIDIA H100 80GB HBM3"
        snippet_preview = code.strip().splitlines()[0][:80] if code.strip() else ""
        await on_log(
            f"[mock] exec_code on '{session_name}' (account={account.name}): {snippet_preview}"
        )
        await asyncio.sleep(0.02)
        out_lines = [
            f"[mock-exec] account={account.name} session={session_name} gpu={gpu_name}",
        ]
        for line in code.splitlines():
            if "@@COLAB_WEB_EVENT:" in line:
                idx = line.find("@@COLAB_WEB_EVENT:")
                candidate = line[idx:].strip().strip("'\")")
                out_lines.append(candidate)
        if "nvidia-smi" in code.lower() or "cuda" in code.lower():
            out_lines.append(f"CUDA available: True | Device: {gpu_name}")
        elif "workflows" in code.lower():
            out_lines.append("Found 6 synced ComfyUI workflows")
        else:
            out_lines.append(f"Executed {len(code.splitlines())} line(s) successfully.")
        for l in out_lines:
            await on_log(l)
        return 0, "\n".join(out_lines)

    async def start_port_forward(
        self,
        account: ColabAccount,
        session_name: str,
        remote_port: int,
        on_log: LogCallback,
    ) -> Tuple[int, Optional[asyncio.subprocess.Process]]:
        local_port = _find_free_port()
        await on_log(
            f"[mock] Simulated local port forward 127.0.0.1:{local_port} -> remote:{remote_port}"
        )
        return local_port, None

    async def probe_gpu_metrics(
        self,
        account: ColabAccount,
        session_name: str,
        runtime_id: str = "",
        gpu_type: str = "",
    ) -> RuntimeMetricsResponse:
        meta = self._session_registry.get(session_name, {})
        effective_gpu = meta.get("gpu_type") or gpu_type or "H100"
        gpu_name, vram_total, vram_used, gpu_util = self._gpu_info(effective_gpu)
        raw = f"{gpu_name}, {vram_used}, {vram_total}, {gpu_util}"
        return RuntimeMetricsResponse(
            runtime_id=runtime_id,
            gpu_name=gpu_name,
            vram_used_mb=vram_used,
            vram_total_mb=vram_total,
            gpu_util_pct=gpu_util,
            raw_output=raw,
        )

    async def stop_session(
        self,
        account: ColabAccount,
        session_name: str,
        on_log: LogCallback,
    ) -> None:
        await on_log(f"[mock] Stopping Colab session '{session_name}'...")
        self._session_registry.pop(session_name, None)
        await asyncio.sleep(0.01)
        await on_log(f"[mock] Session '{session_name}' stopped cleanly.")

    @staticmethod
    def mock_chat_completion(
        account_name: str,
        account_email: str,
        runtime_session: str,
        model: str,
        messages: List[Dict[str, Any]],
        gpu_type: str = "",
    ) -> str:
        meta = MockColabProvider._session_registry.get(runtime_session, {})
        effective_gpu = gpu_type or meta.get("gpu_type") or "H100"
        gpu_name = meta.get("gpu_name") or MockColabProvider._gpu_info(effective_gpu)[0]
        user_prompt = _extract_last_user_text(messages)
        email_part = f" <{account_email}>" if account_email else ""
        return (
            f"[Colab Mock | Account: {account_name}{email_part} | "
            f"Session: {runtime_session} | GPU: {effective_gpu} ({gpu_name}) | "
            f"Model: {model}] Reply: {user_prompt}"
        )


_real_provider = RealColabCLIProvider()
_mock_provider = MockColabProvider()


def get_colab_provider() -> BaseColabProvider:
    mode = get_settings().colab_provider.strip().lower()
    if mode == "mock":
        return _mock_provider
    return _real_provider
