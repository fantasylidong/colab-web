from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from sqlalchemy import func, select

from app.models import ColabAccount, RuntimeInstance
from app.security import encrypt_secret
from app.services import colab_provider


async def _add_account(client, admin_headers, name):
    resp = await client.post(
        "/api/accounts/import-adc",
        headers=admin_headers,
        json={
            "name": name,
            "monthly_cu_budget": 500,
            "adc_json": json.dumps({
                "client_id": "fixture.apps.googleusercontent.com",
                "client_secret": "fixture-client-secret",
                "refresh_token": f"fixture-refresh-{name}",
            }),
        },
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


@pytest.fixture
def usage_temp_dir(tmp_path, monkeypatch):
    directory = tmp_path / "usage-temporary"
    directory.mkdir()
    monkeypatch.setattr(colab_provider, "_ephemeral_adc_base_dir", lambda: directory)
    return directory


class _FinishedProcess:
    def __init__(self, stdout, returncode=0):
        self.stdout = stdout
        self.returncode = returncode

    async def communicate(self, _input=None):
        return self.stdout, None


@pytest.mark.asyncio
async def test_usage_reads_the_selected_account_without_mutating_records(
    client, admin_headers, db_session, test_settings, monkeypatch, usage_temp_dir
):
    accounts = [await _add_account(client, admin_headers, name) for name in ("alpha", "beta")]
    seen = {}
    ready = asyncio.Event()
    test_settings.colab_provider = "real"

    async def spawn(*args, **kwargs):
        credentials = Path(kwargs["env"]["GOOGLE_APPLICATION_CREDENTIALS"])
        account_tag = json.loads(credentials.read_text())["refresh_token"]
        seen[account_tag] = credentials
        assert args == (
            test_settings.colab_cli_bin, "--auth=adc", "--config",
            str(credentials.with_name("sessions.json")), "usage",
        )
        assert credentials.parent.stat().st_mode & 0o777 == 0o700
        assert kwargs["stdin"] == asyncio.subprocess.DEVNULL
        assert kwargs["stderr"] == asyncio.subprocess.DEVNULL
        if len(seen) == 2:
            ready.set()
        await asyncio.wait_for(ready.wait(), 1)
        assert all(p.exists() for p in seen.values())
        if account_tag.endswith("alpha"):
            return _FinishedProcess(b"Current balance: 123.45 compute units\nUsage rate: 2.50/hr\n")
        return _FinishedProcess(b"\x1b[32mCurrent balance: 0.00 compute units\x1b[0m\nUsage rate: 0.00/hr\n")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    responses = await asyncio.gather(*(
        client.get(f"/api/accounts/{account['id']}/usage", headers=admin_headers)
        for account in accounts
    ))
    for resp, balance, rate in zip(responses, (123.45, 0), (2.5, 0)):
        assert resp.status_code == 200, resp.text
        assert resp.headers["cache-control"] == "no-store"
        result = resp.json()
        assert result["balance_cu"] == balance
        assert result["usage_rate_cu_per_hour"] == rate
        assert result["checked_at"].endswith("Z")
    assert len(set(seen.values())) == 2
    assert not list(usage_temp_dir.iterdir())
    after = await client.get("/api/accounts", headers=admin_headers)
    assert after.json() == accounts
    assert await db_session.scalar(select(func.count(RuntimeInstance.id))) == 0


@pytest.mark.asyncio
async def test_usage_requires_admin_and_a_real_account(client, admin_headers, monkeypatch):
    account = await _add_account(client, admin_headers, "mocked")
    endpoint = f"/api/accounts/{account['id']}/usage"

    async def spawn(*args, **kwargs):
        pytest.fail("the CLI must not be launched for rejected or mock requests")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    assert (await client.get(endpoint)).status_code == 401
    assert (await client.get("/api/accounts/missing/usage", headers=admin_headers)).status_code == 404
    mock = await client.get(endpoint, headers=admin_headers)
    assert mock.status_code == 503
    assert "模拟模式" in mock.json()["detail"]
    assert "balance_cu" not in mock.json()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["malformed", "command-failed", "cli-missing"])
async def test_usage_failures_are_sanitized(
    failure, client, admin_headers, test_settings, monkeypatch, usage_temp_dir
):
    account = await _add_account(client, admin_headers, "failure")
    test_settings.colab_provider = "real"

    async def spawn(*args, **kwargs):
        if failure == "cli-missing":
            raise FileNotFoundError("fixture-sensitive-credential-path")
        if failure == "command-failed":
            return _FinishedProcess(b"Current balance: 0 compute units\nfixture-private-data", 1)
        return _FinishedProcess(b"Warning: fixture-private-data\nCurrent balance: NaN compute units\n")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    response = await client.get(f"/api/accounts/{account['id']}/usage", headers=admin_headers)
    assert response.status_code == (503 if failure == "cli-missing" else 502)
    assert response.headers["cache-control"] == "no-store"
    assert "fixture-" not in response.text
    assert "balance_cu" not in response.json()
    assert not list(usage_temp_dir.iterdir())
    assert (await client.get("/api/accounts", headers=admin_headers)).json() == [account]


def test_usage_can_report_balance_without_an_hourly_rate():
    usage = colab_provider._parse_colab_usage(b"Current balance: 8.75 compute units\n")
    assert usage.balance_cu == 8.75
    assert usage.usage_rate_cu_per_hour is None


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["usage_timeout", "usage_cancel", "probe_cancel"])
async def test_stops_and_reaps_cli_before_cleaning_credentials(
    operation, test_settings, monkeypatch, usage_temp_dir
):
    account = ColabAccount(
        id="usage-test", name="sleeper", encrypted_credentials=encrypt_secret(json.dumps({
            "client_id": "fixture-client", "client_secret": "fixture-secret", "refresh_token": "fixture-token",
        })),
    )
    started = asyncio.Event()
    stopped = asyncio.Event()
    reaped = asyncio.Event()

    class RunningProcess:
        returncode = None

        def __init__(self, credentials):
            self.credentials = credentials

        async def communicate(self, _input=None):
            started.set()
            await stopped.wait()
            assert self.credentials.exists()
            self.returncode = -9
            reaped.set()
            return b"", None

        def kill(self):
            stopped.set()

    async def spawn(*args, **kwargs):
        return RunningProcess(Path(kwargs["env"]["GOOGLE_APPLICATION_CREDENTIALS"]))

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    cancel = operation.endswith('_cancel')
    monkeypatch.setattr(colab_provider, "_USAGE_TIMEOUT_SECONDS", 5 if cancel else 0.01)
    provider = colab_provider.RealColabCLIProvider()
    task = asyncio.create_task(
        provider.probe_gpu_metrics(account, 's') if operation == 'probe_cancel' else provider.get_account_usage(account)
    )
    await asyncio.wait_for(started.wait(), 1)
    if cancel:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        with pytest.raises(colab_provider.ColabUsageError, match="timeout"):
            await task
    assert reaped.is_set()
    assert not list(usage_temp_dir.iterdir())


class _ProbeProcess:
    def __init__(self, stdout):
        self._stdout = stdout
        self.returncode = 0

    async def communicate(self, _input=None):
        return self._stdout, None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stdout, expected",
    [
        (b"[colab] chatter\nCW_GPU|Tesla T4, 1200, 15360, 37\n", ("Tesla T4", 1200, 15360, 37)),
        (b"CW_GPU|NO_GPU\n", ("", None, None, None)),
        # A traceback must never be parsed as a GPU row (regression: CPU runtimes have no nvidia-smi).
        (b"\x1b[0;32m----> 2 _r = subprocess.run([\x1b[0m, 'a', 'b', 'c'\nFileNotFoundError\n", ("", None, None, None)),
    ],
)
async def test_gpu_metrics_only_trust_the_probe_line(stdout, expected, monkeypatch, usage_temp_dir):
    account = ColabAccount(
        id="metrics-test", name="metrics", encrypted_credentials=encrypt_secret(json.dumps({
            "client_id": "fixture-client", "client_secret": "fixture-secret", "refresh_token": "fixture-token",
        })),
    )

    async def spawn(*args, **kwargs):
        return _ProbeProcess(stdout)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    m = await colab_provider.RealColabCLIProvider().probe_gpu_metrics(account, "s", runtime_id="r")
    assert (m.gpu_name, m.vram_used_mb, m.vram_total_mb, m.gpu_util_pct) == expected
