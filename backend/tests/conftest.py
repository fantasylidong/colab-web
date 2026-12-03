from __future__ import annotations

import inspect
import os
from pathlib import Path
from typing import AsyncGenerator, Dict, Optional

import httpx
import pytest
import pytest_asyncio
from httpx import ASGITransport
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings, reset_settings
from app.db import close_db, get_session_factory, init_db

# The ComfyUI / llama.cpp / vLLM station notebooks are maintained in a separate repository. Tests that
# exercise them run when that checkout is available (COLAB_WEB_TEST_NOTEBOOKS_DIR, or a sibling
# "my-colab" directory) and are skipped otherwise, so the suite stays green on a standalone clone.
# COLAB_WEB_TEST_NOTEBOOKS_DIR=none disables the lookup.
EXTERNAL_NOTEBOOKS = (
    "ComfyUI_PRO6000_Video_Studio",
    "LlamaCPP_H100_GGUF_Station",
    "vLLM_H100_Coding_Station",
)


def _find_external_notebooks_dir() -> Optional[Path]:
    candidates = []
    override = os.environ.get("COLAB_WEB_TEST_NOTEBOOKS_DIR", "").strip()
    if override.lower() == "none":  # force the standalone-clone behaviour
        return None
    if override:
        candidates.append(Path(override))
    repo_root = Path(__file__).resolve().parents[2]
    candidates += [repo_root.parent / "my-colab", repo_root.parent]
    for candidate in candidates:
        if all((candidate / f"{name}.ipynb").is_file() for name in EXTERNAL_NOTEBOOKS):
            return candidate
    return None


EXTERNAL_NOTEBOOKS_DIR = _find_external_notebooks_dir()


def _mentions_external_notebook(source: str) -> bool:
    return any(name in source for name in EXTERNAL_NOTEBOOKS)


def pytest_collection_modifyitems(config, items) -> None:
    if EXTERNAL_NOTEBOOKS_DIR is not None:
        return
    skip = pytest.mark.skip(
        reason="needs the external ComfyUI / llama.cpp / vLLM notebooks "
        "(set COLAB_WEB_TEST_NOTEBOOKS_DIR to their directory)"
    )
    helpers_by_module = {}
    for item in items:
        module = getattr(item, "module", None)
        func = getattr(item, "function", None)
        if module is None or func is None:
            continue
        if module not in helpers_by_module:
            helpers_by_module[module] = [
                name
                for name, obj in vars(module).items()
                if inspect.isfunction(obj)
                and obj.__module__ == module.__name__
                and not name.startswith("test_")
                and _mentions_external_notebook(inspect.getsource(obj))
            ]
        source = inspect.getsource(func)
        if _mentions_external_notebook(source) or any(h in source for h in helpers_by_module[module]):
            item.add_marker(skip)


@pytest_asyncio.fixture
async def test_settings(tmp_path: Path) -> AsyncGenerator[Settings, None]:
    """Provide isolated Settings backed by a temporary directory and mock provider."""
    data_dir = tmp_path / "data"
    settings = Settings(
        app_env="testing",
        data_dir=data_dir,
        colab_provider="mock",
        master_key="pytest-deterministic-master-key-do-not-use-in-prod",
        admin_username="",
        admin_password="",
        cf_api_token="",
        cf_account_id="",
        cf_zone_id="",
        cf_base_domain="",
        cf_default_mode="direct_tunnel",
        default_idle_timeout_minutes=25,
        watchdog_interval_seconds=3600,
        extra_notebooks_dirs=str(EXTERNAL_NOTEBOOKS_DIR) if EXTERNAL_NOTEBOOKS_DIR else "",
    )
    await close_db()
    reset_settings(settings)
    yield settings
    await close_db()


@pytest_asyncio.fixture
async def app(test_settings: Settings):
    """Build a fresh FastAPI application instance with initialized temp SQLite DB."""
    from app.main import create_app
    from app.services.orchestrator import orchestrator

    await init_db()
    fastapi_app = create_app()
    yield fastapi_app

    # Clean up any background tasks created during the test
    try:
        await orchestrator.stop_watchdog()
    except Exception:
        pass
    for task in list(getattr(orchestrator, "_tasks", {}).values()):
        if not task.done():
            task.cancel()
    if hasattr(orchestrator, "_tasks"):
        orchestrator._tasks.clear()
    if hasattr(orchestrator, "_drive_futures"):
        orchestrator._drive_futures.clear()
    if hasattr(orchestrator, "_logs"):
        orchestrator._logs.clear()
    if hasattr(orchestrator, "_subscribers"):
        orchestrator._subscribers.clear()


@pytest_asyncio.fixture
async def client(app) -> AsyncGenerator[httpx.AsyncClient, None]:
    """Return an AsyncClient bound directly to the ASGI app."""
    transport = ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


@pytest_asyncio.fixture
async def db_session(app) -> AsyncGenerator[AsyncSession, None]:
    """Provide a direct AsyncSession for verifying DB state."""
    factory = get_session_factory()
    async with factory() as session:
        yield session


@pytest_asyncio.fixture
async def admin_headers(client: httpx.AsyncClient) -> Dict[str, str]:
    """Initialize the admin user and return Authorization headers."""
    resp = await client.post(
        "/api/auth/setup",
        json={"username": "admin", "password": "testpassword123"},
    )
    assert resp.status_code in (200, 201), f"Admin setup failed: {resp.status_code} {resp.text}"
    token = resp.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}
