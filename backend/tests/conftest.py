from __future__ import annotations

from pathlib import Path
from typing import AsyncGenerator, Dict

import httpx
import pytest
import pytest_asyncio
from httpx import ASGITransport
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings, reset_settings
from app.db import close_db, get_session_factory, init_db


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
