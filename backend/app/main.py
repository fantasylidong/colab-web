from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, suppress
from typing import AsyncIterator, Dict

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from sqlalchemy import func, select

from .config import get_settings
from .db import close_db, get_session_factory, init_db
from .models import AdminUser
from .routers import (
    accounts,
    agent,
    auth,
    cloudflare,
    conversations,
    gateway,
    mcp_server,
    notebooks,
    runtimes,
    settings_vault,
    speech,
    studio,
)
from .security import hash_password
from .services.orchestrator import orchestrator
from .services.studio_service import studio_service


async def _seed_default_admin() -> None:
    settings = get_settings()
    if not settings.admin_username.strip() or not settings.admin_password:
        return

    session_factory = get_session_factory()
    async with session_factory() as db:
        count_res = await db.execute(select(func.count(AdminUser.id)))
        if (count_res.scalar_one() or 0) > 0:
            return
        admin = AdminUser(
            username=settings.admin_username.strip(),
            password_hash=hash_password(settings.admin_password),
            is_active=True,
        )
        db.add(admin)
        await db.commit()


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    settings.ensure_dirs()
    await init_db()
    await _seed_default_admin()
    async with get_session_factory()() as db:
        # Seeds a fresh database and brings an existing one up to date with this version's built-ins.
        await studio_service.sync_builtin_workflows(db)
    orchestrator.start_watchdog()
    studio_worker = asyncio.create_task(studio_service.run_queue(), name="studio-dispatch")
    try:
        yield
    finally:
        studio_worker.cancel()
        with suppress(asyncio.CancelledError):
            await studio_worker
        await orchestrator.stop_watchdog()
        await close_db()


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        lifespan=lifespan,
    )

    raw_origins = settings.cors_origins.strip()
    if raw_origins == "*" or not raw_origins:
        origins = ["*"]
    else:
        origins = [o.strip() for o in raw_origins.split(",") if o.strip()]

    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Register API and Gateway routers
    app.include_router(auth.router)
    app.include_router(accounts.router)
    app.include_router(notebooks.router)
    app.include_router(cloudflare.router)
    app.include_router(runtimes.router)
    app.include_router(conversations.router)
    app.include_router(gateway.router)
    # The same gateway at the root, so a deployment can be used as `https://host/v1` (what OpenAI
    # SDKs and most clients assume) and Anthropic clients can use the bare host as their base URL.
    # Hidden from the schema to keep the API docs to one copy of each route.
    app.include_router(gateway.v1_router, include_in_schema=False)
    app.include_router(settings_vault.router)
    app.include_router(agent.router)
    app.include_router(mcp_server.router)
    app.include_router(studio.router)
    app.include_router(speech.router)

    @app.get("/api/health", tags=["health"])
    async def health_check() -> Dict[str, str]:
        current = get_settings()
        return {
            "status": "ok",
            "app": current.app_name,
            "provider_mode": current.colab_provider,
            "version": "0.1.0",
        }

    # Mount compiled frontend assets if already present
    assets_dir = settings.static_dir / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    # Static files + SPA fallback for all non-/api and non-/gateway routes
    @app.get("/{full_path:path}", include_in_schema=False)
    async def serve_spa(full_path: str) -> Response:
        normalized = full_path.lstrip("/")
        if (
            normalized == "api"
            or normalized.startswith("api/")
            or normalized == "gateway"
            or normalized.startswith("gateway/")
            or normalized == "mcp"
            or normalized.startswith("mcp/")
            or normalized == "v1"
            or normalized.startswith("v1/")
        ):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Not found"
            )

        static_root = get_settings().static_dir.resolve()
        if normalized and static_root.is_dir():
            try:
                candidate = (static_root / normalized).resolve()
                candidate.relative_to(static_root)
                if candidate.is_file():
                    return FileResponse(candidate)
            except ValueError:
                pass

        index_file = static_root / "index.html"
        if index_file.is_file():
            return FileResponse(index_file)

        return JSONResponse(
            content={
                "status": "ok",
                "app": get_settings().app_name,
                "message": "Colab Web backend is running. Build frontend into backend/static to enable WebUI.",
                "health": "/api/health",
                "docs": "/docs",
            }
        )

    return app


app = create_app()
