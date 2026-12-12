from __future__ import annotations

from typing import AsyncGenerator, Optional

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

from .config import get_settings


class Base(DeclarativeBase):
    pass


_engine: Optional[AsyncEngine] = None
_session_factory: Optional[async_sessionmaker[AsyncSession]] = None


def get_engine() -> AsyncEngine:
    global _engine
    if _engine is None:
        settings = get_settings()
        _engine = create_async_engine(
            settings.resolved_database_url,
            echo=False,
            future=True,
        )
    return _engine


def get_session_factory() -> async_sessionmaker[AsyncSession]:
    global _session_factory
    if _session_factory is None:
        _session_factory = async_sessionmaker(
            bind=get_engine(),
            class_=AsyncSession,
            expire_on_commit=False,
            autoflush=False,
        )
    return _session_factory


async def init_db() -> None:
    from . import models  # noqa: F401

    engine = get_engine()
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        # Lightweight forward-compatible SQLite WAL & column migrations for existing DB files
        if engine.dialect.name == "sqlite":
            await conn.execute(text("PRAGMA journal_mode=WAL"))
            await conn.execute(text("PRAGMA synchronous=NORMAL"))
            res = await conn.execute(text("PRAGMA table_info(virtual_api_keys)"))
            cols = {row[1] for row in res.fetchall()}
            if "encrypted_key" not in cols:
                await conn.execute(
                    text(
                        "ALTER TABLE virtual_api_keys ADD COLUMN encrypted_key TEXT NOT NULL DEFAULT ''"
                    )
                )
            rt_res = await conn.execute(text("PRAGMA table_info(runtime_instances)"))
            rt_cols = {row[1] for row in rt_res.fetchall()}
            if "allocated_at" not in rt_cols:
                await conn.execute(text("ALTER TABLE runtime_instances ADD COLUMN allocated_at DATETIME"))
            if "drive_account_id" not in rt_cols:
                await conn.execute(
                    text(
                        "ALTER TABLE runtime_instances ADD COLUMN drive_account_id TEXT NOT NULL DEFAULT ''"
                    )
                )
            if "gpu_strategy" not in rt_cols:
                await conn.execute(
                    text(
                        "ALTER TABLE runtime_instances ADD COLUMN gpu_strategy TEXT NOT NULL DEFAULT 'strict'"
                    )
                )
            if "min_vram_gb" not in rt_cols:
                await conn.execute(
                    text(
                        "ALTER TABLE runtime_instances ADD COLUMN min_vram_gb INTEGER NOT NULL DEFAULT 0"
                    )
                )
            wf_res = await conn.execute(text("PRAGMA table_info(studio_workflows)"))
            wf_cols = {row[1] for row in wf_res.fetchall()}
            if "param_mapping_json" not in wf_cols:
                await conn.execute(
                    text(
                        "ALTER TABLE studio_workflows ADD COLUMN param_mapping_json TEXT NOT NULL DEFAULT '{}'"
                    )
                )
            if "bundled_digest" not in wf_cols:
                await conn.execute(
                    text(
                        "ALTER TABLE studio_workflows ADD COLUMN bundled_digest TEXT NOT NULL DEFAULT ''"
                    )
                )


async def close_db() -> None:
    global _engine, _session_factory
    if _engine is not None:
        await _engine.dispose()
    _engine = None
    _session_factory = None


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    session_factory = get_session_factory()
    async with session_factory() as session:
        try:
            yield session
        finally:
            await session.close()
