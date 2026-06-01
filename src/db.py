"""SQLAlchemy 2.0 async engine + session factory + schema bootstrap.

The data layer is SQLAlchemy (async, psycopg v3 driver) — same driver the root
`db.py` probe proves works against Neon. pgvector types come from
`pgvector.sqlalchemy.Vector` on the ORM columns, so no raw type registration is needed.
"""

from __future__ import annotations

import logging

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from src.config import get_settings
from src.db_models import Base

logger = logging.getLogger(__name__)

_engine: AsyncEngine | None = None
_sessionmaker: async_sessionmaker[AsyncSession] | None = None
_ready: bool = False


async def open_pool() -> None:
    """Create extensions, apply the schema (idempotent), open the engine."""
    global _engine, _sessionmaker, _ready
    if _engine is not None:
        return

    settings = get_settings()
    if not settings.database_url:
        raise RuntimeError("DATABASE_URL is not set")

    engine = create_async_engine(
        settings.database_url,
        pool_size=settings.db_pool_size,
        max_overflow=settings.db_max_overflow,
        pool_pre_ping=True,
    )

    async with engine.begin() as conn:
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS pg_trgm"))
        await conn.run_sync(Base.metadata.create_all)

    _engine = engine
    _sessionmaker = async_sessionmaker(engine, expire_on_commit=False)
    _ready = True
    logger.info("SQLAlchemy engine open and schema applied")


async def close_pool() -> None:
    global _engine, _sessionmaker, _ready
    _ready = False
    if _engine is not None:
        await _engine.dispose()
        _engine = None
        _sessionmaker = None


def session() -> AsyncSession:
    """Return a new AsyncSession. Use as `async with db.session() as s: ...`."""
    if _sessionmaker is None:
        raise RuntimeError("DB engine not initialized")
    return _sessionmaker()


def get_engine() -> AsyncEngine:
    if _engine is None:
        raise RuntimeError("DB engine not initialized")
    return _engine


def is_ready() -> bool:
    return _ready and _engine is not None
