"""Test fixtures. Integration-style: runs against the configured Neon DB and Gemini
(from .env), since local debugging uses real services. Each test namespaces its
user_id and cleans up via DELETE /users.
"""

from __future__ import annotations

import uuid

import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from src import db, llm
from src.main import app


@pytest_asyncio.fixture(autouse=True)
async def _db_pool():
    # pytest-asyncio runs each test in a fresh event loop. The DB pool and the
    # google-genai async client both bind to the loop alive when created, so reset
    # both per test or the second test hits "Event loop is closed".
    llm._llm = None
    await db.open_pool()
    try:
        yield
    finally:
        await db.close_pool()
        llm._llm = None


@pytest_asyncio.fixture
async def client():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test", timeout=120.0) as c:
        yield c


def unique_user(prefix: str = "t") -> str:
    return f"{prefix}-{uuid.uuid4().hex[:10]}"
