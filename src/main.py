"""Memory service — FastAPI application.

Bitemporal knowledge-graph memory over Postgres + pgvector. Wires the seven
contract endpoints, opens the DB pool on startup, and never lets an unhandled
exception take down a worker (resilience requirement).
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from src import db
from src.routers import admin, health, memories, recall, search, turns

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("memory")


@asynccontextmanager
async def lifespan(app: FastAPI):
    await db.open_pool()
    try:
        yield
    finally:
        await db.close_pool()


app = FastAPI(
    title="Memory Service",
    version="1.0.0",
    description="Bitemporal knowledge-graph memory for an AI agent.",
    lifespan=lifespan,
)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Last-resort guard: log and return a 500 instead of crashing the worker."""
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(status_code=500, content={"detail": "internal server error"})


app.include_router(health.router)
app.include_router(turns.router)
app.include_router(recall.router)
app.include_router(search.router)
app.include_router(memories.router)
app.include_router(admin.router)
