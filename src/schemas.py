"""Pydantic request/response models for the HTTP contract.

Shapes only — no validation logic or business rules beyond the field types.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Shared
# ---------------------------------------------------------------------------


class Message(BaseModel):
    role: Literal["user", "assistant", "tool"]
    name: str | None = None
    content: str


# ---------------------------------------------------------------------------
# POST /turns
# ---------------------------------------------------------------------------


class TurnRequest(BaseModel):
    session_id: str
    user_id: str | None = None
    messages: list[Message]
    timestamp: str  # ISO-8601
    metadata: dict[str, Any] = Field(default_factory=dict)


class TurnResponse(BaseModel):
    id: str


# ---------------------------------------------------------------------------
# POST /recall
# ---------------------------------------------------------------------------


class RecallRequest(BaseModel):
    query: str
    session_id: str
    user_id: str | None = None
    max_tokens: int = 1024


class Citation(BaseModel):
    turn_id: str
    score: float
    snippet: str


class RecallResponse(BaseModel):
    context: str
    citations: list[Citation]


# ---------------------------------------------------------------------------
# POST /search
# ---------------------------------------------------------------------------


class SearchRequest(BaseModel):
    query: str
    session_id: str | None = None
    user_id: str | None = None
    limit: int = 10


class SearchResult(BaseModel):
    content: str
    score: float
    session_id: str
    timestamp: str  # ISO-8601
    metadata: dict[str, Any] = Field(default_factory=dict)


class SearchResponse(BaseModel):
    results: list[SearchResult]


# ---------------------------------------------------------------------------
# GET /users/{user_id}/memories
# ---------------------------------------------------------------------------


class Memory(BaseModel):
    id: str
    type: Literal["fact", "preference", "opinion", "event"]
    key: str
    value: str
    confidence: float
    source_session: str
    source_turn: str
    created_at: str  # ISO-8601
    updated_at: str  # ISO-8601
    supersedes: str | None = None
    active: bool


class MemoriesResponse(BaseModel):
    memories: list[Memory]


# ---------------------------------------------------------------------------
# GET /health
# ---------------------------------------------------------------------------


class HealthResponse(BaseModel):
    status: str = "ok"
