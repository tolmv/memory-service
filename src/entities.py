"""Entity resolution / dedup so "my dog" / "Biscuit" / "the dog" collapse to one
graph node per user. Trigram + exact match (embedding optional)."""

from __future__ import annotations

from sqlalchemy.ext.asyncio import AsyncSession

from src import store
from src.taxonomy import normalize_object

_SELF = {"i", "me", "myself", "my", "mine", "the user", "user"}

_TRGM_THRESHOLD = 0.6
_EMB_THRESHOLD = 0.85


async def resolve_entity(
    session: AsyncSession,
    *,
    user_id: str,
    name: str,
    embedding: list[float] | None = None,
) -> int:
    raw = (name or "").strip() or "user"
    canon = normalize_object(raw)
    if not canon or canon in _SELF:
        canon, raw = "user", "user"

    existing = await store.find_entity_by_canonical(session, user_id=user_id, canonical_name=canon)
    if existing is not None:
        return existing

    candidates = await store.find_entity_candidates(
        session, user_id=user_id, canonical_name=canon, name_embedding=embedding
    )
    for c in candidates:
        trgm = float(c.get("trgm") or 0.0)
        emb = float(c.get("emb_sim") or 0.0)
        if trgm >= _TRGM_THRESHOLD or (embedding is not None and emb >= _EMB_THRESHOLD):
            return c["id"]

    return await store.insert_entity(
        session, user_id=user_id, name=raw, canonical_name=canon, etype=None, name_embedding=embedding
    )
