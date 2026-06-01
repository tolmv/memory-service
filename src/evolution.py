"""Fact-evolution engine — cardinality decides the regime (README §5).

single    → supersession (one active slot; provenance-aware contradiction)
multi     → coexist (keyed by object; dedup the same object)
per_topic → opinion arc (never supersede; every utterance is a new stance point)
event     → time-bounded insert

Operates inside the ingest transaction. Returns the new statement id, or None when
the statement was a duplicate and nothing was written.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy.ext.asyncio import AsyncSession

from src import store
from src.config import DEFAULT_PROVENANCE_WEIGHTS
from src.extraction import ExtractedStatement
from src.taxonomy import normalize_object


def _identity(object_id: int | None, object_literal: str | None) -> tuple[str, object]:
    if object_id is not None:
        return ("e", object_id)
    return ("l", normalize_object(object_literal))


def _prov_weight(provenance: str) -> float:
    return DEFAULT_PROVENANCE_WEIGHTS.get(provenance, 0.5)


async def _insert(
    session: AsyncSession,
    *,
    stmt: ExtractedStatement,
    user_id: str,
    subject_id: int | None,
    object_id: int | None,
    embedding: list[float] | None,
    source_episode: int | None,
    valid_to: datetime | None,
    active: bool,
    supersedes: int | None,
    invalidated_at: datetime | None = None,
) -> int:
    return await store.insert_statement(
        session,
        user_id=user_id,
        subject_id=subject_id,
        object_id=object_id,
        object_literal=stmt.object_literal,
        stype=stmt.stype,
        canonical_relation=stmt.canonical_relation,
        predicate_raw=stmt.predicate_raw,
        cardinality=stmt.cardinality,
        stance=stmt.stance,
        fact_text=stmt.fact_text,
        embedding=embedding,
        valid_from=stmt.valid_from,
        valid_to=valid_to,
        confidence=stmt.confidence,
        provenance=stmt.provenance,
        source_episode=source_episode,
        topic_key=stmt.topic_key,
        supersedes=supersedes,
        active=active,
        invalidated_at=invalidated_at,
    )


async def apply(
    session: AsyncSession,
    *,
    stmt: ExtractedStatement,
    user_id: str,
    subject_id: int | None,
    object_id: int | None,
    embedding: list[float] | None,
    source_episode: int | None,
) -> int | None:
    card = stmt.cardinality

    if card == "per_topic":
        # Opinion arc: append a stance point; never supersede.
        return await _insert(
            session, stmt=stmt, user_id=user_id, subject_id=subject_id, object_id=object_id,
            embedding=embedding, source_episode=source_episode, valid_to=None, active=True,
            supersedes=None,
        )

    current = await store.active_statements_for_topic(session, user_id=user_id, topic_key=stmt.topic_key)

    if card in ("multi", "event"):
        # Keyed by object → coexist with siblings; dedup the identical object.
        new_id_ = _identity(object_id, stmt.object_literal)
        for row in current:
            if _identity(row["object_id"], row["object_literal"]) == new_id_:
                return None  # already known
        return await _insert(
            session, stmt=stmt, user_id=user_id, subject_id=subject_id, object_id=object_id,
            embedding=embedding, source_episode=source_episode, valid_to=None, active=True,
            supersedes=None,
        )

    # ----- single → supersession ------------------------------------------
    if not current:
        return await _insert(
            session, stmt=stmt, user_id=user_id, subject_id=subject_id, object_id=object_id,
            embedding=embedding, source_episode=source_episode, valid_to=None, active=True,
            supersedes=None,
        )

    old = current[0]  # most recent current statement for this single-slot topic
    new_ident = _identity(object_id, stmt.object_literal)
    old_ident = _identity(old["object_id"], old["object_literal"])

    if new_ident == old_ident:
        return None  # same fact restated → dedup

    old_id = old["id"]
    old_from: datetime = old["valid_from"]
    w_new = _prov_weight(stmt.provenance)
    w_old = _prov_weight(old["provenance"])

    # History guard: a turn's coreference window can make the extractor re-mention an
    # already-superseded value (e.g. the old employer), stamped with the new turn's
    # time. Such a re-mention must not resurrect the stale value and flip the current
    # fact back. Skip it when the value is already in this topic's history AND its
    # valid_from is not strictly newer than the current fact (a genuine return to an
    # old value would carry a later valid_from and is allowed through).
    if not stmt.correction and stmt.valid_from <= old_from:
        history = await store.superseded_object_identities(
            session, user_id=user_id, topic_key=stmt.topic_key
        )
        hist_idents = {_identity(h["object_id"], h["object_literal"]) for h in history}
        if new_ident in hist_idents:
            return None

    if stmt.correction:
        # Correction: the old value was wrong → transaction-invalidate it.
        await store.close_statement(session, statement_id=old_id, valid_to=stmt.valid_from, invalidate=True)
        return await _insert(
            session, stmt=stmt, user_id=user_id, subject_id=subject_id, object_id=object_id,
            embedding=embedding, source_episode=source_episode, valid_to=None, active=True,
            supersedes=old_id,
        )

    if w_new < w_old:
        # Weaker source contradicting a stronger one (e.g. assistant guess vs user
        # fact). Keep the old current; store the new one as inactive history.
        return await _insert(
            session, stmt=stmt, user_id=user_id, subject_id=subject_id, object_id=object_id,
            embedding=embedding, source_episode=source_episode,
            valid_to=old_from, active=False, supersedes=None,
        )

    if stmt.valid_from >= old_from:
        # Genuine update: close the old interval, supersede with the new value.
        await store.close_statement(session, statement_id=old_id, valid_to=stmt.valid_from, invalidate=False)
        return await _insert(
            session, stmt=stmt, user_id=user_id, subject_id=subject_id, object_id=object_id,
            embedding=embedding, source_episode=source_episode, valid_to=None, active=True,
            supersedes=old_id,
        )

    # Late-arriving historical fact (older than current) → insert as closed history,
    # leave the current value untouched.
    return await _insert(
        session, stmt=stmt, user_id=user_id, subject_id=subject_id, object_id=object_id,
        embedding=embedding, source_episode=source_episode,
        valid_to=old_from, active=False, supersedes=None,
    )
