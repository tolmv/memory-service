"""All data access via SQLAlchemy 2.0 (async).

ORM/Core for inserts, updates, deletes and the typed vector/full-text selects;
a single raw `text()` for the recursive graph CTE. Read helpers return RowMapping
(dict-like) so callers use `row["col"]`. The "current fact" predicate is centralized.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import and_, delete, func, insert, not_, null, or_, select, text, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from src.db_models import Entity, Episode, Statement

_GENERIC_NAMES = ("user", "i", "me", "the user", "myself", "you")

_STATEMENT_COLS = (
    Statement.id, Statement.user_id, Statement.subject_id, Statement.object_id,
    Statement.object_literal, Statement.stype, Statement.canonical_relation,
    Statement.predicate_raw, Statement.cardinality, Statement.stance, Statement.fact_text,
    Statement.valid_from, Statement.valid_to, Statement.ingested_at, Statement.invalidated_at,
    Statement.confidence, Statement.provenance, Statement.source_episode, Statement.topic_key,
    Statement.supersedes, Statement.active,
)


def _current_conds():
    """A statement is *current* iff active, not transaction-invalidated, valid open."""
    return (
        Statement.active.is_(True),
        Statement.invalidated_at.is_(None),
        or_(Statement.valid_to.is_(None), Statement.valid_to > func.now()),
    )


# ---------------------------------------------------------------------------
# episodes
# ---------------------------------------------------------------------------


async def get_turn_episode_ids(session: AsyncSession, turn_id: str) -> list[int]:
    res = await session.execute(
        select(Episode.id).where(Episode.turn_id == turn_id).order_by(Episode.ord)
    )
    return [r[0] for r in res.all()]


async def insert_episode(
    session: AsyncSession,
    *,
    turn_id: str,
    ord: int,
    session_id: str,
    user_id: str | None,
    role: str,
    name: str | None,
    content: str,
    ref_time: datetime,
    metadata: dict[str, Any],
    embedding: list[float] | None,
) -> int | None:
    stmt = (
        pg_insert(Episode)
        .values(
            turn_id=turn_id,
            ord=ord,
            session_id=session_id,
            user_id=user_id,
            role=role,
            name=name,
            content=content,
            ref_time=ref_time,
            metadata_=metadata or {},
            embedding=embedding,
        )
        .on_conflict_do_nothing(index_elements=["turn_id", "ord"])
        .returning(Episode.id)
    )
    res = await session.execute(stmt)
    row = res.first()
    return row[0] if row else None


# Episode `ord` >= this value marks a v6 chunk row (a finer-grained slice of a long
# message), not an original message. Kept in sync with services.ingest._CHUNK_ORD_BASE.
CHUNK_ORD_BASE = 1000


async def session_recent_messages(
    session: AsyncSession, *, session_id: str, limit: int = 12
) -> list[dict]:
    res = await session.execute(
        select(Episode.role, Episode.name, Episode.content)
        # Exclude v6 chunk rows so the coreference window sees only real messages.
        .where(Episode.session_id == session_id, Episode.ord < CHUNK_ORD_BASE)
        .order_by(Episode.ref_time.desc(), Episode.id.desc())
        .limit(limit)
    )
    rows = [{"role": r.role, "name": r.name, "content": r.content} for r in res.all()]
    rows.reverse()
    return rows


# ---------------------------------------------------------------------------
# entities
# ---------------------------------------------------------------------------


async def find_entity_by_canonical(
    session: AsyncSession, *, user_id: str, canonical_name: str
) -> int | None:
    res = await session.execute(
        select(Entity.id)
        .where(Entity.user_id == user_id, Entity.canonical_name == canonical_name)
        .limit(1)
    )
    row = res.first()
    return row[0] if row else None


async def find_entity_candidates(
    session: AsyncSession,
    *,
    user_id: str,
    canonical_name: str,
    name_embedding: list[float] | None,
    sim_threshold: float = 0.45,
    limit: int = 5,
) -> list[dict]:
    trgm = func.similarity(Entity.canonical_name, canonical_name)
    if name_embedding is not None:
        emb_sim = 1 - Entity.name_embedding.cosine_distance(name_embedding)
        stmt = (
            select(Entity.id, Entity.canonical_name, trgm.label("trgm"), emb_sim.label("emb_sim"))
            .where(
                Entity.user_id == user_id,
                or_(trgm > sim_threshold, Entity.name_embedding.is_not(None)),
            )
            .order_by(func.greatest(trgm, func.coalesce(emb_sim, 0)).desc())
            .limit(limit)
        )
    else:
        stmt = (
            select(Entity.id, Entity.canonical_name, trgm.label("trgm"), null().label("emb_sim"))
            .where(Entity.user_id == user_id, trgm > sim_threshold)
            .order_by(trgm.desc())
            .limit(limit)
        )
    return list((await session.execute(stmt)).mappings().all())


async def insert_entity(
    session: AsyncSession,
    *,
    user_id: str,
    name: str,
    canonical_name: str,
    etype: str | None,
    name_embedding: list[float] | None,
) -> int:
    res = await session.execute(
        insert(Entity)
        .values(
            user_id=user_id,
            name=name,
            canonical_name=canonical_name,
            etype=etype,
            name_embedding=name_embedding,
        )
        .returning(Entity.id)
    )
    return res.scalar_one()


# ---------------------------------------------------------------------------
# statements (write)
# ---------------------------------------------------------------------------


async def insert_statement(
    session: AsyncSession,
    *,
    user_id: str,
    subject_id: int | None,
    object_id: int | None,
    object_literal: str | None,
    stype: str,
    canonical_relation: str,
    predicate_raw: str | None,
    cardinality: str,
    stance: float | None,
    fact_text: str,
    embedding: list[float] | None,
    valid_from: datetime,
    valid_to: datetime | None,
    confidence: float,
    provenance: str,
    source_episode: int | None,
    topic_key: str,
    supersedes: int | None,
    active: bool,
    invalidated_at: datetime | None = None,
) -> int:
    res = await session.execute(
        insert(Statement)
        .values(
            user_id=user_id,
            subject_id=subject_id,
            object_id=object_id,
            object_literal=object_literal,
            stype=stype,
            canonical_relation=canonical_relation,
            predicate_raw=predicate_raw,
            cardinality=cardinality,
            stance=stance,
            fact_text=fact_text,
            embedding=embedding,
            valid_from=valid_from,
            valid_to=valid_to,
            confidence=confidence,
            provenance=provenance,
            source_episode=source_episode,
            topic_key=topic_key,
            supersedes=supersedes,
            active=active,
            invalidated_at=invalidated_at,
        )
        .returning(Statement.id)
    )
    return res.scalar_one()


async def active_statements_for_topic(
    session: AsyncSession, *, user_id: str, topic_key: str
) -> list[dict]:
    stmt = (
        select(
            Statement.id, Statement.object_id, Statement.object_literal, Statement.fact_text,
            Statement.valid_from, Statement.valid_to, Statement.confidence, Statement.provenance,
            Statement.stance, Statement.canonical_relation,
        )
        .where(Statement.user_id == user_id, Statement.topic_key == topic_key, *_current_conds())
        .order_by(Statement.valid_from.desc(), Statement.id.desc())
    )
    return list((await session.execute(stmt)).mappings().all())


async def superseded_object_identities(
    session: AsyncSession, *, user_id: str, topic_key: str
) -> list[dict]:
    """Objects from *non-current* statements of this topic (superseded/expired
    history). Used to avoid resurrecting a stale re-mention of an old value."""
    stmt = (
        select(Statement.object_id, Statement.object_literal, Statement.valid_from)
        .where(
            Statement.user_id == user_id,
            Statement.topic_key == topic_key,
            not_(and_(*_current_conds())),
        )
    )
    return list((await session.execute(stmt)).mappings().all())


async def close_statement(
    session: AsyncSession, *, statement_id: int, valid_to: datetime | None, invalidate: bool
) -> None:
    values: dict[str, Any] = {
        "active": False,
        "valid_to": func.coalesce(valid_to, Statement.valid_to),
    }
    if invalidate:
        values["invalidated_at"] = func.now()
    await session.execute(update(Statement).where(Statement.id == statement_id).values(**values))


# ---------------------------------------------------------------------------
# retrieval (read)
# ---------------------------------------------------------------------------


async def dense_statements(
    session: AsyncSession, *, user_id: str, query_vec: list[float], k: int
) -> list[tuple[int, float]]:
    dist = Statement.embedding.cosine_distance(query_vec)
    stmt = (
        select(Statement.id, (1 - dist).label("score"))
        .where(Statement.user_id == user_id, Statement.embedding.is_not(None), *_current_conds())
        .order_by(dist)
        .limit(k)
    )
    return [(r.id, float(r.score)) for r in (await session.execute(stmt)).all()]


async def sparse_statements(
    session: AsyncSession, *, user_id: str, query: str, k: int
) -> list[tuple[int, float]]:
    tsq = func.plainto_tsquery("english", query)
    score = func.ts_rank_cd(Statement.tsv, tsq)
    stmt = (
        select(Statement.id, score.label("score"))
        .where(Statement.user_id == user_id, *_current_conds(), Statement.tsv.op("@@")(tsq))
        .order_by(score.desc())
        .limit(k)
    )
    return [(r.id, float(r.score)) for r in (await session.execute(stmt)).all()]


_GRAPH_SQL = text(
    """
    WITH RECURSIVE seeds AS (
        SELECT id AS entity_id
        FROM entities
        WHERE user_id = :user_id
          AND lower(canonical_name) NOT IN ('user','i','me','the user','myself','you')
          AND length(canonical_name) >= 2
          AND position(lower(canonical_name) in lower(:query)) > 0
        LIMIT 25
    ),
    reach(entity_id, depth) AS (
        SELECT entity_id, 0 FROM seeds
        UNION
        SELECT CASE WHEN s.subject_id = r.entity_id THEN s.object_id
                    ELSE s.subject_id END AS entity_id,
               r.depth + 1
        FROM reach r
        JOIN statements s ON (s.subject_id = r.entity_id OR s.object_id = r.entity_id)
        WHERE r.depth < :hops
          AND s.user_id = :user_id
          AND s.active AND s.invalidated_at IS NULL
          AND (s.valid_to IS NULL OR s.valid_to > now())
          AND s.subject_id IS NOT NULL AND s.object_id IS NOT NULL
    )
    SELECT DISTINCT s.id
    FROM statements s
    JOIN reach r ON (s.subject_id = r.entity_id OR s.object_id = r.entity_id)
    WHERE s.user_id = :user_id
      AND s.active AND s.invalidated_at IS NULL
      AND (s.valid_to IS NULL OR s.valid_to > now())
    LIMIT :k
    """
)


async def graph_expand_statements(
    session: AsyncSession, *, user_id: str, query: str, hops: int, k: int
) -> list[tuple[int, float]]:
    res = await session.execute(
        _GRAPH_SQL, {"user_id": user_id, "query": query, "hops": hops, "k": k}
    )
    return [(r[0], 1.0) for r in res.all()]


async def dense_episodes(
    session: AsyncSession, *, user_id: str, query_vec: list[float], k: int, include_chunks: bool = True
) -> list[tuple[int, float]]:
    dist = Episode.embedding.cosine_distance(query_vec)
    conds = [Episode.user_id == user_id, Episode.embedding.is_not(None)]
    if not include_chunks:
        # v6: drop fine-grained chunk rows for queries (temporal/aggregate) that need
        # diverse whole turns, not many slices of one turn, in the top-k.
        conds.append(Episode.ord < CHUNK_ORD_BASE)
    stmt = select(Episode.id, (1 - dist).label("score")).where(*conds).order_by(dist).limit(k)
    return [(r.id, float(r.score)) for r in (await session.execute(stmt)).all()]


async def sparse_episodes(
    session: AsyncSession, *, user_id: str, query: str, k: int, include_chunks: bool = True
) -> list[tuple[int, float]]:
    tsq = func.plainto_tsquery("english", query)
    score = func.ts_rank_cd(Episode.content_tsv, tsq)
    conds = [Episode.user_id == user_id, Episode.content_tsv.op("@@")(tsq)]
    if not include_chunks:
        conds.append(Episode.ord < CHUNK_ORD_BASE)
    stmt = select(Episode.id, score.label("score")).where(*conds).order_by(score.desc()).limit(k)
    return [(r.id, float(r.score)) for r in (await session.execute(stmt)).all()]


async def statements_by_ids(session: AsyncSession, ids: list[int]) -> dict[int, dict]:
    if not ids:
        return {}
    stmt = (
        select(
            *_STATEMENT_COLS,
            Episode.session_id.label("src_session"),
            Episode.turn_id.label("src_turn"),
            Episode.ref_time.label("src_time"),
        )
        .select_from(Statement)
        .join(Episode, Episode.id == Statement.source_episode, isouter=True)
        .where(Statement.id.in_(ids))
    )
    rows = (await session.execute(stmt)).mappings().all()
    return {r["id"]: r for r in rows}


async def episodes_by_ids(session: AsyncSession, ids: list[int]) -> dict[int, dict]:
    if not ids:
        return {}
    stmt = select(
        Episode.id, Episode.turn_id, Episode.session_id, Episode.role,
        Episode.content, Episode.ref_time,
    ).where(Episode.id.in_(ids))
    rows = (await session.execute(stmt)).mappings().all()
    return {r["id"]: r for r in rows}


async def topic_history(session: AsyncSession, *, user_id: str, topic_key: str) -> list[dict]:
    stmt = (
        select(
            Statement.id, Statement.stance, Statement.confidence, Statement.provenance,
            Statement.valid_from, Statement.fact_text,
        )
        .where(
            Statement.user_id == user_id,
            Statement.topic_key == topic_key,
            Statement.invalidated_at.is_(None),
        )
        .order_by(Statement.valid_from.asc(), Statement.id.asc())
    )
    return list((await session.execute(stmt)).mappings().all())


async def active_statements_by_relation(
    session: AsyncSession, *, user_id: str, relation: str, limit: int = 40
) -> list[dict]:
    """All CURRENT statements for one canonical_relation, oldest-first.

    The recall completeness pass uses this to return the WHOLE set for a relation
    (all pets, all trips, all purchases, …) instead of only the top-k facts that
    survive the ranker + token budget — what count / sum / chronology questions need.
    """
    stmt = (
        select(
            *_STATEMENT_COLS,
            Episode.session_id.label("src_session"),
            Episode.turn_id.label("src_turn"),
            Episode.ref_time.label("src_time"),
        )
        .select_from(Statement)
        .join(Episode, Episode.id == Statement.source_episode, isouter=True)
        .where(
            Statement.user_id == user_id,
            Statement.canonical_relation == relation,
            *_current_conds(),
        )
        .order_by(Statement.valid_from.asc(), Statement.id.asc())
        .limit(limit)
    )
    return list((await session.execute(stmt)).mappings().all())


# ---------------------------------------------------------------------------
# memories dump + deletes
# ---------------------------------------------------------------------------


async def all_statements_for_user(session: AsyncSession, user_id: str) -> list[dict]:
    stmt = (
        select(
            *_STATEMENT_COLS,
            Episode.session_id.label("src_session"),
            Episode.turn_id.label("src_turn"),
        )
        .select_from(Statement)
        .join(Episode, Episode.id == Statement.source_episode, isouter=True)
        .where(Statement.user_id == user_id)
        .order_by(
            Statement.active.desc(), Statement.topic_key.asc(),
            Statement.valid_from.desc(), Statement.id.desc(),
        )
    )
    return list((await session.execute(stmt)).mappings().all())


async def delete_session(session: AsyncSession, session_id: str) -> None:
    await session.execute(
        delete(Statement).where(
            Statement.source_episode.in_(select(Episode.id).where(Episode.session_id == session_id))
        )
    )
    await session.execute(delete(Episode).where(Episode.session_id == session_id))


async def delete_user(session: AsyncSession, user_id: str) -> None:
    await session.execute(delete(Statement).where(Statement.user_id == user_id))
    await session.execute(delete(Entity).where(Entity.user_id == user_id))
    await session.execute(delete(Episode).where(Episode.user_id == user_id))
