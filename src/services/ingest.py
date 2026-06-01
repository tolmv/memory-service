"""POST /turns orchestration: episodes → extraction → entities → evolution → COMMIT.

LLM work (embeddings, extraction) runs *outside* the write transaction so we don't
hold DB locks across network I/O; the actual writes are one atomic transaction,
giving the contract's synchronous read-after-write guarantee.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging

from src import db, evolution, store
from src.config import get_settings
from src.entities import resolve_entity
from src.extraction import extract_statements, format_messages
from src.llm import get_llm
from src.schemas import Message, TurnRequest
from src.store import CHUNK_ORD_BASE as _CHUNK_ORD_BASE
from src.util import chunk_text, effective_user_id, parse_timestamp, truncate

logger = logging.getLogger(__name__)


def compute_turn_id(payload: TurnRequest) -> str:
    meta_id = payload.metadata.get("turn_id") if isinstance(payload.metadata, dict) else None
    if meta_id:
        return str(meta_id)
    h = hashlib.sha1()
    # Scope by user so two users posting identical content to the same session_id get
    # distinct turn_ids (cross-user idempotency isolation; also lets a parallel A/B
    # namespace re-ingest the same haystack under a different user_id).
    h.update((payload.user_id or "").encode("utf-8"))
    h.update(b"|")
    h.update(payload.session_id.encode("utf-8"))
    h.update(b"|")
    h.update((payload.timestamp or "").encode("utf-8"))
    for m in payload.messages:
        h.update(b"|")
        h.update(f"{m.role}:{m.content}".encode("utf-8"))
    return f"{payload.session_id}:{h.hexdigest()[:16]}"


def _window_text(rows: list[dict]) -> str:
    return "\n".join(f"{r['role']}: {r['content']}" for r in rows)


async def ingest_turn(payload: TurnRequest) -> str:
    settings = get_settings()
    ref_time = parse_timestamp(payload.timestamp)
    eff_user = effective_user_id(payload.user_id, payload.session_id)
    turn_id = compute_turn_id(payload)

    messages: list[Message] = [
        Message(role=m.role, name=m.name, content=truncate(m.content or "", settings.max_content_chars))
        for m in payload.messages
    ]

    # -- read phase: idempotency + coreference window (no txn held over LLM) --
    async with db.session() as session:
        if await store.get_turn_episode_ids(session, turn_id):
            return turn_id  # already ingested
        window_rows = await store.session_recent_messages(
            session, session_id=payload.session_id, limit=12
        )
    window_text = _window_text(window_rows)
    current_turn_text = format_messages(messages)

    # -- LLM phase: embeddings + extraction --
    # Message-embedding and extraction are independent → run them concurrently to
    # halve the per-session latency that dominates haystack ingestion.
    llm = get_llm()
    msg_vecs, extracted = await asyncio.gather(
        llm.embed([m.content for m in messages], task_type="RETRIEVAL_DOCUMENT"),
        extract_statements(
            current_turn_text=current_turn_text,
            window_text=window_text,
            ref_time=ref_time,
            effective_user=eff_user,
        ),
    )
    fact_vecs: list = []
    if extracted:
        fact_vecs = await llm.embed([e.fact_text for e in extracted], task_type="RETRIEVAL_DOCUMENT")

    # v6: chunk long messages into extra finer-grained episode rows so a specific span
    # (a list item, a table row, a recipe line) gets its own embedding and can rank into
    # retrieval. Chunks are ADDED alongside the full turn (which still serves full-turn
    # rendering and synthesis). Built per message; flattened with the source msg index.
    chunk_recs: list[tuple[int, str]] = []  # (source message index, chunk text)
    if settings.ingest_chunking:
        for mi, m in enumerate(messages):
            for ch in chunk_text(
                m.content,
                min_chars=settings.chunk_min_chars,
                size=settings.chunk_size,
                overlap=settings.chunk_overlap,
            ):
                chunk_recs.append((mi, ch))
    chunk_vecs: list = []
    if chunk_recs:
        chunk_vecs = await llm.embed([c for _, c in chunk_recs], task_type="RETRIEVAL_DOCUMENT")

    # -- write phase: one atomic transaction --
    async with db.session() as session:
        async with session.begin():
            if await store.get_turn_episode_ids(session, turn_id):
                return turn_id  # race: ingested concurrently

            episode_ids: list[int] = []
            primary_episode: int | None = None
            for ord_, (m, vec) in enumerate(zip(messages, msg_vecs)):
                eid = await store.insert_episode(
                    session,
                    turn_id=turn_id,
                    ord=ord_,
                    session_id=payload.session_id,
                    user_id=payload.user_id,
                    role=m.role,
                    name=m.name,
                    content=m.content,
                    ref_time=ref_time,
                    metadata=payload.metadata or {},
                    embedding=vec,
                )
                if eid is not None:
                    episode_ids.append(eid)
                    if primary_episode is None and m.role == "user":
                        primary_episode = eid
            if primary_episode is None and episode_ids:
                primary_episode = episode_ids[0]

            # v6: persist chunk episodes (retrievable, but tagged so they are NOT
            # re-extracted and do NOT enter the coreference window).
            for ci, ((mi, ch), cvec) in enumerate(zip(chunk_recs, chunk_vecs or [None] * len(chunk_recs))):
                src_msg = messages[mi] if mi < len(messages) else messages[0]
                cmeta = dict(payload.metadata or {})
                cmeta["chunk"] = True
                cmeta["chunk_of_ord"] = mi
                await store.insert_episode(
                    session,
                    turn_id=turn_id,
                    ord=_CHUNK_ORD_BASE + ci,
                    session_id=payload.session_id,
                    user_id=payload.user_id,
                    role=src_msg.role,
                    name=src_msg.name,
                    content=ch,
                    ref_time=ref_time,
                    metadata=cmeta,
                    embedding=cvec,
                )

            for e, fvec in zip(extracted, fact_vecs or [None] * len(extracted)):
                try:
                    subject_id = await resolve_entity(session, user_id=eff_user, name=e.subject_name)
                    object_id = None
                    if e.object_name:
                        object_id = await resolve_entity(session, user_id=eff_user, name=e.object_name)
                    await evolution.apply(
                        session,
                        stmt=e,
                        user_id=eff_user,
                        subject_id=subject_id,
                        object_id=object_id,
                        embedding=fvec,
                        source_episode=primary_episode,
                    )
                except Exception:
                    logger.exception("Failed to persist a statement; continuing")

    return turn_id
