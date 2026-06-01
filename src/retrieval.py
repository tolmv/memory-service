"""Recall retrieval: query router → dense + sparse + graph → RRF → rerank.

No LLM on this path by default (latency). Returns ranked facts, opinion-arc
summaries, and recent episodes; src/assembly.py turns them into prose under budget.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

from sqlalchemy.ext.asyncio import AsyncSession

from src import store
from src.config import get_settings
from src.util import now_utc

_TEMPORAL_HINTS = (
    "when", "how long", "since", "before", "after", "date", "year", "month",
    "days", "ago", "first", "last time", "duration", "earlier", "recently",
)
_OPINION_HINTS = (
    "think", "opinion", "feel", "prefer", "favorite", "favourite", "like",
    "dislike", "hate", "enjoy", "stance", "view",
)
_MULTIHOP_HINTS = ("who", "whose", "which", "where", " of the ", "related")
# v3.1: aggregation band disabled (net-negative as implemented; see retrieve()).
_ENABLE_AGGREGATION = False
# count / sum / average / enumeration intents → return the COMPLETE set, not top-k.
_AGGREGATE_HINTS = (
    "how many", "how much", "how often", "number of", "total", "in total",
    "altogether", "combined", "average", "sum of", "count", "list all",
    "all the", "each of", "times", "every",
)
# NOTE (v9-step2): adding ordering hints (order/earliest/latest/sequence) was tested in
# the 5-step temporal A/B and tested INERT (s1 == base on both namespaces). Reverted to
# keep the router minimal — see CHANGELOG v9-steps.


@dataclass
class Profile:
    dense_w: float = 1.0
    sparse_w: float = 1.0
    graph_w: float = 1.0
    hops: int = 2
    is_temporal: bool = False
    is_opinion: bool = False
    is_aggregate: bool = False


@dataclass
class FactCand:
    id: int
    score: float
    row: dict


@dataclass
class OpinionSummary:
    topic_key: str
    topic: str
    stance: float | None
    trend: str
    text: str
    score: float
    src_turn: str | None = None


@dataclass
class EpisodeCand:
    id: int
    score: float
    row: dict


@dataclass
class RelationGroup:
    """The complete current set for one relation (count / sum / chronology answers)."""
    relation: str
    label: str
    members: list[dict] = field(default_factory=list)
    count: int = 0


@dataclass
class RetrievalResult:
    facts: list[FactCand] = field(default_factory=list)
    opinions: list[OpinionSummary] = field(default_factory=list)
    episodes: list[EpisodeCand] = field(default_factory=list)
    is_temporal: bool = False
    is_aggregate: bool = False
    groups: list[RelationGroup] = field(default_factory=list)


def should_synthesize(result: "RetrievalResult") -> bool:
    """Gate the recall-time synthesis call (v5). Only fire for non-trivial question
    shapes so direct single-fact recall (the strong buckets) is untouched:
      • the answer likely lives in an assistant turn → no extracted statements, or
      • the question is a count/sum/order/temporal question.
    """
    if result.is_aggregate or result.is_temporal:
        return True
    return not result.facts and not result.groups


def synthesis_passages(result: "RetrievalResult", k: int, max_chunks_per_turn: int = 2) -> list[str]:
    """Passages handed to the synthesizer: the retrieved episode turns (where
    assistant-authored answers live) plus the top facts, de-duplicated, capped at k.

    Each passage is prefixed with its date (v7) so the synthesizer can order events,
    compute intervals, and resolve relative time ("two weeks ago") — temporal questions
    were failing because passages arrived undated. For temporal we interleave the dated
    fact timeline with the event episodes. v9-step3: cap chunk episodes per source turn
    (keyed on turn_id) so sibling chunks of one long turn don't crowd out diverse dated
    turns once chunks are kept for temporal retrieval."""
    from src.util import to_iso

    passages: list[str] = []
    seen: set[str] = set()
    per_turn: dict = {}

    def add(text: str, dt) -> None:
        t = (text or "").strip()
        if not t:
            return
        key = t[:120]
        if key in seen:
            return
        seen.add(key)
        d = to_iso(dt)
        passages.append(f"[{d[:10]}] {t}" if d else t)

    def add_facts():
        for f in result.facts:
            add(f.row.get("fact_text", ""), f.row.get("valid_from"))
            if len(passages) >= k:
                return
        for g in result.groups:
            for m in g.members:
                add(m.get("fact_text", ""), m.get("valid_from"))
                if len(passages) >= k:
                    return

    def add_episodes():
        for e in result.episodes:
            # Cap chunks per source turn so one long turn's slices don't dominate.
            tid = e.row.get("turn_id")
            if tid is not None:
                if per_turn.get(tid, 0) >= max_chunks_per_turn:
                    continue
                per_turn[tid] = per_turn.get(tid, 0) + 1
            add(e.row.get("content", ""), e.row.get("ref_time"))
            if len(passages) >= k:
                return

    # Temporal: interleave dated facts and event episodes so BOTH the timeline and the
    # specific event turns reach the synthesizer (events often live only in episodes).
    # Else: episodes first (assistant spans), then facts.
    if result.is_temporal:
        def add_facts_n(limit_n):
            for f in result.facts:
                if len(passages) >= limit_n:
                    return
                add(f.row.get("fact_text", ""), f.row.get("valid_from"))

        add_facts_n(max(1, k // 2))  # half the budget to the dated-fact timeline
        add_episodes()               # then the specific event turns
        add_facts()                  # backfill any remaining budget
    else:
        add_episodes()
        add_facts()
    return passages[:k]


_SELF_TOKENS = re.compile(r"\buser'?s?\b", re.IGNORECASE)


def _clean_sparse_query(query: str) -> str:
    """Drop the generic 'user' token so plainto_tsquery's AND-match isn't forced to
    require a word that no fact_text contains (facts are *about* the user)."""
    cleaned = _SELF_TOKENS.sub(" ", query).strip()
    return cleaned or query


def route(query: str) -> Profile:
    q = f" {query.lower()} "
    is_temporal = any(h in q for h in _TEMPORAL_HINTS)
    is_opinion = any(h in q for h in _OPINION_HINTS)
    is_multihop = any(h in q for h in _MULTIHOP_HINTS)
    is_aggregate = any(h in q for h in _AGGREGATE_HINTS)
    p = Profile(is_temporal=is_temporal, is_opinion=is_opinion, is_aggregate=is_aggregate)
    if is_multihop:
        p.graph_w = 1.6
        p.hops = 2
    else:
        p.graph_w = 0.7
        p.hops = 1
    return p


def rrf(ranklists: list[tuple[float, list[int]]], k: int) -> dict[int, float]:
    scores: dict[int, float] = {}
    for weight, ids in ranklists:
        if weight <= 0:
            continue
        for rank, _id in enumerate(ids):
            scores[_id] = scores.get(_id, 0.0) + weight * (1.0 / (k + rank + 1))
    return scores


def _recency(dt, lam: float) -> float:
    if dt is None:
        return 1.0
    try:
        age_days = max((now_utc() - dt).total_seconds() / 86400.0, 0.0)
    except Exception:
        return 1.0
    return 1.0 / (1.0 + lam * age_days)


def _trend(stances: list[float]) -> str:
    if len(stances) < 2:
        return "stable"
    first, last = stances[0], stances[-1]
    if first * last < 0 and abs(first) > 0.2 and abs(last) > 0.2:
        return "flipped"
    if last - first > 0.25:
        return "strengthening" if last > 0 else "weakening"
    if first - last > 0.25:
        return "weakening" if last >= 0 else "strengthening"
    return "stable"


def _stance_label(value: float) -> str:
    if value > 0.2:
        return "positive"
    if value < -0.2:
        return "negative"
    return "mixed"


def compute_opinion(points: list[dict], lam: float) -> tuple[float | None, str, str]:
    """Weighted current stance + trend over an opinion's stance points."""
    pts = [(p["valid_from"], p["stance"], p["confidence"]) for p in points if p["stance"] is not None]
    if not pts:
        latest = points[-1]["fact_text"] if points else ""
        return None, "stable", latest
    now = now_utc()
    num = den = 0.0
    for dt, st, conf in pts:
        try:
            age = max((now - dt).total_seconds() / 86400.0, 0.0)
        except Exception:
            age = 0.0
        w = float(conf or 0.5) * math.exp(-lam * age)
        num += float(st) * w
        den += w
    value = num / den if den else 0.0
    trend = _trend([p[1] for p in pts])
    return value, trend, _stance_label(value)


async def retrieve(
    session: AsyncSession,
    *,
    user_id: str,
    query: str,
    query_vec: list[float] | None,
    limit: int = 30,
    extra_queries: list[tuple[str, list[float] | None]] | None = None,
) -> RetrievalResult:
    """Hybrid recall. `extra_queries` (v9 multi-query) are focused sub-queries whose
    dense+sparse rank-lists are fused IN ADDITION to the main query's, so specific events
    a single compound embedding misses still reach the candidate pool."""
    s = get_settings()
    p = route(query)
    prov_w = s.provenance_weights
    sparse_q = _clean_sparse_query(query)

    dense = (
        await store.dense_statements(session, user_id=user_id, query_vec=query_vec, k=s.dense_k)
        if query_vec
        else []
    )
    sparse = await store.sparse_statements(session, user_id=user_id, query=sparse_q, k=s.sparse_k)
    graph = (
        await store.graph_expand_statements(session, user_id=user_id, query=query, hops=p.hops, k=s.graph_k)
        if p.graph_w > 0
        else []
    )

    ranklists = [
        (p.dense_w, [i for i, _ in dense]),
        (p.sparse_w, [i for i, _ in sparse]),
        (p.graph_w, [i for i, _ in graph]),
    ]
    # v9: fold each sub-query's statement rank-lists into the fusion (lower weight so
    # they augment, not dominate, the main query).
    ep_extra: list[tuple[float, list[int]]] = []
    for sq_text, sq_vec in extra_queries or []:
        if sq_vec:
            d = await store.dense_statements(session, user_id=user_id, query_vec=sq_vec, k=s.dense_k)
            ranklists.append((0.7, [i for i, _ in d]))
        sp = await store.sparse_statements(
            session, user_id=user_id, query=_clean_sparse_query(sq_text), k=s.sparse_k
        )
        ranklists.append((0.7, [i for i, _ in sp]))

    fused = rrf(ranklists, s.rrf_k)

    rows = await store.statements_by_ids(session, list(fused.keys()))

    facts: list[FactCand] = []
    opinion_topics: dict[str, float] = {}
    for sid, fscore in fused.items():
        row = rows.get(sid)
        if row is None:
            continue
        if row["stype"] == "opinion":
            opinion_topics[row["topic_key"]] = max(opinion_topics.get(row["topic_key"], 0.0), fscore)
            continue
        conf = float(row["confidence"] or 0.5)
        pw = prov_w.get(row["provenance"], 0.5)
        rec = _recency(row["valid_from"], s.recency_lambda)
        # Temporal questions need the OLDER endpoints (intervals, ordering, "back then"),
        # so don't let recency down-weight them; keep recency only for non-temporal recall.
        rec_factor = 1.0 if p.is_temporal else (0.6 + 0.4 * rec)
        final = fscore * (0.5 + 0.5 * conf) * pw * rec_factor
        facts.append(FactCand(id=sid, score=final, row=row))
    facts.sort(key=lambda c: c.score, reverse=True)

    # Completeness pass: count / sum / average / chronology questions need the WHOLE
    # set of a relation, not the few facts that win the top-k ranker. Pick the
    # dominant set-valued relation(s) among the retrieved facts and pull the full set.
    #
    # DISABLED in v3.1: the naive version backfired (0 wins, 3 regressions on the
    # multi-session count/sum questions). It (a) excluded relation='other' where these
    # facts often live, picking the wrong dominant relation, and (b) emitted an
    # unfiltered global count that misled the judge and crowded out the specific facts.
    # A proper version (filter members to the question, compute the actual sum/count)
    # is deferred to v4. Flip _ENABLE_AGGREGATION to re-enable for experiments.
    groups: list[RelationGroup] = []
    if _ENABLE_AGGREGATION and (p.is_aggregate or p.is_temporal):
        tally: Counter = Counter()
        for fc in facts:
            if fc.row.get("cardinality") in ("multi", "event"):
                rel = fc.row.get("canonical_relation")
                if rel and rel != "other":
                    tally[rel] += 1
        for rel, _n in tally.most_common(2):
            members = await store.active_statements_by_relation(
                session, user_id=user_id, relation=rel, limit=40
            )
            if members:
                groups.append(
                    RelationGroup(
                        relation=rel, label=rel.replace("_", " "),
                        members=members, count=len(members),
                    )
                )

    opinions: list[OpinionSummary] = []
    for topic_key, oscore in opinion_topics.items():
        points = await store.topic_history(session, user_id=user_id, topic_key=topic_key)
        value, trend, label = compute_opinion(points, s.stance_decay_lambda)
        topic = topic_key.split(":")[-1].replace("_", " ")
        if value is None:
            line = label or f"View on {topic}"
        else:
            line = f"On {topic}: {label} stance ({value:+.2f}) [trend: {trend}]"
        opinions.append(
            OpinionSummary(
                topic_key=topic_key, topic=topic, stance=value, trend=trend,
                text=line, score=oscore, src_turn=None,
            )
        )
    opinions.sort(key=lambda o: o.score, reverse=True)

    # Recent / fallback episodes. v6: exclude fine-grained chunk rows for temporal /
    # aggregate queries — those need diverse WHOLE dated turns in the top-k, and chunks
    # (many slices of one turn) crowd them out. Chunks stay for everything else (they
    # surface a deep span of a long assistant turn for single-fact recall).
    # v6 gated chunks out for temporal/aggregate (diverse whole turns matter there).
    # v9-step3: when recall_temporal_chunks is on, KEEP chunks even for temporal — the
    # event clause often lives only in a chunk — relying on per-turn dedup downstream.
    include_chunks = (not (p.is_temporal or p.is_aggregate)) or s.recall_temporal_chunks
    ep_dense = (
        await store.dense_episodes(
            session, user_id=user_id, query_vec=query_vec, k=s.dense_k, include_chunks=include_chunks
        )
        if query_vec
        else []
    )
    ep_sparse = await store.sparse_episodes(
        session, user_id=user_id, query=sparse_q, k=s.sparse_k, include_chunks=include_chunks
    )
    ep_ranklists = [(1.0, [i for i, _ in ep_dense]), (1.0, [i for i, _ in ep_sparse])]
    # v9: fold sub-query episode rank-lists so the specific event turns surface.
    for sq_text, sq_vec in extra_queries or []:
        if sq_vec:
            d = await store.dense_episodes(
                session, user_id=user_id, query_vec=sq_vec, k=s.dense_k, include_chunks=include_chunks
            )
            ep_ranklists.append((0.7, [i for i, _ in d]))
        sp = await store.sparse_episodes(
            session, user_id=user_id, query=_clean_sparse_query(sq_text), k=s.sparse_k,
            include_chunks=include_chunks,
        )
        ep_ranklists.append((0.7, [i for i, _ in sp]))
    ep_fused = rrf(ep_ranklists, s.rrf_k)
    ep_rows = await store.episodes_by_ids(session, list(ep_fused.keys()))
    episodes: list[EpisodeCand] = []
    for eid, fscore in ep_fused.items():
        row = ep_rows.get(eid)
        if row is None:
            continue
        rec = _recency(row["ref_time"], s.recency_lambda)
        episodes.append(EpisodeCand(id=eid, score=fscore * (0.6 + 0.4 * rec), row=row))
    episodes.sort(key=lambda c: c.score, reverse=True)

    return RetrievalResult(
        facts=facts[:limit],
        opinions=opinions[: max(8, limit // 3)],
        episodes=episodes[: max(8, limit // 3)],
        is_temporal=p.is_temporal,
        is_aggregate=p.is_aggregate,
        groups=groups,
    )
