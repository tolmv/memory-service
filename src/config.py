"""Runtime configuration.

A thin wrapper over environment variables (loaded from `.env` for local/host runs).
No `pydantic-settings` dependency — a frozen dataclass keeps it explicit and cheap.

Degradation: if `GOOGLE_API_KEY` is unset, `llm_enabled` is False and the service
runs in a lexical-only mode (episodes are still stored; recall falls back to BM25).
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()


def _normalize_db_url(url: str | None) -> str:
    """Return a SQLAlchemy async URL using the psycopg (v3) driver.

    Accepts `postgres://`, `postgresql://`, or an already-qualified
    `postgresql+psycopg://` and normalizes to `postgresql+psycopg://`, matching the
    root `db.py` probe. Query params (e.g. Neon's `?sslmode=require`) are preserved.
    """
    if not url:
        return ""
    if url.startswith("postgresql+"):
        return url
    return re.sub(r"^postgres(ql)?:", "postgresql+psycopg:", url)


def _get_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _get_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


# Provenance → multiplier used in recall rerank and contradiction resolution.
# Explicit user statements beat assistant guesses.
DEFAULT_PROVENANCE_WEIGHTS: dict[str, float] = {
    "explicit_user": 1.0,
    "tool": 0.9,
    "implicit_inference": 0.75,
    "assistant": 0.4,
}

# Base confidence assigned by the extractor when the model leaves it unset,
# keyed by provenance (README §4 table).
DEFAULT_PROVENANCE_CONFIDENCE: dict[str, float] = {
    "explicit_user": 0.95,
    "tool": 0.9,
    "implicit_inference": 0.8,
    "assistant": 0.35,
}

# Gemini pricing for cost ESTIMATES only (USD per 1M tokens). Public list prices
# change over time — override via env (PRICE_<MODEL>_IN / _OUT, PRICE_EMBED) if needed.
# Keyed by a substring of the model name. (in_per_million, out_per_million).
DEFAULT_MODEL_PRICING: dict[str, tuple[float, float]] = {
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-embedding": (0.15, 0.0),
}


def price_for(model: str, pricing: dict[str, tuple[float, float]] | None = None) -> tuple[float, float]:
    """Return (input_usd_per_1M, output_usd_per_1M) for a model name by substring match."""
    table = pricing or DEFAULT_MODEL_PRICING
    for key, prices in table.items():
        if key in model:
            return prices
    return (0.0, 0.0)


@dataclass(frozen=True)
class Settings:
    database_url: str
    google_api_key: str | None

    extraction_model: str
    rerank_model: str
    embedding_model: str
    embed_dim: int

    auth_token: str | None

    # recall / ranking tunables
    rrf_k: int
    recency_lambda: float          # per-day decay for recency weight
    stance_decay_lambda: float     # per-day decay for opinion-arc weighting
    provenance_weights: dict[str, float] = field(default_factory=dict)

    default_max_tokens: int = 1024
    max_content_chars: int = 16_000
    recall_llm_rerank: bool = False

    # v4 recall-path levers (env-toggleable so each can be A/B-swept independently).
    # Defaults reflect the paired sweep (scripts/v4_recall_sweep.sh + v4_compare.py):
    # full_assistant_turn + aggregation ("BC") gave +2 strict fixes / 0 strict
    # regressions over a 2-qid judge-noise floor; the as-of anchor was net-negative.
    recall_asof_anchor: bool = False        # emit an "as of <latest date>" line — OFF (hurt)
    recall_full_assistant_turn: bool = True   # render the full matched turn when no statements
    recall_aggregation: bool = True         # broaden episode coverage for count/sum/order intents
    # v5: grounded recall-time answer synthesis (one flash call), gated to non-trivial
    # question shapes only. Sweep validated it: +4 strict fixes / 0 strict regressions
    # over a 3-qid judge-noise floor (BC_synth 27/45 vs BC 24/45). Default ON.
    recall_synthesis: bool = True
    recall_synth_passages: int = 6          # passages handed to the synthesizer
    # v7: honour a "[Current date: …]" prefix in the recall query as the reference date
    # for relative-time temporal questions ("two weeks ago"). Off until A/B-validated.
    recall_temporal_asof: bool = False
    # v9: multi-query retrieval — decompose temporal/aggregate questions into focused
    # sub-queries so the specific events reach the candidate pool. Off until A/B-validated.
    recall_multi_query: bool = False
    recall_multi_query_n: int = 5
    # v9-step3: KEEP chunk episodes for temporal/aggregate retrieval (v6 gated them out,
    # which is harmful when the event clause lives only in a chunk). Paired with per-turn
    # dedup in synthesis_passages so sibling chunks don't crowd out diverse dated turns.
    recall_temporal_chunks: bool = False
    recall_max_chunks_per_turn: int = 2

    # v8: capture past dated events/activities ("planted tomatoes", "visited museum X")
    # as activity_event statements — the primitive temporal-reasoning questions need.
    # Off until A/B-validated (it's an ingest change → re-ingest required).
    ingest_events: bool = False

    # v6: ingest-side chunking of long messages — store extra finer-grained episode rows
    # (in addition to the full turn) so a specific span in a long list/table/recipe gets
    # its own embedding and can rank into retrieval. A/B: +4 on single-session-assistant
    # (incl. the shift-rotation retrieval-loss target), and gated OUT of temporal/aggregate
    # retrieval so it can't crowd out whole dated turns. Default ON. Cost ~+$0.02/example
    # embeddings. Disable with INGEST_CHUNKING=0.
    ingest_chunking: bool = True
    chunk_min_chars: int = 900              # only split messages longer than this
    chunk_size: int = 700
    chunk_overlap: int = 150

    # candidate pool sizes
    dense_k: int = 40
    sparse_k: int = 40
    graph_k: int = 20
    graph_hops: int = 2

    # DB connection pool. Small for Neon free tier; raise for a local Docker Postgres.
    db_pool_size: int = 10
    db_max_overflow: int = 5

    port: int = 8080
    llm_timeout_s: float = 120.0
    # Retry on rate limits / transient errors (429/500/502/503/504) with exp backoff.
    llm_retry_attempts: int = 5
    llm_retry_initial_delay: float = 1.0
    llm_retry_max_delay: float = 60.0

    @property
    def llm_enabled(self) -> bool:
        return bool(self.google_api_key)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings(
        database_url=_normalize_db_url(os.getenv("DATABASE_URL")),
        google_api_key=(os.getenv("GOOGLE_API_KEY") or None),
        extraction_model=os.getenv("GEMINI_EXTRACTION_MODEL", "gemini-2.5-flash"),
        rerank_model=os.getenv("GEMINI_RERANK_MODEL", "gemini-2.5-pro"),
        embedding_model=os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001"),
        embed_dim=_get_int("EMBED_DIM", 1024),
        auth_token=(os.getenv("MEMORY_AUTH_TOKEN") or None),
        rrf_k=_get_int("RRF_K", 60),
        recency_lambda=_get_float("RECENCY_LAMBDA", 0.01),
        stance_decay_lambda=_get_float("STANCE_DECAY_LAMBDA", 0.02),
        provenance_weights=dict(DEFAULT_PROVENANCE_WEIGHTS),
        default_max_tokens=_get_int("DEFAULT_MAX_TOKENS", 1024),
        max_content_chars=_get_int("MAX_CONTENT_CHARS", 16_000),
        recall_llm_rerank=_get_bool("RECALL_LLM_RERANK", False),
        recall_asof_anchor=_get_bool("RECALL_ASOF_ANCHOR", False),
        recall_full_assistant_turn=_get_bool("RECALL_FULL_ASSISTANT_TURN", True),
        recall_aggregation=_get_bool("RECALL_AGGREGATION", True),
        recall_synthesis=_get_bool("RECALL_SYNTHESIS", True),
        recall_synth_passages=_get_int("RECALL_SYNTH_PASSAGES", 6),
        recall_temporal_asof=_get_bool("RECALL_TEMPORAL_ASOF", False),
        recall_multi_query=_get_bool("RECALL_MULTI_QUERY", False),
        recall_multi_query_n=_get_int("RECALL_MULTI_QUERY_N", 5),
        recall_temporal_chunks=_get_bool("RECALL_TEMPORAL_CHUNKS", False),
        recall_max_chunks_per_turn=_get_int("RECALL_MAX_CHUNKS_PER_TURN", 2),
        ingest_events=_get_bool("INGEST_EVENTS", False),
        ingest_chunking=_get_bool("INGEST_CHUNKING", True),
        chunk_min_chars=_get_int("CHUNK_MIN_CHARS", 900),
        chunk_size=_get_int("CHUNK_SIZE", 700),
        chunk_overlap=_get_int("CHUNK_OVERLAP", 150),
        dense_k=_get_int("DENSE_K", 40),
        sparse_k=_get_int("SPARSE_K", 40),
        graph_k=_get_int("GRAPH_K", 20),
        graph_hops=_get_int("GRAPH_HOPS", 2),
        db_pool_size=_get_int("DB_POOL_SIZE", 10),
        db_max_overflow=_get_int("DB_MAX_OVERFLOW", 5),
        port=_get_int("PORT", 8080),
        llm_timeout_s=_get_float("LLM_TIMEOUT_S", 120.0),
        llm_retry_attempts=_get_int("LLM_RETRY_ATTEMPTS", 5),
        llm_retry_initial_delay=_get_float("LLM_RETRY_INITIAL_DELAY", 1.0),
        llm_retry_max_delay=_get_float("LLM_RETRY_MAX_DELAY", 60.0),
    )
