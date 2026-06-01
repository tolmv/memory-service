"""POST /recall — return formatted context for the next agent turn (primary signal)."""

from fastapi import APIRouter, Depends

from src import db
from src.assembly import assemble_context
from src.auth import require_auth
from src.config import get_settings
from src.llm import get_llm
from src.retrieval import retrieve, route, should_synthesize, synthesis_passages
from src.schemas import RecallRequest, RecallResponse
from src.util import effective_user_id, split_asof_prefix

router = APIRouter(tags=["recall"])


def _wants_multi_query(query: str) -> bool:
    """Gate v9 multi-query to the question shapes that need event recall (temporal /
    aggregate). Direct single-fact recall is left on the cheap single-query path."""
    p = route(query)
    return p.is_temporal or p.is_aggregate


@router.post(
    "/recall",
    response_model=RecallResponse,
    dependencies=[Depends(require_auth)],
)
async def recall(payload: RecallRequest) -> RecallResponse:
    settings = get_settings()
    user_id = effective_user_id(payload.user_id, payload.session_id)
    max_tokens = payload.max_tokens or settings.default_max_tokens

    raw_query = (payload.query or "").strip()
    # v7: an optional leading "[Current date: …]" tag carries the question's reference
    # date for relative-time temporal questions; strip it before retrieval so it never
    # pollutes the embedding / lexical match.
    query, as_of = split_asof_prefix(raw_query)
    query = query.strip()
    if not settings.recall_temporal_asof:
        as_of = None
    if not query:
        return RecallResponse(context="", citations=[])

    llm = get_llm()
    query_vec = await llm.embed_one(query, task_type="RETRIEVAL_QUERY")

    # v9: multi-query retrieval — decompose temporal/aggregate questions into focused
    # sub-queries and embed them, so specific events a single compound embedding misses
    # still reach the candidate pool. Profile is recomputed cheaply here for the gate.
    extra_queries: list = []
    if settings.recall_multi_query and _wants_multi_query(query):
        subs = await llm.decompose_query(query, n=settings.recall_multi_query_n)
        if subs:
            sub_vecs = await llm.embed(subs, task_type="RETRIEVAL_QUERY")
            extra_queries = list(zip(subs, sub_vecs))

    async with db.session() as session:
        result = await retrieve(
            session, user_id=user_id, query=query, query_vec=query_vec, limit=30,
            extra_queries=extra_queries,
        )

    # v5: grounded recall-time synthesis (gated to non-trivial question shapes).
    # v7: pass the reference date so the synthesizer can do relative-time arithmetic.
    # v9: temporal/aggregate questions need MORE passages — the load-bearing event often
    # sits past index 6 (buried under the dated-fact timeline); multi-query adds even more
    # distinct events. Raise the budget so the event reaches the synthesizer's window.
    synthesized = None
    if settings.recall_synthesis and should_synthesize(result):
        n_pass = settings.recall_synth_passages
        if result.is_temporal or result.is_aggregate:
            n_pass = max(n_pass, 14)
        if extra_queries:
            n_pass = max(n_pass, 16)
        passages = synthesis_passages(result, n_pass, settings.recall_max_chunks_per_turn)
        if passages:
            synthesized = await llm.synthesize(query, passages, as_of=as_of)

    context, citations = assemble_context(result, max_tokens, query=query, synthesized=synthesized)
    return RecallResponse(context=context, citations=citations)
