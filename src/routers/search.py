"""POST /search — explicit structured search (results array, not prose)."""

from fastapi import APIRouter, Depends

from src import db
from src.auth import require_auth
from src.llm import get_llm
from src.retrieval import retrieve
from src.schemas import SearchRequest, SearchResponse, SearchResult
from src.util import effective_user_id, to_iso

router = APIRouter(tags=["search"])


@router.post(
    "/search",
    response_model=SearchResponse,
    dependencies=[Depends(require_auth)],
)
async def search(payload: SearchRequest) -> SearchResponse:
    query = (payload.query or "").strip()
    limit = max(1, min(payload.limit or 10, 100))
    if not query:
        return SearchResponse(results=[])

    user_id = effective_user_id(payload.user_id, payload.session_id)
    query_vec = await get_llm().embed_one(query, task_type="RETRIEVAL_QUERY")

    async with db.session() as session:
        result = await retrieve(
            session, user_id=user_id, query=query, query_vec=query_vec, limit=max(limit, 30)
        )

    rows: list[tuple[float, SearchResult]] = []
    for f in result.facts:
        r = f.row
        rows.append(
            (
                f.score,
                SearchResult(
                    content=r["fact_text"],
                    score=round(float(f.score), 4),
                    session_id=r.get("src_session") or "",
                    timestamp=to_iso(r.get("valid_from")) or to_iso(r.get("src_time")) or "",
                    metadata={
                        "type": r["stype"],
                        "relation": r["canonical_relation"],
                        "provenance": r["provenance"],
                        "active": bool(r["active"]),
                    },
                ),
            )
        )
    for o in result.opinions:
        rows.append(
            (
                o.score,
                SearchResult(
                    content=o.text,
                    score=round(float(o.score), 4),
                    session_id="",
                    timestamp="",
                    metadata={"type": "opinion", "topic": o.topic, "trend": o.trend},
                ),
            )
        )
    for e in result.episodes:
        r = e.row
        rows.append(
            (
                e.score,
                SearchResult(
                    content=r.get("content") or "",
                    score=round(float(e.score), 4),
                    session_id=r.get("session_id") or "",
                    timestamp=to_iso(r.get("ref_time")) or "",
                    metadata={"type": "episode", "role": r.get("role")},
                ),
            )
        )

    rows.sort(key=lambda t: t[0], reverse=True)
    return SearchResponse(results=[sr for _, sr in rows[:limit]])
