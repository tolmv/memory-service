"""GET /users/{user_id}/memories — inspect the structured memory store."""

from fastapi import APIRouter, Depends

from src import db, store
from src.auth import require_auth
from src.schemas import MemoriesResponse, Memory
from src.util import to_iso

router = APIRouter(tags=["memories"])


def _to_memory(r: dict) -> Memory:
    value = r.get("fact_text") or r.get("object_literal") or ""
    updated = r.get("invalidated_at") or r.get("valid_to") or r.get("ingested_at")
    return Memory(
        id=str(r["id"]),
        type=r["stype"],
        key=r["topic_key"],
        value=value,
        confidence=float(r["confidence"] or 0.0),
        source_session=r.get("src_session") or "",
        source_turn=r.get("src_turn") or "",
        created_at=to_iso(r.get("ingested_at")) or "",
        updated_at=to_iso(updated) or "",
        supersedes=str(r["supersedes"]) if r.get("supersedes") is not None else None,
        active=bool(r["active"]),
    )


@router.get(
    "/users/{user_id}/memories",
    response_model=MemoriesResponse,
    dependencies=[Depends(require_auth)],
)
async def get_user_memories(user_id: str) -> MemoriesResponse:
    async with db.session() as session:
        rows = await store.all_statements_for_user(session, user_id)
    return MemoriesResponse(memories=[_to_memory(r) for r in rows])
