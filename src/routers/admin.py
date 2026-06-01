"""Cleanup + observability endpoints.

DELETE /sessions/{session_id} — delete all data for a session.
DELETE /users/{user_id}      — delete all data for a user.
GET    /admin/usage          — cumulative LLM token usage + cost estimate.
POST   /admin/usage/reset    — zero the usage counters (call before a benchmark run).
"""

from fastapi import APIRouter, Depends, status

from src import db, store, usage
from src.auth import require_auth

router = APIRouter(tags=["admin"])


@router.get("/admin/usage", dependencies=[Depends(require_auth)])
async def get_usage() -> dict:
    snap = usage.snapshot()
    return usage.estimate_cost(snap)


@router.post("/admin/usage/reset", dependencies=[Depends(require_auth)])
async def reset_usage() -> dict:
    usage.reset()
    return {"status": "reset"}


@router.delete(
    "/sessions/{session_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_auth)],
)
async def delete_session(session_id: str) -> None:
    async with db.session() as sess:
        async with sess.begin():
            await store.delete_session(sess, session_id)


@router.delete(
    "/users/{user_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_auth)],
)
async def delete_user(user_id: str) -> None:
    async with db.session() as sess:
        async with sess.begin():
            await store.delete_user(sess, user_id)
