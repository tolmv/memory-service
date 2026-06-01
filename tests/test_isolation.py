"""Concurrent-session / cross-user scoping: different users must not bleed."""

from __future__ import annotations

from tests.conftest import unique_user


async def _ingest(client, uid, session_id, content, ts="2024-02-01T10:00:00Z"):
    r = await client.post(
        "/turns",
        json={
            "session_id": session_id,
            "user_id": uid,
            "messages": [{"role": "user", "content": content}],
            "timestamp": ts,
            "metadata": {},
        },
    )
    assert r.status_code == 201


async def test_users_do_not_bleed(client):
    a = unique_user("iso-a")
    b = unique_user("iso-b")
    try:
        await _ingest(client, a, "iso-a-s", "I work at Acme Corporation as a clown.")
        await _ingest(client, b, "iso-b-s", "I work at Globex as a chef.")

        ra = await client.post(
            "/recall",
            json={"query": "Where does the user work?", "session_id": "iso-a-q", "user_id": a, "max_tokens": 512},
        )
        assert ra.status_code == 200
        ctx_a = ra.json()["context"]
        assert "Globex" not in ctx_a

        rb = await client.post(
            "/recall",
            json={"query": "Where does the user work?", "session_id": "iso-b-q", "user_id": b, "max_tokens": 512},
        )
        assert rb.status_code == 200
        assert "Acme" not in rb.json()["context"]
    finally:
        await client.delete(f"/users/{a}")
        await client.delete(f"/users/{b}")
