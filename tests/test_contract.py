"""Contract roundtrip: write a turn, recall it, verify shapes and status codes."""

from __future__ import annotations

from tests.conftest import unique_user


async def test_health(client):
    r = await client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


async def test_turn_recall_roundtrip(client):
    uid = unique_user("rt")
    try:
        r = await client.post(
            "/turns",
            json={
                "session_id": "rt-s1",
                "user_id": uid,
                "messages": [
                    {"role": "user", "content": "I just moved to Berlin from NYC last month."},
                    {"role": "assistant", "content": "Exciting! How is Berlin treating you?"},
                ],
                "timestamp": "2024-03-15T10:30:00Z",
                "metadata": {},
            },
        )
        assert r.status_code == 201
        assert isinstance(r.json()["id"], str) and r.json()["id"]

        r = await client.post(
            "/recall",
            json={"query": "Where does the user live?", "session_id": "rt-s2", "user_id": uid, "max_tokens": 512},
        )
        assert r.status_code == 200
        body = r.json()
        assert "context" in body and "citations" in body
        assert isinstance(body["citations"], list)
        assert "Berlin" in body["context"]

        r = await client.post("/search", json={"query": "Berlin", "user_id": uid, "limit": 5})
        assert r.status_code == 200
        assert isinstance(r.json()["results"], list)

        r = await client.get(f"/users/{uid}/memories")
        assert r.status_code == 200
        mems = r.json()["memories"]
        assert isinstance(mems, list) and len(mems) >= 1
        m = mems[0]
        for key in ("id", "type", "key", "value", "confidence", "active"):
            assert key in m
    finally:
        r = await client.delete(f"/users/{uid}")
        assert r.status_code == 204


async def test_recall_cold_session(client):
    r = await client.post(
        "/recall",
        json={"query": "anything at all", "session_id": "cold-s", "user_id": unique_user("cold"), "max_tokens": 256},
    )
    assert r.status_code == 200
    assert r.json() == {"context": "", "citations": []}
