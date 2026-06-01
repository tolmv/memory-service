"""Resilience: malformed input → 4xx, not a crash; unicode is handled."""

from __future__ import annotations

from tests.conftest import unique_user


async def test_missing_fields(client):
    r = await client.post("/turns", json={"session_id": "x"})
    assert r.status_code == 422


async def test_empty_messages(client):
    r = await client.post(
        "/turns",
        json={"session_id": "x", "user_id": "u", "messages": [], "timestamp": "2024-01-01T00:00:00Z"},
    )
    assert r.status_code == 422


async def test_bad_role(client):
    r = await client.post(
        "/turns",
        json={
            "session_id": "x",
            "user_id": "u",
            "messages": [{"role": "wizard", "content": "hi"}],
            "timestamp": "2024-01-01T00:00:00Z",
        },
    )
    assert r.status_code == 422


async def test_unicode_ok(client):
    uid = unique_user("uni")
    try:
        r = await client.post(
            "/turns",
            json={
                "session_id": "uni-s",
                "user_id": uid,
                "messages": [{"role": "user", "content": "Меня зовут Иван 🐶, живу в Берлине. 日本語も少し。"}],
                "timestamp": "2024-01-01T00:00:00Z",
                "metadata": {},
            },
        )
        assert r.status_code == 201
        r = await client.get(f"/users/{uid}/memories")
        assert r.status_code == 200
    finally:
        await client.delete(f"/users/{uid}")
