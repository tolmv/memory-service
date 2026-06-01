"""Fact evolution: contradiction → supersession; old preserved, new returned."""

from __future__ import annotations

from tests.conftest import unique_user


async def _ingest(client, uid, session_id, content, ts):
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


async def test_employment_supersession(client):
    uid = unique_user("evo")
    try:
        await _ingest(client, uid, "evo-s1", "I work at Stripe as an engineer.", "2024-01-10T09:00:00Z")
        await _ingest(client, uid, "evo-s3", "I just started a new job at Notion as a PM.", "2024-03-15T09:00:00Z")

        # Contract §4: /recall returns the CURRENT fact (Notion), not the stale one.
        r = await client.post(
            "/recall",
            json={"query": "Where does the user work now?", "session_id": "evo-q", "user_id": uid, "max_tokens": 512},
        )
        assert r.status_code == 200
        ctx = r.json()["context"]
        assert "Notion" in ctx, ctx

        # Contract §4: history is preserved and inspectable, and the new employment is
        # the active one while the old employment is superseded (not deleted).
        r = await client.get(f"/users/{uid}/memories")
        assert r.status_code == 200
        mems = r.json()["memories"]
        # Both employers are retained (history not deleted).
        assert any("Notion" in (m["value"] or "") for m in mems)
        assert any("Stripe" in (m["value"] or "") for m in mems)

        employment = [m for m in mems if m["key"].endswith(":employment")]
        active_emp = [m for m in employment if m["active"]]
        inactive_emp = [m for m in employment if not m["active"]]
        # Exactly one current employer, and it is Notion; the prior one is superseded.
        assert len(active_emp) == 1, employment
        assert "Notion" in (active_emp[0]["value"] or "")
        assert inactive_emp, employment
        assert "Stripe" in (inactive_emp[0]["value"] or "")
        # The active fact records the supersession chain.
        assert active_emp[0].get("supersedes"), active_emp[0]
    finally:
        await client.delete(f"/users/{uid}")
