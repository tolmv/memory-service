"""Recall-quality fixture (TASK §7): ingest scripted convos, probe /recall, report
'X of Y expected facts appeared in context'. This is the iteration loop."""

from __future__ import annotations

import json
from pathlib import Path

_FIXTURES = Path(__file__).resolve().parent.parent / "fixtures" / "recall_fixtures.json"
_THRESHOLD = 0.6


async def _ingest_scenario(client, scenario):
    for turn in scenario["turns"]:
        r = await client.post(
            "/turns",
            json={
                "session_id": turn["session_id"],
                "user_id": scenario["user_id"],
                "messages": turn["messages"],
                "timestamp": turn["timestamp"],
                "metadata": {},
            },
        )
        assert r.status_code == 201, r.text


async def test_recall_quality(client):
    data = json.loads(_FIXTURES.read_text(encoding="utf-8"))
    scenarios = data["scenarios"]

    total_expected = 0
    total_found = 0
    forbidden_violations = []
    per_scenario = []

    try:
        for sc in scenarios:
            await client.delete(f"/users/{sc['user_id']}")  # clean slate (Neon persists)
            await _ingest_scenario(client, sc)
            sc_expected = sc_found = 0
            for probe in sc["probes"]:
                r = await client.post(
                    "/recall",
                    json={
                        "query": probe["query"],
                        "session_id": f"probe-{sc['name']}",
                        "user_id": sc["user_id"],
                        "max_tokens": 1024,
                    },
                )
                assert r.status_code == 200
                ctx = r.json()["context"].lower()
                for fact in probe.get("expected_facts", []):
                    sc_expected += 1
                    if fact.lower() in ctx:
                        sc_found += 1
                for bad in probe.get("forbidden", []):
                    if bad.lower() in ctx:
                        forbidden_violations.append((sc["name"], bad))
            total_expected += sc_expected
            total_found += sc_found
            per_scenario.append((sc["name"], sc_found, sc_expected))
    finally:
        for sc in scenarios:
            await client.delete(f"/users/{sc['user_id']}")

    print("\n=== Recall quality ===")
    for name, found, exp in per_scenario:
        print(f"  {name}: {found}/{exp}")
    ratio = (total_found / total_expected) if total_expected else 1.0
    print(f"  TOTAL: {total_found}/{total_expected} = {ratio:.2f}")
    if forbidden_violations:
        print(f"  forbidden hits: {forbidden_violations}")

    assert not forbidden_violations, f"hallucinated forbidden terms: {forbidden_violations}"
    assert ratio >= _THRESHOLD, f"recall quality {ratio:.2f} < {_THRESHOLD}"
