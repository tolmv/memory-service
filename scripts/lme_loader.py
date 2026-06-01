"""LongMemEval loader: parse the dataset and turn each example's haystack into
POST /turns payloads (normalizing the non-ISO dates)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.util import parse_timestamp, to_iso


def load_dataset(path: str | Path) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def example_turns(ex: dict, *, max_sessions: int | None = None) -> list[dict[str, Any]]:
    """Build ordered /turns payloads for one example, oldest session first."""
    sessions = ex.get("haystack_sessions") or []
    dates = ex.get("haystack_dates") or []
    sids = ex.get("haystack_session_ids") or []

    indexed = []
    for i, sess in enumerate(sessions):
        date = dates[i] if i < len(dates) else None
        indexed.append((parse_timestamp(date), i, sess, date, sids[i] if i < len(sids) else f"sess-{i}"))
    indexed.sort(key=lambda t: t[0])  # chronological

    turns: list[dict[str, Any]] = []
    for dt, _i, sess, _date, sid in indexed:
        messages = [
            {"role": m["role"], "content": m["content"]}
            for m in sess
            if isinstance(m, dict) and m.get("content")
        ]
        if not messages:
            continue
        turns.append({"session_id": sid, "timestamp": to_iso(dt), "messages": messages})

    if max_sessions is not None:
        turns = turns[-max_sessions:]  # keep the most recent N sessions
    return turns
