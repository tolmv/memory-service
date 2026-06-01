"""Small shared helpers: time parsing, user scoping, text truncation."""

from __future__ import annotations

import re
from datetime import datetime, timezone

_BENCHMARK_TS = re.compile(
    r"^\s*(\d{4})/(\d{1,2})/(\d{1,2})\s*(?:\([^)]*\))?\s*(?:(\d{1,2}):(\d{2}))?"
)


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def parse_timestamp(value: str | None, *, default: datetime | None = None) -> datetime:
    """Parse an ISO-8601 timestamp or the LongMemEval format `YYYY/MM/DD (Day) HH:MM`.

    Always returns a timezone-aware UTC datetime. Falls back to `default` (or now)
    when the input is missing or unparseable — never raises.
    """
    fallback = default or now_utc()
    if not value:
        return fallback

    text = value.strip()

    # ISO-8601 (tolerate trailing Z).
    iso = text.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(iso)
        return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        pass

    m = _BENCHMARK_TS.match(text)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        h = int(m.group(4)) if m.group(4) else 0       # time optional (date-only ok)
        mi = int(m.group(5)) if m.group(5) else 0
        try:
            return datetime(y, mo, d, h, mi, tzinfo=timezone.utc)
        except ValueError:
            return fallback

    return fallback


def to_iso(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()


def effective_user_id(user_id: str | None, session_id: str | None) -> str:
    """Memory is scoped per user. When no user_id is given, fall back to a
    session-scoped pseudo-user so anonymous turns don't bleed across sessions."""
    if user_id:
        return user_id
    return f"anon:{session_id or 'unknown'}"


def truncate(text: str, max_chars: int) -> str:
    if text is None:
        return ""
    if len(text) <= max_chars:
        return text
    return text[:max_chars]


_ASOF_PREFIX = re.compile(
    r"^\s*\[\s*(?:current\s+date|today|as[\s_-]?of)\s*[:=]\s*([^\]]+?)\s*\]\s*",
    re.IGNORECASE,
)


def split_asof_prefix(query: str) -> tuple[str, str | None]:
    """Extract a leading reference-date tag from a recall query.

    A caller (e.g. an agent that knows the current date) may prefix a recall query with
    `[Current date: 2023/05/05 ...]` so relative-time questions ("two weeks ago") can be
    resolved. Returns (query_without_prefix, as_of_iso_or_None). The contract's
    RecallRequest shape is unchanged — this rides in the query string and is stripped
    before retrieval so it never pollutes the embedding / lexical match.
    """
    if not query:
        return query, None
    m = _ASOF_PREFIX.match(query)
    if not m:
        return query, None
    rest = query[m.end():]
    dt = parse_timestamp(m.group(1))
    return rest, to_iso(dt)


def chunk_text(text: str, *, min_chars: int, size: int, overlap: int) -> list[str]:
    """Split a long message into overlapping chunks for finer-grained retrieval (v6).

    Only messages longer than `min_chars` are split; shorter ones retrieve fine whole
    and return []. Splits prefer line then sentence boundaries so a generated list/table
    row or recipe step stays intact, falling back to a hard cut. Overlap keeps an item
    that straddles a boundary findable from either chunk.
    """
    text = (text or "").strip()
    if len(text) <= min_chars:
        return []
    size = max(size, 1)
    overlap = max(0, min(overlap, size // 2))
    chunks: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + size, n)
        if end < n:
            # prefer a boundary within the last ~third of the window
            window_lo = start + (size * 2) // 3
            cut = -1
            for sep in ("\n", ". ", "; ", ", ", " "):
                idx = text.rfind(sep, window_lo, end)
                if idx != -1:
                    cut = idx + len(sep)
                    break
            if cut != -1:
                end = cut
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return chunks
