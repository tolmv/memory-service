"""Context assembly under a token budget (README §6).

Priority bands: complete sets (for count/chronology questions) → stable identity
facts → query-relevant facts → current opinions → recent episodes. Greedy fill
within `max_tokens`; high-value facts go to the head, raw recent context to the tail
(Lost-in-the-Middle).

Deliberate stance (LongMemEval philosophy): recall surfaces EXTRACTED memory, not raw
conversation. Raw episode snippets are a small, capped fallback — never a session dump.
We do not lean on a huge model context window to "remember everything"; the whole point
is selective retrieval of distilled facts.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timezone

from src.config import get_settings
from src.retrieval import RetrievalResult
from src.schemas import Citation
from src.util import to_iso, truncate

logger = logging.getLogger(__name__)

# Raw episodes are a fallback, not the payload: cap their count and the share of the
# token budget they may consume, so extracted facts always dominate the context.
# When there are NO extracted statements (e.g. the answer lives in an assistant turn
# the extractor doesn't model), we relax these so one full answer snippet can fit.
_MAX_EPISODE_LINES = 3
_EPISODE_SNIPPET_CHARS = 500
_EPISODE_BUDGET_FRACTION = 0.30
_EPISODE_LINES_NO_FACTS = 6
_EPISODE_FRACTION_NO_FACTS = 0.85
_GROUP_MEMBER_CAP = 15  # most members rendered per relation group

# v4 lever B: when the answer lives in an assistant turn (no statements), render the
# matched turn(s) in full instead of a 500-char snippet, so a deep item survives.
_FULL_TURN_CHARS = 3500
_FULL_TURN_LINES = 2
# v4 lever C: aggregate/temporal questions need broad raw coverage so every addend /
# event is present for the judge to count/sum/order.
_EPISODE_LINES_AGG = 8
_EPISODE_FRACTION_AGG = 0.6
_EPISODE_SNIPPET_AGG = 700

_MIN_DT = datetime(1970, 1, 1, tzinfo=timezone.utc)

_SECTIONS = [
    ("answer", "## Direct answer"),
    ("asof", "## Reference time"),
    ("sets", "## Complete record (all matching items)"),
    ("facts", "## Known facts about this user"),
    ("views", "## Current views (with trajectory)"),
    ("recent", "## Relevant from recent conversations"),
]
_HEADERS = dict(_SECTIONS)


def _latest_date(result: RetrievalResult):
    """Newest timestamp seen across facts/episodes — proxy for 'now' so the judge can
    resolve relative phrasing ('how many weeks ago', 'last Saturday')."""
    best = None
    for f in result.facts:
        vf = f.row.get("valid_from")
        if vf and (best is None or vf > best):
            best = vf
    for e in result.episodes:
        rt = e.row.get("ref_time")
        if rt and (best is None or rt > best):
            best = rt
    return best

_enc = None
_enc_tried = False


def _count_tokens(text: str) -> int:
    global _enc, _enc_tried
    if not _enc_tried:
        _enc_tried = True
        try:
            import tiktoken

            _enc = tiktoken.get_encoding("cl100k_base")
        except Exception:
            _enc = None
            logger.warning("tiktoken unavailable; using char/4 token estimate")
    if _enc is not None:
        try:
            return len(_enc.encode(text))
        except Exception:
            pass
    return max(1, len(text) // 4)


def _cite(turn_id, score: float, snippet: str) -> Citation | None:
    if not turn_id:
        return None
    return Citation(turn_id=str(turn_id), score=round(float(score), 4), snippet=truncate(snippet, 160))


def _fact_date_note(row) -> str:
    """Render a fact's date so temporal questions (intervals/ordering/'how long')
    have the anchor they need. Superseded facts read '(updated …)'; others '(…)'."""
    vf = row.get("valid_from")
    if not vf:
        return ""
    d = to_iso(vf)
    if not d:
        return ""
    if row.get("supersedes") is not None:
        return f" (updated {d[:10]})"
    return f" ({d[:10]})"


def _episode_snippet(content: str, query: str | None, max_chars: int) -> str:
    """Return a snippet of an episode. Default to the head (where short answers and
    list openers live); only re-center on the EARLIEST query-term hit when that hit is
    deeper than the head window, so a detail buried deep in a long (often
    assistant-generated) turn isn't lost — without dropping a top-of-turn answer.
    (v3 regression: centering on the first hit cut off answers near offset 0.)"""
    content = content or ""
    if len(content) <= max_chars:
        return content
    if query:
        low = content.lower()
        terms = {t for t in re.findall(r"[a-z0-9]{4,}", query.lower())}
        positions = [p for p in (low.find(t) for t in terms) if p != -1]
        if positions:
            pos = min(positions)
            # Head already covers hits within the first window — keep the head so a
            # top-of-turn answer survives; only shift the window when the hit is deep.
            start = 0 if pos < max_chars else max(0, pos - max_chars // 4)
            snippet = content[start : start + max_chars]
            return ("…" + snippet) if start > 0 else snippet
    return truncate(content, max_chars)


def assemble_context(
    result: RetrievalResult,
    max_tokens: int,
    query: str | None = None,
    synthesized: str | None = None,
) -> tuple[str, list[Citation]]:
    settings = get_settings()
    items: list[tuple[str, str, Citation | None]] = []

    # v5: grounded synthesized answer goes at the very head — it's the distilled
    # answer to the question, so it must be the first thing the next turn sees.
    if synthesized and synthesized.strip():
        for ln in synthesized.strip().splitlines():
            ln = ln.strip()
            if ln:
                items.append(("answer", ln if ln.startswith(("-", "•")) else f"- {ln}", None))

    # Lever A (recall_asof_anchor): state the reference "now" so relative-time temporal
    # questions ("how many weeks ago", "last Saturday") have an anchor to compute from.
    if settings.recall_asof_anchor and (result.is_temporal or result.is_aggregate):
        latest = _latest_date(result)
        d = to_iso(latest)
        if d:
            items.append(("asof", f"- Today's date for reference: {d[:10]}", None))

    # Band 0: complete sets (count / sum / chronology). Highest priority because the
    # set IS the answer for aggregate/temporal-enumeration questions.
    group_ids: set = set()
    for g in result.groups:
        members = sorted(g.members, key=lambda m: (m.get("valid_from") or _MIN_DT))
        items.append(("sets", f"- {g.label}: {g.count} on record", None))
        for m in members[:_GROUP_MEMBER_CAP]:
            if m.get("id") is not None:
                group_ids.add(m["id"])
            note = _fact_date_note(m)
            items.append(
                ("sets", f"  • {m['fact_text']}{note}", _cite(m.get("src_turn"), 1.0, m.get("fact_text", "")))
            )

    # Band 1+2: identity facts first (or chronological for temporal questions), then
    # the rest. Skip any fact already shown in a complete-set group.
    facts = [f for f in result.facts if f.row.get("id") not in group_ids]
    if result.is_temporal:
        ordered_facts = sorted(facts, key=lambda c: (c.row.get("valid_from") or _MIN_DT))
    else:
        ordered_facts = sorted(
            facts, key=lambda c: (c.row.get("cardinality") != "single", -c.score)
        )
    for f in ordered_facts:
        row = f.row
        note = _fact_date_note(row)
        items.append(("facts", f"- {row['fact_text']}{note}", _cite(row.get("src_turn"), f.score, row["fact_text"])))

    # Band 3: current opinion stances with trajectory.
    for o in result.opinions:
        items.append(("views", f"- {o.text}", None))

    # Band 4 (tail): recent episodic context — a CAPPED fallback, not a session dump.
    # Caps adapt to the question shape:
    #   • no statements (answer in an assistant turn) → relax so a full answer fits;
    #     lever B renders the matched turn(s) IN FULL (deep list items survive).
    #   • aggregate/temporal (lever C) → broader coverage so every addend/event is
    #     present for the judge to count/sum/order.
    #   • otherwise → thin fallback so extracted facts dominate.
    budget = max(64, int(max_tokens))
    has_statements = bool(result.facts) or bool(result.groups)
    is_agg = result.is_aggregate or result.is_temporal
    if not has_statements:
        if settings.recall_full_assistant_turn:
            ep_fraction, ep_max_lines, snippet_chars = 0.95, _FULL_TURN_LINES, _FULL_TURN_CHARS
        else:
            ep_fraction, ep_max_lines, snippet_chars = (
                _EPISODE_FRACTION_NO_FACTS, _EPISODE_LINES_NO_FACTS, _EPISODE_SNIPPET_CHARS,
            )
    elif settings.recall_aggregation and is_agg:
        ep_fraction, ep_max_lines, snippet_chars = (
            _EPISODE_FRACTION_AGG, _EPISODE_LINES_AGG, _EPISODE_SNIPPET_AGG,
        )
    else:
        ep_fraction, ep_max_lines, snippet_chars = (
            _EPISODE_BUDGET_FRACTION, _MAX_EPISODE_LINES, _EPISODE_SNIPPET_CHARS,
        )
    episode_budget = int(budget * ep_fraction)
    episodes_used_tokens = 0
    episode_lines = 0
    for e in result.episodes:
        if episode_lines >= ep_max_lines:
            break
        row = e.row
        d = to_iso(row.get("ref_time"))
        date = d[:10] if d else "?"
        snippet = _episode_snippet(row.get("content", "") or "", query, snippet_chars)
        line = f"- [{date}] {snippet}"
        cost = _count_tokens(line) + 1
        if episodes_used_tokens + cost > episode_budget:
            break
        episodes_used_tokens += cost
        episode_lines += 1
        items.append(("recent", line, _cite(row.get("turn_id"), e.score, snippet)))

    used_sections: set[str] = set()
    chosen: list[tuple[str, str]] = []
    citations: list[Citation] = []
    total = 0

    for section, line, cite in items:
        cost = _count_tokens(line) + 1
        if section not in used_sections:
            cost += _count_tokens(_HEADERS[section]) + 1
        if total + cost > budget:
            continue  # skip; a smaller later item may still fit
        total += cost
        used_sections.add(section)
        chosen.append((section, line))
        if cite is not None:
            citations.append(cite)

    if not chosen:
        return "", []

    out: list[str] = []
    for skey, header in _SECTIONS:
        lines = [ln for s, ln in chosen if s == skey]
        if lines:
            out.append(header)
            out.extend(lines)
            out.append("")
    return "\n".join(out).strip(), citations
