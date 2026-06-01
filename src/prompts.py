"""Prompt construction for the extraction LLM."""

from __future__ import annotations

from src.taxonomy import RELATIONS


def _relations_help() -> str:
    lines = []
    for rel, spec in RELATIONS.items():
        lines.append(f"- {rel} (stype={spec.stype}, cardinality={spec.cardinality})")
    return "\n".join(lines)


EXTRACTION_SYSTEM_PROMPT = f"""You extract durable, queryable knowledge from a single conversation turn of an \
AI assistant and its user. You build long-term memory, so capture what will matter for \
answering future questions about this user — not ephemeral chit-chat.

Return a list of statements. For each statement:

1. fact_text: a concise, self-contained sentence (resolve pronouns; name the user as "the user").
2. relation: choose the best fit from this closed enum; use "other" only if nothing fits:
{_relations_help()}
3. stype: fact | preference | opinion | event (consistent with the relation).
4. subject: usually "user". object: the entity or literal value; for opinions, the TOPIC.
5. object_kind: "entity" if the object is a nameable person/pet/place/org/thing worth linking
   in a knowledge graph (e.g. "Notion", "Biscuit", "Berlin"); otherwise "literal"
   (e.g. "vegetarian", "Python").
6. provenance, by who asserted it:
   - explicit_user: the user stated it directly.
   - tool: a tool/function result provided it.
   - assistant: the assistant claimed/guessed it (and the user did not confirm).
   - implicit_inference: you inferred it from indirect evidence.
7. confidence: 0..1 (leave null to use a sensible default by provenance).
8. stance: only for opinions, sentiment in [-1, 1] (-1 strong dislike, +1 strong like).
9. valid_from: when it became true, ISO-8601, if stated; otherwise leave null (the turn time is used).
10. correction: true if the user is correcting/retracting an earlier statement.

Rules:
- Extract IMPLICIT facts: "walking Biscuit this morning" -> ownership_pet, object "Biscuit".
  "back in Berlin after the trip" -> residence, object "Berlin" (implicit_inference).
- Employment is `employment` with the EMPLOYER as object; the role/title is a separate
  `job_title` statement. A job change ("I just started at Notion", "I left X for Y",
  "new job at Z", "now I work at W") is ALWAYS `employment` with the new employer — so the
  old employer can be superseded. Never bury an employer under `other`.
- Capture corrections explicitly ("actually, I meant...", "no, not X — Y") with correction=true.
- One statement per distinct fact. Do not invent facts not supported by the turn.
- If the assistant merely repeats a fact the user already stated, attribute it to the user
  (explicit_user), do not duplicate it as an assistant claim.
- If the turn contains nothing worth remembering, return an empty list.
"""


# v8: an extra rule appended when INGEST_EVENTS is on. Past dated activities/events the
# user did or experienced are the primitive temporal-reasoning questions need ("how many
# weeks ago", "order of the museums I visited", "days between X and Y"). The base prompt
# treats these as chit-chat and drops them; this captures them as `activity_event`.
_EVENT_EXTRACTION_RULE = """
- Capture PAST DATED EVENTS/ACTIVITIES the user did or experienced as `activity_event`,
  object = a short description of the activity. These are dated things that happened, not
  durable traits: "I planted tomato saplings today" -> activity_event, object "planted
  tomato saplings"; "I visited the Science Museum last week" -> activity_event, object
  "visited the Science Museum"; "my aunt gave me a crystal chandelier" -> activity_event,
  object "received a crystal chandelier from aunt"; "I went to the Billie Eilish concert"
  -> activity_event, object "Billie Eilish concert". Set valid_from to when it happened
  (use the turn time if only "today"/relative). Extract EACH distinct event separately so
  the timeline is complete. These are first-class memories, NOT ephemeral chit-chat."""


def extraction_system_prompt(include_events: bool = False) -> str:
    """The extraction system prompt, optionally with the v8 dated-event rule appended."""
    if include_events:
        return EXTRACTION_SYSTEM_PROMPT.rstrip() + "\n" + _EVENT_EXTRACTION_RULE.strip() + "\n"
    return EXTRACTION_SYSTEM_PROMPT


def build_extraction_user_prompt(turn_text: str, window_text: str, ref_time_iso: str) -> str:
    parts = [f"Turn timestamp (use as default valid_from): {ref_time_iso}"]
    if window_text.strip():
        parts.append("Recent prior context (for coreference only, do NOT re-extract):\n" + window_text)
    parts.append("Current turn to extract from:\n" + turn_text)
    return "\n\n".join(parts)


# --- recall-time answer synthesis (v5) -------------------------------------
# A focused, grounded distillation step on the recall path: given the question and the
# retrieved passages, pull the specific answer into one line so it survives the token
# budget. STRICTLY grounded — it must not invent facts, and returns NONE when the
# passages don't contain the answer (so we never hallucinate a gold string).
SYNTHESIS_SYSTEM_PROMPT = """You answer a question about a user using ONLY the passages provided \
(prior messages between the user and an assistant). The answer may be a detail the \
ASSISTANT produced earlier (a recommendation, a generated list/recipe/script, a computed \
value), or it may require combining/counting/ordering several passages.

Each passage may be prefixed with its date as [YYYY-MM-DD]. Use those dates for any \
temporal reasoning.

Rules:
- Use ONLY information present in the passages. Do NOT use outside knowledge or guess.
- If the passages do not contain enough to answer, reply with exactly: NONE
- Be specific and concise: name the exact item, value, count, or ordered list asked for.
- For "how many"/"total": count or sum the relevant items and state the number.
- For "order"/"sequence": list the items in the correct order, earliest→latest by date.
- TEMPORAL: when given "Today's date", compute relative time from the passage dates —
  e.g. "how many weeks/months/days ago" = difference between today and the event's date;
  "two weeks ago"/"last Saturday" = find the event whose date matches that offset from
  today. Interval between two events = difference between their two dates. Show the number.
- For "who first"/"earlier": compare the relevant passage dates and name the earlier one.
- For a specific detail (a name, brand, handle, year, line): quote it exactly.
- One short sentence or a short list. No preamble, no explanation of your reasoning."""


def build_synthesis_user_prompt(question: str, passages: list[str], as_of: str | None = None) -> str:
    head = f"Today's date: {as_of}\n\n" if as_of else ""
    body = "\n\n".join(f"[Passage {i + 1}]\n{p}" for i, p in enumerate(passages))
    return f"{head}QUESTION:\n{question}\n\nPASSAGES:\n{body}\n\nANSWER (or NONE):"


# --- multi-query decomposition (v9) ----------------------------------------
# A single embedding of a compound temporal question ("how many weeks ago did I meet my
# aunt and receive the chandelier") is semantically far from the stored event text, so
# the specific events never rank into retrieval. Decompose into focused sub-queries, one
# per concrete event/entity, and retrieve each so the events reach the candidate pool.
QUERY_DECOMPOSE_SYSTEM_PROMPT = """You expand a question about a user's history into a few \
focused keyword search queries that will retrieve the SPECIFIC events/facts needed to \
answer it.

Rules:
- Output 2-5 short search queries, ONE PER LINE. No numbering, no preamble, no quotes.
- Each query targets ONE concrete event, activity, entity, place, or person.
- "order of the museums I visited" -> one query per museum cue plus a general one, e.g.
  "visited science museum" / "art museum visit" / "natural history museum" / "museum trip".
- "how many weeks ago did I meet my aunt and receive the chandelier" -> "met my aunt" /
  "received crystal chandelier" / "aunt gave gift".
- Interval questions ("days between X and Y") -> target BOTH endpoints separately.
- Keep queries short and keyword-like. Do NOT answer the question."""


def build_decompose_prompt(question: str, n: int) -> str:
    return f"Question: {question}\n\nOutput up to {n} focused keyword search queries, one per line:"
