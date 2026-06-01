"""Turn → typed statements: build the prompt, call the LLM, normalize the output.

Pure of DB access — entity resolution, embedding, evolution and persistence happen
later in src/services/ingest.py. Here we canonicalize relations, apply taxonomy
(stype/cardinality), fill provenance-based confidence defaults, and derive topic_key.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime

from src.config import DEFAULT_PROVENANCE_CONFIDENCE
from src.llm import get_llm
from src.models import StatementOut
from src.prompts import build_extraction_user_prompt
from src.schemas import Message
from src.taxonomy import canonical_relation, derive_topic_key, normalize_object, resolve
from src.util import parse_timestamp, to_iso

logger = logging.getLogger(__name__)

_VALID_PROVENANCE = set(DEFAULT_PROVENANCE_CONFIDENCE)


@dataclass
class ExtractedStatement:
    fact_text: str
    stype: str
    canonical_relation: str
    cardinality: str
    predicate_raw: str | None
    subject_name: str
    object_name: str | None      # set when object is a graph entity
    object_literal: str | None   # set when object is a literal value
    stance: float | None
    confidence: float
    provenance: str
    valid_from: datetime
    correction: bool
    topic_key: str


def format_messages(messages: list[Message]) -> str:
    lines = []
    for m in messages:
        who = m.role if not m.name else f"{m.role}:{m.name}"
        lines.append(f"{who}: {m.content}")
    return "\n".join(lines)


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _normalize(s: StatementOut, ref_time: datetime, effective_user: str) -> ExtractedStatement | None:
    fact_text = (s.fact_text or "").strip()
    rel = canonical_relation(s.relation)
    spec = resolve(s.relation, s.stype)

    obj = (s.object or "").strip() or None
    if not fact_text and not obj:
        return None

    if not fact_text:
        fact_text = f"{rel}: {obj}"

    provenance = s.provenance if s.provenance in _VALID_PROVENANCE else "explicit_user"
    confidence = (
        _clamp(float(s.confidence), 0.0, 1.0)
        if s.confidence is not None
        else DEFAULT_PROVENANCE_CONFIDENCE[provenance]
    )

    stance = None
    if spec.stype == "opinion" and s.stance is not None:
        stance = _clamp(float(s.stance), -1.0, 1.0)

    is_entity = s.object_kind == "entity" and bool(obj)
    object_name = obj if is_entity else None
    object_literal = None if is_entity else obj

    return ExtractedStatement(
        fact_text=fact_text,
        stype=spec.stype,
        canonical_relation=rel,
        cardinality=spec.cardinality,
        predicate_raw=(s.predicate_raw or None),
        subject_name=(s.subject or "user").strip() or "user",
        object_name=object_name,
        object_literal=object_literal,
        stance=stance,
        confidence=confidence,
        provenance=provenance,
        valid_from=parse_timestamp(s.valid_from, default=ref_time),
        correction=bool(s.correction),
        topic_key=derive_topic_key(effective_user, rel, obj),
    )


async def extract_statements(
    *,
    current_turn_text: str,
    window_text: str,
    ref_time: datetime,
    effective_user: str,
) -> list[ExtractedStatement]:
    prompt = build_extraction_user_prompt(current_turn_text, window_text, to_iso(ref_time) or "")
    raw: list[StatementOut] = await get_llm().extract(prompt)
    out: list[ExtractedStatement] = []
    for s in raw:
        try:
            norm = _normalize(s, ref_time, effective_user)
        except Exception:
            logger.exception("Failed to normalize a statement; skipping")
            norm = None
        if norm is not None:
            out.append(norm)
    return out
