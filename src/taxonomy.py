"""Two-tier taxonomy and the cardinality → topic_key → evolution-mode mapping.

The central design bet (README §3): a relation's *cardinality* determines how its
`topic_key` is built, and the key granularity *automatically* implies the evolution
behaviour — single→supersession, multi→coexist, per_topic→opinion arc, event→bounded.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# stype ∈ {fact, preference, opinion, event}  (Memory.type contract literal)
# cardinality ∈ {single, multi, per_topic, event}

STYPES = {"fact", "preference", "opinion", "event"}
CARDINALITIES = {"single", "multi", "per_topic", "event"}


@dataclass(frozen=True)
class RelationSpec:
    stype: str
    cardinality: str


# Closed enum of canonical relations (ConceptNet-style discipline). Raw LLM
# predicates are canonicalized into these; anything else falls back to `other`.
RELATIONS: dict[str, RelationSpec] = {
    # single — one active slot, new value supersedes the old
    "employment": RelationSpec("fact", "single"),
    "job_title": RelationSpec("fact", "single"),
    "residence": RelationSpec("fact", "single"),
    "origin": RelationSpec("fact", "single"),
    "relationship_status": RelationSpec("fact", "single"),
    "diet": RelationSpec("preference", "single"),
    "communication_pref": RelationSpec("preference", "single"),
    "name": RelationSpec("fact", "single"),
    "age": RelationSpec("fact", "single"),
    # multi — several values coexist, keyed by object
    "ownership_pet": RelationSpec("fact", "multi"),
    "ownership_item": RelationSpec("fact", "multi"),
    "family_relation": RelationSpec("fact", "multi"),
    "skill": RelationSpec("fact", "multi"),
    "language": RelationSpec("fact", "multi"),
    "allergy": RelationSpec("fact", "multi"),
    "hobby": RelationSpec("fact", "multi"),
    "goal": RelationSpec("fact", "multi"),
    "project": RelationSpec("fact", "multi"),
    # per_topic — opinions accumulate as a stance arc, never superseded
    "opinion_on": RelationSpec("opinion", "per_topic"),
    "preference_for": RelationSpec("preference", "per_topic"),
    # event — time-bounded, self-expires by valid_to
    "event_scheduled": RelationSpec("event", "event"),
    # activity_event — a PAST dated thing the user did/experienced ("planted tomatoes",
    # "visited the Science Museum", "received a chandelier from my aunt"). Coexist, keyed
    # by object+date so each is a distinct timeline point; never superseded/expired.
    # This is the primitive temporal-reasoning questions need (v8).
    "activity_event": RelationSpec("event", "event"),
    # escape hatch — coexist, keyed by object so distinct facts don't clobber
    "other": RelationSpec("fact", "multi"),
}

# stype the model may emit but that isn't relation-implied → keep the model's stype
# only for the `other` fallback; otherwise the taxonomy is authoritative.


def resolve(relation: str | None, llm_stype: str | None) -> RelationSpec:
    """Return the authoritative (stype, cardinality) for a canonical relation.

    For known relations the taxonomy wins. For `other`/unknown, honour the LLM's
    stype if valid, defaulting to fact/multi.
    """
    rel = (relation or "other").strip().lower()
    spec = RELATIONS.get(rel)
    if spec is not None:
        return spec
    stype = llm_stype if llm_stype in STYPES else "fact"
    return RelationSpec(stype, "multi")


def canonical_relation(relation: str | None) -> str:
    rel = (relation or "other").strip().lower()
    return rel if rel in RELATIONS else "other"


def normalize_object(value: str | None) -> str:
    """Normalize an object/topic for use inside a topic_key (lowercase, collapse
    whitespace, drop surrounding punctuation)."""
    if not value:
        return ""
    s = value.strip().lower()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"[^\w\s:-]", "", s)
    return s.strip()


def derive_topic_key(user_id: str, relation: str, object_value: str | None) -> str:
    """Build the topic_key whose granularity drives the evolution mode (README §3)."""
    rel = canonical_relation(relation)
    spec = RELATIONS.get(rel, RelationSpec("fact", "multi"))
    if spec.cardinality == "single":
        return f"{user_id}:{rel}"
    obj = normalize_object(object_value) or "unknown"
    return f"{user_id}:{rel}:{obj}"
