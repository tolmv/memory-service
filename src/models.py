"""Internal models (not the HTTP contract — that lives in src/schemas.py).

`ExtractionResult` is the structured output the extraction LLM is forced to return.
A wrapper object (not a bare list) is used because Gemini structured output is more
reliable with a top-level object.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Provenance = Literal["explicit_user", "tool", "assistant", "implicit_inference"]
ObjectKind = Literal["entity", "literal"]


class StatementOut(BaseModel):
    """One extracted, typed memory."""

    fact_text: str = Field(
        description="Concise standalone statement of the memory, e.g. 'Works at Notion as a PM'."
    )
    stype: Literal["fact", "preference", "opinion", "event"] = Field(
        description="fact | preference | opinion | event"
    )
    relation: str = Field(
        description="Canonical relation from the provided enum; use 'other' if none fits."
    )
    predicate_raw: str | None = Field(
        default=None, description="The raw predicate as phrased in the conversation (audit)."
    )
    subject: str = Field(
        default="user", description="Subject entity; almost always 'user'."
    )
    object: str | None = Field(
        default=None,
        description="Object: an entity name (e.g. 'Notion', 'Biscuit') or a literal value "
        "(e.g. 'vegetarian'); for opinions, the topic (e.g. 'thai food').",
    )
    object_kind: ObjectKind = Field(
        default="literal",
        description="'entity' if the object is a nameable thing/person/place to link in the graph, "
        "else 'literal'.",
    )
    stance: float | None = Field(
        default=None, description="Opinion sentiment in [-1, 1]; only for stype=opinion."
    )
    confidence: float | None = Field(
        default=None, description="0..1 confidence; leave null to use the role-based default."
    )
    provenance: Provenance = Field(
        default="explicit_user",
        description="explicit_user (user said it) | tool | assistant (assistant claimed it) | "
        "implicit_inference (you inferred it).",
    )
    valid_from: str | None = Field(
        default=None,
        description="When the fact became true (ISO-8601). Leave null to default to the turn time.",
    )
    correction: bool = Field(
        default=False,
        description="True if this corrects/retracts an earlier statement ('actually, not X — Y').",
    )


class ExtractionResult(BaseModel):
    statements: list[StatementOut] = Field(default_factory=list)
