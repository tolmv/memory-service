"""SQLAlchemy 2.0 declarative models — the single source of truth for the schema.

One ACID store (Postgres + pgvector): episodes (raw turns), entities (graph nodes),
statements (graph edges + typed memories). Vectors are 1024-dim (gemini-embedding-001
with output_dimensionality=1024). Bitemporal columns: valid_from/valid_to (VALID time),
ingested_at/invalidated_at (TRANSACTION time).
"""

from __future__ import annotations

from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger,
    Boolean,
    Computed,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

EMBED_DIM = 1024


class Base(DeclarativeBase):
    pass


class Episode(Base):
    __tablename__ = "episodes"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    turn_id: Mapped[str] = mapped_column(Text, nullable=False)
    ord: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    session_id: Mapped[str] = mapped_column(Text, nullable=False)
    user_id: Mapped[str | None] = mapped_column(Text, nullable=True)
    role: Mapped[str] = mapped_column(Text, nullable=False)
    name: Mapped[str | None] = mapped_column(Text, nullable=True)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    ref_time: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    ingested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    metadata_: Mapped[dict] = mapped_column(
        "metadata", JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )
    content_tsv: Mapped[str] = mapped_column(
        TSVECTOR,
        Computed("to_tsvector('english', coalesce(content, ''))", persisted=True),
    )
    embedding = mapped_column(Vector(EMBED_DIM), nullable=True)

    __table_args__ = (
        UniqueConstraint("turn_id", "ord", name="episodes_turn_ord_key"),
        Index("episodes_tsv_idx", "content_tsv", postgresql_using="gin"),
        Index("episodes_user_sess_idx", "user_id", "session_id"),
        Index("episodes_session_idx", "session_id"),
        Index("episodes_turn_idx", "turn_id"),
        Index("episodes_user_time_idx", "user_id", "ref_time"),
        Index(
            "episodes_embedding_idx",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )


class Entity(Base):
    __tablename__ = "entities"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    user_id: Mapped[str] = mapped_column(Text, nullable=False)
    name: Mapped[str] = mapped_column(Text, nullable=False)
    canonical_name: Mapped[str] = mapped_column(Text, nullable=False)
    etype: Mapped[str | None] = mapped_column(Text, nullable=True)
    name_embedding = mapped_column(Vector(EMBED_DIM), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    __table_args__ = (
        Index("entities_user_canon_idx", "user_id", "canonical_name"),
        Index(
            "entities_canon_trgm_idx",
            "canonical_name",
            postgresql_using="gin",
            postgresql_ops={"canonical_name": "gin_trgm_ops"},
        ),
        Index(
            "entities_name_emb_idx",
            "name_embedding",
            postgresql_using="hnsw",
            postgresql_ops={"name_embedding": "vector_cosine_ops"},
        ),
    )


class Statement(Base):
    __tablename__ = "statements"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    user_id: Mapped[str] = mapped_column(Text, nullable=False)
    subject_id: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey("entities.id", ondelete="CASCADE"), nullable=True
    )
    object_id: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey("entities.id", ondelete="CASCADE"), nullable=True
    )
    object_literal: Mapped[str | None] = mapped_column(Text, nullable=True)

    stype: Mapped[str] = mapped_column(Text, nullable=False)
    canonical_relation: Mapped[str] = mapped_column(Text, nullable=False)
    predicate_raw: Mapped[str | None] = mapped_column(Text, nullable=True)
    cardinality: Mapped[str] = mapped_column(Text, nullable=False)
    stance: Mapped[float | None] = mapped_column(Float, nullable=True)

    fact_text: Mapped[str] = mapped_column(Text, nullable=False)
    embedding = mapped_column(Vector(EMBED_DIM), nullable=True)
    tsv: Mapped[str] = mapped_column(
        TSVECTOR,
        Computed("to_tsvector('english', coalesce(fact_text, ''))", persisted=True),
    )

    valid_from: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    valid_to: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    ingested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    invalidated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    confidence: Mapped[float] = mapped_column(Float, nullable=False, server_default=text("0.5"))
    provenance: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("'explicit_user'")
    )
    source_episode: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey("episodes.id", ondelete="CASCADE"), nullable=True
    )

    topic_key: Mapped[str] = mapped_column(Text, nullable=False)
    supersedes: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey("statements.id", ondelete="SET NULL"), nullable=True
    )
    active: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=text("true"))

    __table_args__ = (
        Index(
            "statements_embedding_idx",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
        Index("statements_tsv_idx", "tsv", postgresql_using="gin"),
        Index("statements_topic_idx", "user_id", "topic_key", "active"),
        Index("statements_active_idx", "user_id", "active", "invalidated_at"),
        Index("statements_valid_idx", "user_id", "valid_from", "valid_to"),
        Index("statements_subject_idx", "subject_id"),
        Index("statements_object_idx", "object_id"),
        Index("statements_src_idx", "source_episode"),
    )
