# Memory Service — README

A memory service for an AI agent. It ingests completed conversation turns, extracts
typed structured knowledge with an LLM, stores it as a **bitemporal knowledge graph**
on Postgres + pgvector, and serves recall context for the agent's next turn. It
implements the challenge HTTP contract — `/health`, `/turns`, `/recall`, `/search`,
`/users/{id}/memories`, `DELETE /sessions/{id}`, `DELETE /users/{id}` — plus two
admin endpoints.

> **Central bet (one sentence):** memory is not a homogeneous log; facts and opinions
> have different epistemology, so they go through different temporal logic but live in
> one schema. The mechanism is *cardinality*: a relation's cardinality decides how its
> `topic_key` is built, and the key's granularity *automatically* selects the evolution
> mode — single → supersession, multi → coexistence, per-topic → opinion arc,
> event → time-bounded. One mechanism, not a zoo of special cases.

**Stack:** FastAPI · SQLAlchemy 2.0 (async, psycopg 3) · Postgres + pgvector ·
Google Gemini (`gemini-2.5-flash` extraction/synthesis, `gemini-embedding-001` @ 1024-d)
via `google-genai` + `pydantic-ai`.

**Verified result (LongMemEval, judge `gemini-2.5-pro`, full 128-example haystack):**
overall **49.22% → 69.53%** across iterations (see [CHANGELOG.md](CHANGELOG.md)).
Internal pytest: 10/10 green. Self-eval fixture: 8/8 expected facts in context.

---

## 1. Architecture

```
                          Google Gemini (google-genai / pydantic-ai)
                          flash: extract · synthesize · decompose
                          gemini-embedding-001 (1024-d, L2-normalized)
                                        ▲
                                        │  (network I/O happens OUTSIDE the DB txn)
   POST /turns ───────────────┐         │
   (201 {id}, sync)           ▼         │
   ┌──────────────────────────────────────────────────────────────┐
   │ WRITE PATH  (src/services/ingest.py)                           │
   │  pre-txn:  idempotency check · 12-msg coreference window       │
   │            → embed messages ‖ extract typed statements (LLM)   │
   │            → embed fact_text · chunk long messages             │
   │  ── ONE ATOMIC TRANSACTION ──────────────────────────────────  │
   │   1. insert episodes (+ chunk episodes)                        │
   │   2. entity resolution / dedup (exact → trigram → embedding)   │
   │   3. evolution engine  (by cardinality, see §5)                │
   │   4. COMMIT  → synchronous read-after-write                    │
   └──────────────────────────────────────────────────────────────┘
   POST /recall ─────────────┐
   POST /search ─────────────┤   READ PATH  (src/retrieval.py + src/assembly.py)
                             ▼    0. heuristic query router → weights / hops
   ┌──────────────────────────────────────────────────────────────┐
   │  A. dense (pgvector cosine) + sparse (BM25 tsvector)           │
   │     + graph 1–2 hops (recursive CTE) over `statements`         │
   │  B. fusion: Reciprocal Rank Fusion (k = 60)                    │
   │  C. static rerank: fusion · confidence · provenance · recency  │
   │  D. (recall only, optional, default ON) grounded flash         │
   │     synthesis for hard question shapes                         │
   │  E. context assembly under max_tokens (priority bands)         │
   │                                                                │
   │            ┌──────────────────────────────┐                   │
   │            │ Postgres + pgvector  ── 1 volume (pgdata)         │
   │            │ episodes · entities · statements (graph)          │
   │            └──────────────────────────────┘                   │
   └──────────────────────────────────────────────────────────────┘
```

A FastAPI monolith over one Postgres. The knowledge graph is an edge table
(`statements`); raw dialogue lives in `episodes`; graph nodes in `entities`. Both write
and read go through one ACID store, which is what gives the contract's synchronous
read-after-write: the LLM work (extraction + embeddings) runs *outside* the transaction
so no DB locks are held over network I/O, but every **write** is one atomic
`session.begin()` block — after it commits, the extracted memories are immediately
visible to `/recall` and `/users/{id}/memories`, with no eventual consistency.

---

## 2. Backing store: one Postgres + pgvector

Vector search (HNSW), lexical/BM25 (`tsvector` + GIN), trigram entity matching
(`pg_trgm`), bitemporal columns, and 1–2-hop graph traversal (recursive CTE) all run in
**one Postgres process on one named volume** — no second service, no split brain.

| Contract requirement | How Postgres covers it |
|---|---|
| Synchronous read-after-write (no eventual consistency) | One ACID transaction per `/turns`; after COMMIT the data is visible — an engine guarantee |
| Persistence via volume | `PGDATA` on the named `pgdata` volume; restart is invisible to clients |
| One container, declarative setup | SQLAlchemy ORM is the single schema source; `Base.metadata.create_all()` + `CREATE EXTENSION` run idempotently at startup — no migration tool, no init-SQL file |
| Multi-hop (1–2 hops) | Recursive CTE over `statements`; milliseconds at this scale |
| Hybrid recall | pgvector (HNSW cosine) + `tsvector` (GIN) natively, in one query plan |
| Bitemporal queries | valid-/transaction-time columns + btree indexes |

**Tradeoff:** deep (>3-hop) traversal on a recursive CTE degrades — but the heaviest
multi-hops here are 1–2 hops (`GRAPH_HOPS=2`), so I don't pay for what I don't use.
There's no native Cypher: the graph logic is hand-written SQL — the price for a single
ACID store. **Why not the alternatives:** Neo4j is a heavier JVM image whose advantage
is deep traversal (which there isn't); Kùzu (embedded) was tempting but upstream is
archived — a risk for a submission. Postgres + pgvector is the same single-store combo
Hindsight and Honcho use — a competitive, well-trodden choice.

The data layer is **SQLAlchemy 2.0 async** with the **psycopg 3** driver. `DATABASE_URL`
is normalized to `postgresql+psycopg://` automatically (so `postgres://` /
`postgresql://` / a Neon URL with `?sslmode=require` all work). Default dev target is
**Neon** (managed Postgres); a local pgvector container is provided for higher-concurrency
benchmarking. Pool defaults are small (`DB_POOL_SIZE=10`, overflow 5) for the Neon free
tier; raise them with local Postgres.

---

## 3. Data model and taxonomy

Three tables (`src/db_models.py`), all 1024-dim vectors:

- **`episodes`** — raw turns, verbatim, one row per message (`turn_id`, `ord`,
  `session_id`, `user_id`, `role`, `name`, `content`, `ref_time`, `metadata`,
  `content_tsv` computed, `embedding`). Long messages are additionally stored as
  overlapping **chunk** episodes (`ord ≥ 1000`, see §4). Episodes are first-class
  retrieval citizens (own HNSW + GIN indexes), not just a provenance anchor.
- **`entities`** — graph nodes (`user_id`, `name`, `canonical_name`, `etype`,
  `name_embedding`). Indexed by exact canonical name, trigram (`gin_trgm_ops`), and HNSW.
- **`statements`** — typed memories *and* graph edges (the schema below).

**Indexes:** HNSW (cosine) on all three embedding columns; GIN on both `tsvector`
columns and on the entity trigram column; btree on the bitemporal/topic/active/graph
filters; `UNIQUE(turn_id, ord)` for idempotent episode upserts. (There are no GiST
indexes — bitemporal range filters use btree.)

### Two-tier taxonomy (`src/taxonomy.py`)

```
Tier 1 — stype:        fact | preference | opinion | event          (Memory.type literal)
Tier 2 — relation:     closed enum of 23 canonical relations         (ConceptNet-style discipline)
                       → each maps to (stype, cardinality); unknown → `other`
```

The raw LLM predicate (`works_at`, "works at", `job_at`) is canonicalized to one
`canonical_relation`; only the canon enters the `topic_key`, so predicate synonyms can't
breed duplicate slots.

### Cardinality → `topic_key` granularity → evolution mode (the key idea)

```
single     →  topic_key = user:relation                 → one slot      → SUPERSESSION
                 "u42:employment"                            (Stripe → Notion)
multi      →  topic_key = user:relation:object           → slot/object   → COEXIST
                 "u42:ownership_pet:biscuit"                 (pets coexist)
per_topic  →  topic_key = user:relation:topic            → slot/topic    → OPINION ARC
                 "u42:opinion_on:thai_food"                  (stance series + decay + trend)
event      →  topic_key = user:relation:object           → keyed like multi, expires by valid_to
                 "u42:activity_event:planted_tomatoes"
```

`derive_topic_key` builds `user:rel` for `single` and `user:rel:normalize(object)`
otherwise (`normalize_object` lowercases, collapses whitespace, strips punctuation).
Events use the **same** object-keyed formula as `multi`; they "expire" only through the
standard current-fact gate, not a special regime.

### The 23 canonical relations

| relation | stype · card | relation | stype · card |
|---|---|---|---|
| `employment` | fact · single | `ownership_pet` | fact · multi |
| `job_title` | fact · single | `ownership_item` | fact · multi |
| `residence` | fact · single | `family_relation` | fact · multi |
| `origin` | fact · single | `skill` | fact · multi |
| `relationship_status` | fact · single | `language` | fact · multi |
| `diet` | preference · single | `allergy` | fact · multi |
| `communication_pref` | preference · single | `hobby` | fact · multi |
| `name` | fact · single | `goal` | fact · multi |
| `age` | fact · single | `project` | fact · multi |
| `opinion_on` | opinion · per_topic | `event_scheduled` | event · event |
| `preference_for` | preference · per_topic | `activity_event` | event · event (off by default) |
| `other` | fact · multi (escape hatch) | | |

`activity_event` (a past dated thing the user did) is only emitted when
`INGEST_EVENTS=1`; it was net-zero on the eval (CHANGELOG v8) and ships off.

### `statements` schema (abridged)

```sql
statements(
  id bigserial PK, user_id text,
  subject_id bigint REFERENCES entities, object_id bigint NULL REFERENCES entities,
  object_literal text NULL,                 -- object is an entity OR a literal value
  stype text, canonical_relation text, predicate_raw text, cardinality text,
  stance real NULL,                         -- [-1..1], opinions only
  fact_text text, embedding vector(1024), tsv tsvector,   -- (tsv computed from fact_text)
  valid_from timestamptz, valid_to timestamptz NULL,                 -- VALID time
  ingested_at timestamptz default now(), invalidated_at timestamptz NULL,  -- TRANSACTION time
  confidence real default 0.5, provenance text default 'explicit_user',
  source_episode bigint REFERENCES episodes,
  topic_key text, supersedes bigint NULL REFERENCES statements, active boolean default true
)
```

**Current fact predicate:** `active AND invalidated_at IS NULL AND
(valid_to IS NULL OR valid_to > now())`. All recall queries filter on this; superseded
history stays in the table (visible only via `/users/{id}/memories`).

---

## 4. Extraction pipeline (`POST /turns`)

Ingestion is **two-phase** (`src/services/ingest.py`): the LLM/network work runs first,
then all writes commit in **one atomic transaction**. The `/turns` budget is 60 s, so
the LLM calls live here, off the recall hot path.

**Pre-transaction (no DB lock held):**
1. **Idempotency.** `turn_id` = `metadata.turn_id`, else a SHA-1 of
   `user_id | session_id | timestamp | (role:content…)`. A re-posted turn is a no-op.
2. **Coreference window.** The last 12 non-chunk messages of the session are fetched to
   give the extractor context (so "the dog" resolves to "Biscuit").
3. **Extraction LLM (one structured call).** A `pydantic-ai` Agent on
   **`gemini-2.5-flash`** (temperature 0) returns `ExtractionResult` = a list of typed
   `StatementOut`: `fact_text`, `stype`, `relation` (from the enum, else `other`),
   `predicate_raw?`, `subject` (default "user"), `object?`, `object_kind`
   (`entity|literal`), `stance?`, `confidence?`, `provenance`, `valid_from?`,
   `correction`. The prompt requires: extracting **implicit** facts ("walked Biscuit" →
   `ownership_pet`), choosing `provenance` from
   `{explicit_user, tool, assistant, implicit_inference}`, leaving `valid_from` null
   (the code defaults it to the turn's `ref_time`, a guard against the model stamping
   "today"), and flagging **corrections** ("actually, not X — Y").
4. **Embeddings** of message contents and of each `fact_text` (`gemini-embedding-001`,
   1024-d). Message-embedding and extraction run **concurrently** to halve per-turn
   latency.
5. **Chunking** (`INGEST_CHUNKING`, default on). Messages longer than 900 chars are split
   into overlapping ~700-char chunks (boundary-aware) and stored as extra episode rows so
   a span buried deep in a long assistant turn gets its own embedding and can rank. Chunks
   are tagged so they're never re-extracted and never enter the coreference window.

**Atomic transaction:**
6. Insert episodes (+ chunk episodes); the first user message is the provenance anchor.
7. **Entity resolution** (`src/entities.py`): self-references (`i/me/my/user`) collapse to
   `user`; then **exact** canonical match → else **trigram** candidate ≥ 0.6 (or **embedding**
   cosine ≥ 0.85 when available) → else insert a new entity.
8. **Evolution engine** (§5) applied per statement. A single failing statement is logged
   and skipped — it never aborts the turn.
9. **COMMIT.** Before it, nothing is visible; after it, everything is.

**Confidence by provenance.** Provenance is *chosen by the extractor* (not auto-mapped
from `message.role`); when it leaves `confidence` null, a provenance-keyed default fills
in, and provenance also becomes a recall multiplier and a contradiction tie-breaker:

| provenance | default confidence | recall weight | meaning |
|---|---|---|---|
| `explicit_user` | 0.95 | 1.0 | the user's direct word |
| `tool` | 0.90 | 0.9 | objective data, often time-bounded |
| `implicit_inference` | 0.80 | 0.75 | inferred, not stated |
| `assistant` | 0.35 | 0.4 | assistant claim — hallucination-prone, easily overridden |

**What it misses, and why:** multi-step inferences spanning more than the 12-message
window (would need a reflection pass); sarcasm/irony in opinions; relations outside the
enum fall to `other` and lean on the semantic/lexical fallback.

---

## 5. Fact evolution (`src/evolution.py`)

`canonical_relation` + `topic_key` group statements about one topic; **cardinality picks
the mode**.

**PER_TOPIC / opinions (arc — never superseded).** Each utterance appends a stance point
under `opinion_on:topic` / `preference_for:topic`. Recall (not write) computes the
current view:

```
current_stance = Σ(stanceᵢ · confᵢ · e^(−λ·Δtᵢ)) / Σ(confᵢ · e^(−λ·Δtᵢ)),   λ = 0.02 / day
trend ∈ {flipped | strengthening | weakening | stable}
   flipped       if first·last < 0 and |first|,|last| > 0.2
   strengthening / weakening   if |last − first| > 0.25 (by sign), else stable
```

So "love TS" → "generics annoy me" → "TS for big projects, Python for scripts" is kept as
an arc; and an assistant's low-confidence guess can't outweigh the user's later explicit
word, because a point's weight = confidence × recency.

**MULTI / EVENT (coexist).** Keyed by object, siblings coexist; an identical object is
deduped (returns without writing). Evolution **never closes** a multi/event object — they
remain active until their `valid_to` passes (events) or an explicit closure is written
elsewhere. (There is no automatic "Biscuit died → close pet" path in the engine today.)

**SINGLE (supersession).** One active slot; a new object that differs from the current
one is a contradiction, resolved provenance- and time-aware:
- **No current** → insert active.
- **Same object** → dedup.
- **History guard** — if this isn't a correction and its `valid_from` isn't strictly newer
  than the current fact, and the value already appears in this topic's history, it's
  suppressed. (A coreference window can make the extractor re-mention an old employer
  stamped with the new turn's time; this stops it resurrecting the stale value.)
- **Correction** (`correction=true`) → the old value was *wrong*: transaction-invalidate it
  (`invalidated_at = now()`, `valid_to = new.valid_from`, `active=false`); insert the new,
  `supersedes = old`.
- **Weaker source vs. stronger** (e.g. assistant guess vs. user fact) → keep the old current;
  store the new as inactive history.
- **Genuine update** (`new.valid_from ≥ old`) → *close* the old interval (`active=false`,
  `valid_to = new.valid_from`, **not** invalidated — it was true, then changed); insert the
  new, `supersedes = old`.
- **Late historical fact** (`new.valid_from < old`) → insert as closed inactive history;
  leave the current value untouched (non-overlapping intervals aren't disturbed).

The correction-vs-update distinction is exactly what the bitemporal model expresses:
`invalidated_at` marks "this was never true"; closing only `valid_to` marks "this stopped
being true". History is never deleted — `/users/{id}/memories` exposes the full
`supersedes` chain.

---

## 6. Recall strategy (`src/retrieval.py` + `src/assembly.py`)

`/recall` is the primary evaluated signal. Ranking, fusion, and assembly are pure
Postgres + Python — **no generation LLM on that path**. The two LLM touch-points are: one
**embedding** call for the query vector (always), and one **optional** grounded synthesis
call (default on, gated — see D).

**0. Query router** — a cheap keyword heuristic (`route()`) that flags
`temporal / opinion / multihop / aggregate` and only adjusts retrieval *weights*, not the
pipeline: multi-hop questions get `graph_w = 1.6, hops = 2`; otherwise `graph_w = 0.7,
hops = 1`. (It does not apply a valid-time/as-of filter, and there's no separate
"factual_lookup" intent.)

**A. Candidates** over active statements, scoped by `user_id`:
- **dense** — pgvector cosine, `DENSE_K = 40`;
- **sparse** — `plainto_tsquery` + `ts_rank_cd` on `tsv`, `SPARSE_K = 40` (the generic
  "user" token is dropped so the AND-match isn't over-constrained);
- **graph** — recursive CTE BFS over entity↔entity statements, 1–2 hops, `GRAPH_K = 20`.
  This is the multi-hop path: "whose dog is Biscuit → where do they live" is traversal,
  not vector similarity.

Optional **multi-query** (v9, `RECALL_MULTI_QUERY`, default **off**): decompose a
temporal/aggregate question into focused sub-queries and fold their rank-lists in at lower
weight.

**B. Fusion** — Reciprocal Rank Fusion, `score = Σ wᵢ · 1/(k + rankᵢ + 1)`, `RRF_K = 60`.
Works on ranks, so incomparable score scales need no normalization. Episodes are fused on
their own dense+sparse rank-lists separately.

**C. Static rerank** (no cross-encoder):
```
final = fusion · (0.5 + 0.5·confidence) · provenance_weight · recency_factor
recency_factor = 1.0 for temporal questions (don't down-weight old endpoints),
                 else 0.6 + 0.4·e^(−0.01·age_days)
```
Superseded facts are already excluded by the current-fact filter. (`RECALL_LLM_RERANK` /
`GEMINI_RERANK_MODEL` exist as config but are **not wired in** — reserved, not active.)

**D. Optional grounded synthesis** (v5, `RECALL_SYNTHESIS`, default **on**). For the hard
question shapes only — temporal, aggregate, or when no typed statements were retrieved
(the answer lives in an assistant turn) — the top ISO-date-prefixed passages (6, raised to
14 for temporal/aggregate) are handed to **`gemini-2.5-flash`** (temperature 0), which
distils the specific answer *strictly grounded in those passages* or returns `NONE` (no
ungrounded line is ever added). This was +4 strict fixes / 0 regressions on the weak
slice (CHANGELOG v5).

**E. Context assembly under `max_tokens`** (default 1024; counted with `tiktoken`
`cl100k_base`, char/4 fallback). Greedy fill by priority band; high-value facts to the
head, raw recent context to the tail:
1. **Direct answer** — the synthesized line (head), if any;
2. *(reference-time anchor — `RECALL_ASOF_ANCHOR`, off by default)*;
3. **Complete record** — full relation sets for count/chronology questions. *(The
   relation-grouping that feeds this band is currently disabled — `_ENABLE_AGGREGATION =
   False`, it regressed in v3.1; aggregate questions are served instead by wider episode
   coverage + synthesis.)*
4. **Known facts** — identity facts (`single` cardinality) first, then query-relevant;
5. **Current views** — opinion stance + trajectory label;
6. **Relevant from recent conversations** — episodes, **tail**, a *capped fallback* (3
   lines / 30 % of budget normally; 6 lines / 85 % when there are no facts and the matched
   turn is rendered in full up to 3500 chars; 8 lines / 60 % for aggregate/temporal). Never
   a session dump.

**Priority rationale:** stable identity facts answer almost any follow-up and are cheap in
tokens → first; raw recent context is bulky and often duplicates already-extracted facts →
last. Only *current* facts are rendered; the supersession history is inspection-only.

Example context:
```
## Direct answer
- The user lives in Berlin.
## Known facts about this user
- Works at Notion as a PM (updated 2024-03-15)
- Has a dog named Biscuit
## Current views (with trajectory)
- On thai food: negative stance (-0.62) [trend: flipped]
## Relevant from recent conversations
- [2024-02-20] Took Biscuit for a walk around Berlin this morning
```

**`/search`** runs the same retrieval (A–C, no synthesis/prose) and returns structured
`{content, score, session_id, timestamp, metadata}` rows (facts, opinions, episodes),
`limit` capped at 100. **`/users/{id}/memories`** dumps every statement for the user
(including superseded ones and the `supersedes` chain) mapped to the contract `Memory`
shape. **DELETEs** cascade by session / user in one transaction → `204`.

---

## 7. Worked example (end-to-end)

```
A (2024-01-10) user: "Work at Stripe as an engineer, adopted a dog named Biscuit"
B (2024-02-20) user: "Walked Biscuit around Berlin"        (implicit residence)
C (2024-03-15) user: "Moved to Notion, now a PM"           (supersession: employment + job_title)
D (2024-03-20) user/tool/assistant: dinner booking; vegan; allergy; assistant: "did Thai work out?"
E (2024-04-01) user: "I don't like Thai"                   (opinion arc — not supersession)
```

State after E (abridged):
```
 topic_key                  object/stance  active  valid_from  valid_to    provenance
 u42:employment             Stripe         false   01-10       03-15       explicit_user
 u42:employment             Notion         true    03-15       —           explicit_user
 u42:residence              Berlin         true    02-20       —           implicit (0.8)
 u42:ownership_pet:biscuit  Biscuit        true    01-10       —           explicit_user
 u42:diet                   vegan          true    03-20       —           explicit_user
 u42:allergy:shellfish      shellfish      true    03-20       —           explicit_user
 u42:opinion_on:thai_food   +0.6           true    03-20       —           assistant (0.35)
 u42:opinion_on:thai_food   −0.7           true    04-01       —           explicit_user (0.9)
```
`/recall "where does the user with the dog Biscuit live?"` → router = multi-hop → graph
`Biscuit → user → residence` → **Berlin**. `/recall "what do they think of Thai?"` →
weighted stance ≈ negative, trend = flipped (the user's later explicit word outweighs the
assistant's earlier guess).

---

## 8. Models and required keys

| role | model (default; env override) | where |
|---|---|---|
| Extraction · synthesis · query-decompose | **`gemini-2.5-flash`** (`GEMINI_EXTRACTION_MODEL`) | `/turns` extraction (pydantic-ai, temp 0); `/recall` synthesis & decompose (temp 0) |
| Embeddings | **`gemini-embedding-001`** @ **1024-d** (`GEMINI_EMBEDDING_MODEL`, `EMBED_DIM`) | episodes, facts, queries (batched 100, L2-normalized) |
| Rerank (reserved) | `gemini-2.5-pro` (`GEMINI_RERANK_MODEL`) | configured behind `RECALL_LLM_RERANK`, **not currently wired in** |

Provider is **Google Gemini** via `google-genai`, with extraction built on `pydantic-ai`
(`GoogleModel`, falling back to the GLA `GeminiModel`). **Why flash:** it's the only LLM on
the write hot path and the (gated) read path, so latency/cost dominate — flash is fast and
cheap enough for per-turn extraction (~$0.13–0.15/example at benchmark scale). **Why
1024-d:** a quality/cost/index-size balance; the whole schema is pinned to it. Calls retry
with exponential backoff (5 attempts, 1→60 s, on 408/429/5xx) and a 120 s per-call timeout.

**Required env keys** (`.env.example`):
- `DATABASE_URL` — **required** (Neon or any Postgres + pgvector; `?sslmode=require` kept).
- `GOOGLE_API_KEY` — *optional but recommended*; unset → **degraded lexical-only mode** (§10).
- `MEMORY_AUTH_TOKEN` — *optional* `Authorization: Bearer` token; unset → auth disabled.

Recall/ingest tunables (RRF k, pool sizes, candidate K's, decay λ's, and the v4–v9
feature flags) are all env-overridable; defaults are in `src/config.py`.

---

## 9. Tradeoffs

- **Optimized for:** correctness of fact evolution, temporal reasoning, and recall quality
  — the heaviest eval axes. The 49.22 % → 69.53 % arc came from recall-path work (dated
  passages, grounded synthesis, ingest chunking), validated example-by-example.
- **Gave up:** deep (>2-hop) traversal (not needed in this domain); horizontal scalability
  (explicitly out of scope); perfect intent classification (a keyword router, not a
  classifier); multi-step implicit inference beyond the coreference window.
- **Experimental levers default OFF** because they were A/B-measured neutral-or-negative:
  multi-query retrieval (v9, net-negative), as-of plumbing (v7), dated-event extraction
  (v8, net-zero), LLM rerank (never wired). They stay in the tree, gated, with their
  evidence in the CHANGELOG — honesty over a tidy story.
- **Latency:** the generation LLM is on `/turns` (60 s budget) and, gated, in `/recall`
  synthesis; ranking is pure SQL.

---

## 10. Failure modes

- **Cold session / no data:** `/recall` → `{"context": "", "citations": []}`, 200. Never an error.
- **Noisy query (never discussed):** retrieval returns little, the current-fact filter and
  provenance weighting suppress weak matches, and synthesis returns `NONE` rather than
  inventing — empty context, not a hallucination.
- **No `GOOGLE_API_KEY` (or sustained provider failure after retries):** embeddings → `None`,
  extraction → `[]`, synthesis → `None`. The turn still lands in `episodes` losslessly;
  recall degrades to **BM25/lexical over raw episodes** (no dense vectors, no typed
  statements). The service stays up.
- **Malformed / oversized / unicode input:** Pydantic rejects bad shapes with `422`; empty
  `messages` → `422`; content is truncated to `MAX_CONTENT_CHARS` (16 000); timestamps that
  don't parse fall back to the turn time (never raise). A last-resort exception handler turns
  any unhandled error into a `500` instead of crashing the worker.
- **Slow disk / restart mid-write:** the write is one transaction — whole or rolled back, no
  half-writes (ACID). Data survives restart via the `pgdata` volume.

---

## 11. Endpoints, auth, and scoping

Nine endpoints (the seven contract endpoints + two admin):

| method · path | result |
|---|---|
| `GET /health` | `200` (unauthenticated) |
| `POST /turns` | `201 {id}` · `422` on empty messages |
| `POST /recall` | `200 {context, citations}` |
| `POST /search` | `200 {results}` (`limit` ≤ 100) |
| `GET /users/{user_id}/memories` | `200 {memories}` (full statement dump + supersedes chain) |
| `DELETE /sessions/{session_id}` | `204` |
| `DELETE /users/{user_id}` | `204` |
| `GET /admin/usage` · `POST /admin/usage/reset` | cumulative LLM token usage + cost estimate |

**Auth:** if `MEMORY_AUTH_TOKEN` is set, every endpoint except `/health` requires
`Authorization: Bearer <token>`; if unset, auth is disabled entirely.

**Cross-session scoping (a deliberate decision):** memory is scoped **per `user_id`**, and
the same user's sessions **intentionally share** extracted knowledge — that's the whole
point of cross-session recall. Episodes carry `session_id`; statements are user-scoped.
Anonymous turns (no `user_id`) are isolated per session via an `anon:{session_id}`
pseudo-user, so they never bleed. Two different real users never bleed (covered by a test).

---

## 12. Running it

**Full stack (service + db on `:8080`, persistent `pgdata` volume) — exactly the eval setup:**
```bash
# Put GOOGLE_API_KEY (and optionally MEMORY_AUTH_TOKEN) in a .env file in this directory.
docker compose up -d
until curl -sf http://localhost:8080/health; do sleep 1; done
# the eval now points at http://localhost:8080
```
`docker compose up -d` builds the app, starts Postgres + pgvector, waits for it to be
healthy, and serves on `:8080`. The app always connects to the bundled `db` over the
compose network (its `DATABASE_URL` is fixed in `docker-compose.yml`); `GOOGLE_API_KEY`
flows in from `.env`. Without the key the service still boots and runs degraded
(lexical-only). Data survives `docker compose down && docker compose up` via `pgdata`.

**Local development (Postgres in Docker, app on the host) — what the tests use:**
```bash
docker compose up -d db                       # pgvector on host port 5433
# .env: DATABASE_URL=postgresql://memory:memory@localhost:5433/memory  (or a Neon URL)
uvicorn src.main:app --host 0.0.0.0 --port 8080
```

---

## 13. Tests (`tests/`)

Tests are **integration-style**: they run the FastAPI app in-process (ASGI transport)
against the **live DB** in `DATABASE_URL` (Neon or the local container) and **Gemini** from
`.env`. Each test namespaces its `user_id` and cleans up via `DELETE /users/{id}` — no app
container required.

```bash
# .env points DATABASE_URL at a Postgres+pgvector (and GOOGLE_API_KEY for extraction)
pytest tests/        # or: pytest -s tests/  to see the recall-quality breakdown
```

| file | covers (Task §7) |
|---|---|
| `test_contract.py` | health; **roundtrip** (turn → recall → search → memories → delete); cold-session empty context |
| `test_isolation.py` | **concurrent users** don't bleed (`test_users_do_not_bleed`) |
| `test_malformed.py` | missing fields / empty messages / bad role → `4xx`; **unicode** → `201` (no crash) |
| `test_recall_quality.py` | the **fixture loop** below |

**Recall-quality fixture** (`fixtures/recall_fixtures.json`): scripted multi-session
conversations + probe queries with `expected_facts` and `forbidden` terms. The test
ingests each scenario via `/turns`, probes `/recall`, and computes
`found / expected` (case-insensitive substring match) — it must be **≥ 0.60**, and **no
`forbidden` term may appear** (a hallucination guard). This is the iteration loop the
CHANGELOG metrics come from (currently 8/8 = 1.00).

> Restart-persistence is verified manually (write → `docker compose down && up` → recall),
> not as an automated test — the suite uses a persistent shared DB rather than restarting a
> container per run.

### LongMemEval benchmark (optional — external dataset)

The CHANGELOG metrics come from **LongMemEval**, the public long-term-memory benchmark by
Wu et al.: <https://github.com/xiaowu0162/LongMemEval>. The harness is
`scripts/eval_longmemeval.py` (judge: `gemini-2.5-pro`) and defaults to
`--data data/longmemeval_s_cleaned.json`.

That dataset is large (~277 MB) and is **not committed** (`data/` is gitignored). Download
it from the author's cleaned HuggingFace mirror into `data/` first — e.g. the oracle split:

```bash
mkdir -p data
wget -O data/longmemeval_oracle.json \
  https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_oracle.json

# point the harness at whatever you downloaded (or fetch longmemeval_s_cleaned.json for the default):
poetry run python scripts/eval_longmemeval.py --data data/longmemeval_oracle.json
```

The shipped `fixtures/recall_fixtures.json` self-eval (§13) needs none of this — it is
self-contained and is the loop those iterations were validated against.

---

## 14. Iteration history (see [CHANGELOG.md](CHANGELOG.md))

The CHANGELOG is the primary record of the engineering process. In brief:

- **v0** — deep research of public memory systems, evals, and the LongMemEval benchmark.
- **v1** — first full implementation of this design (bitemporal graph, typed extraction,
  hybrid RRF recall, opinion arcs, graph multi-hop). Baseline LongMemEval **49.22 %**
  (judge `gemini-2.5-pro`); weak buckets: single-session-assistant 19 %, multi-session 27 %,
  temporal-reasoning 33 %.
- **v2** — run infrastructure: Docker, retries/backoff, token counting & cost, local DB.
- **v3** — quality work on the three weak buckets (dated fact notes, snippet centering).
- **v4** — isolated A/B sweep of recall levers (ingest-once / recall-many) to separate signal
  from judge noise.
- **v5** — grounded recall-time synthesis behind a gate: weak slice 38 % → 60 %.
- **v6** — ingest chunking of long turns (gated by query type): single-session-assistant
  7/15 → 11/15.
- **Full 128-example run (v3–v6 defaults):** **49.22 % → 69.53 % (+20.3 points).**
- **v7–v9 / v9-steps** — temporal as-of plumbing, dated-event extraction, and multi-query
  retrieval: each implemented, A/B-measured **net-zero or net-negative**, and therefore
  **shipped OFF by default** (kept in-tree with their evidence).

---

## 15. Originality (borrowed vs. mine)

| component | status | source |
|---|---|---|
| Bitemporal valid/transaction time, invalidate-not-delete | borrowed | Zep/Graphiti; Snodgrass, SQL:2011 |
| `stype` (episodic/semantic categories) | borrowed | CoALA, mem0 |
| Closed relation enum (discipline) | borrowed | ConceptNet |
| Dense + BM25 → RRF, graph multi-hop | borrowed (standard) | Hindsight, Zep, GraphRAG, Cormack 2009 |
| Postgres + pgvector as a single store | similar | Hindsight, Honcho |
| **Cardinality → `topic_key` granularity → evolution mode** | **original** | — |
| **Dual regime: HARD supersession vs SOFT opinion arc under one schema** | **original** | — |
| **Opinion arc (stance + decay + trend) on bitemporal `valid_from`** | original-ish | idea in Hindsight, here bitemporal-integrated |
| **Provenance-weighted confidence through evolution *and* recall** | original-ish | made end-to-end |

> "The bricks are known — bitemporal from Zep, hybrid+RRF from everyone, `stype` from CoALA.
> Mine is the thesis that facts and opinions need different temporal logic, and the
> mechanism that delivers it: a relation's cardinality governs `topic_key` granularity, and
> from that, supersede / coexist / arc follow *automatically*. I didn't rename files — I cut
> the problem differently."
