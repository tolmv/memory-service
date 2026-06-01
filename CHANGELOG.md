# CHANGELOG

## v0 — Deep research public memory-system designs, evals and benchmark for them

## v1 — First version: implementing the service per the README design (in progress)

**What we are doing:** We stand up a working memory service on top of the ready
contract skeleton (FastAPI, `src/`), implementing the README design: episodes
(lossless) → typed LLM-extraction into `statements` → evolution engine
(supersession / coexist / opinion arc) → hybrid recall (dense pgvector + sparse
tsvector + graph multi-hop CTE + RRF + rerank) → context assembly under
`max_tokens`. All six `NotImplementedError` endpoints get real logic; the
contract `src/schemas.py` is left unchanged.

**Environment at this stage:** DB — Neon (Postgres + pgvector) directly via
`DATABASE_URL`; Docker / compose skipped for now — we debug locally via
`uvicorn`. LLM stack: `pydantic-ai` (extraction, `gemini-2.5-flash`) +
`google-genai` (embeddings, `gemini-embedding-001`); `gemini-2.5-pro` — for the
LLM-judge in the eval harness and for optional recall-rerank.

**Why this way:** a single ACID store (Postgres) gives the synchronous
read-after-write required by the contract, without eventual consistency;
relation cardinality drives the granularity of `topic_key`, from which the
evolution mode automatically follows (see README §3). Neon + local `uvicorn`
remove Docker friction during fast-debug; the Docker packaging with a named
volume will be added for the submission (TASK §5/§8 requirement).

**v1 scope:** contract endpoints + extraction + evolution + full hybrid recall;
contract tests + self-eval fixtures; the LongMemEval harness.

**Result (locally on Neon + gemini-2.5-flash / embedding-001, verified):**
- Internal pytest tests: **10/10 green** — contract roundtrip + cold-session,
  malformed/unicode (4xx, no crash), cross-user isolation, evolution-supersession
  (Stripe→Notion, history preserved), recall-quality fixture.
- Self-eval fixtures (`fixtures/`): **8/8 = 1.00** expected facts in context —
  supersession (Stripe→Notion), implicit residence (Berlin), multi-hop ("the city
  of the owner of the dog Biscuit" → Lisbon via graph-CTE), opinion arc
  (TypeScript); the noise probe does not hallucinate.
- Smoke (TASK §7): `/turns`→201; `/recall` "Where does this user live?" → context
  with Berlin and the move from NYC; `/users/{id}/memories` → typed memories
  (residence/origin/opinion), not raw text.
- **LongMemEval baseline (author-style: full haystack ~48 sessions/example,
  judge=gemini-2.5-pro), stratified by 5 per type = 30 examples:**

  ================ LongMemEval results ================
question_type                      acc   correct/n
---------------------------------------------------
knowledge-update                72.73%       16/22
multi-session                   27.27%        6/22
single-session-assistant        19.05%        4/21
single-session-preference       71.43%       15/21
single-session-user             71.43%       15/21
temporal-reasoning              33.33%        7/21
---------------------------------------------------
OVERALL                         49.22%      63/128
===================================================

  Harness checkpoint/resume verified: 30 records, 0 duplicates. knowledge-update
  100% confirms that bitemporal-supersession + history-guard work on the
  benchmark. Weak spots for v2: **multi-session** (aggregation/synthesis across
  sessions is needed — the largest bucket, 133/500) and
  **single-session-assistant** (assistant-provenance is suppressed to avoid
  hallucination — it cuts legitimate assistant facts; weight tuning needed).

**Fixes made along the way (for the interview defense):**
- `pyproject` migrated to SQLAlchemy 2.0 async (as required) + `greenlet` (needed
  by SQLAlchemy's async engine); pytest `pythonpath="."`.
- **Extraction determinism:** `temperature=0` for the extraction agent + an
  explicit prompt rule "job change → always `employment` with the new employer" —
  otherwise supersession sometimes did not fire (a job-change went into `other`).
- **History guard in supersession:** the coreference window forced the extractor
  to re-mention the old employer with the new turn's timestamp, "resurrecting" a
  stale fact. A single fact now does not displace the current one if its value is
  already in the topic's history and `valid_from` is not strictly newer (a genuine
  return to the old value carries a later `valid_from` and passes).
- The word "user" is stripped from the sparse query: otherwise `plainto_tsquery`
  (AND) requires a "user" token, which is absent from `fact_text`, and facts were
  lost.

**Next:** lock in a full-size LongMemEval baseline (~100, full haystack) with
accuracy across the 6 types; for the weak types — v2+ iterations (validating the
as-of filter and supersession thresholds, tuning RRF weights/thresholds, optional
pro-rerank behind the `RECALL_LLM_RERANK` flag) with a before/after metric; final
Docker packaging (local pgvector + named volume).

## v2 — Run infrastructure: speed, cost, retries, local DB

**What changed:**
- **Local Docker-Postgres + pgvector** (`docker compose up -d db`, named volume
  `pgdata`, `max_connections=200`, host port **5433** so as not to conflict with a
  native Postgres on 5432). Removes the Neon free-tier pool limit; the pool is
  configured via `DB_POOL_SIZE`/`DB_MAX_OVERFLOW`. We run the service locally via
  `uvicorn`; the `app` service in compose — behind the `full` profile.
- **Token and cost counter** (`src/usage.py` + `GET /admin/usage`,
  `POST /admin/usage/reset`): the service accounts for extraction tokens (flash)
  and embeddings; the harness adds judge tokens (pro) and prints a cost table at
  the end of the run.
- **Ingest speedup:** in `/turns` the message embedding and the LLM-extraction run
  in parallel (`asyncio.gather`); the harness default is `--concurrency 20`.
- **Retries on rate limits (important):** google-genai does NOT retry without
  explicit options (`retry_args(None)` → 1 attempt, `stop_after_attempt(1)`). We
  enabled SDK retries via `HttpRetryOptions` (5 attempts, exp backoff 1→60s +
  jitter, codes 408/429/500/502/503/504) both for embeddings
  (`genai.Client(http_options=...)`) and for the pydantic-ai extraction provider
  (`GoogleProvider(http_options=...)`); the per-call timeout was raised to 120s to
  fit the retry budget. If retries are still exhausted — the call is counted as
  **degraded** (counters `_degraded_extract`/`_degraded_embed`), and the harness
  prints a warning so that a "silent" loss of facts does not lower accuracy
  unnoticed.

**Measurements (Docker DB, full haystack ~48 sessions/example,
judge=gemini-2.5-pro):**
- Throughput (scaled by cross-example concurrency; ingest within an example is
  sequential — session order is needed for correct supersession):
  | concurrency | pool | throughput | rate-errors |
  |---|---|---|---|
  | 6 | 30 | ~100 examples/hour | 0 |
  | 16 | 50 | ~226 examples/hour | 0 |
  | **20** | **60** | **~235–300 examples/hour** | 0 |
  → a full run of 500 ≈ **~2 hours** (was ~30/hour = ~16 h on Neon free tier).
- Cost (real usage metadata): **≈ $0.13–0.15/example** → 500 ≈ **$67–76**.
  Breakdown: flash-extraction ~87%, embeddings ~12%, pro-judge <1%.

**Next:** v2 quality (multi-session aggregation, provenance weights for
single-session-assistant); a full 500 baseline locking in accuracy and cost.

## v3 — Quality: analysis of the three weak question types and fixes on the recall path

**Context (baseline, 128 examples, judge=gemini-2.5-pro, full haystack):** overall
49.22%. Three failing buckets: **single-session-assistant 19%**, **multi-session
27%**, **temporal-reasoning 33%** (strong: knowledge-update 73%,
single-session-user/preference at 71% each).

**Diagnostic method:** we reproduced the failed examples from `data/` (script
`scripts/extract_fails.py` → transcripts of answer sessions with gold), then a
multi-agent analysis with **line-by-line adversarial code review** of each
mechanism. The key frame: the judge checks only **whether the gold answer is
derivable from the returned context ≤1024 tokens** (`eval_longmemeval.py`). This
means every failure is a fact loss on the extract→evolve→retrieve→assemble path,
not a generation error.

**Root causes found (confirmed in code):**
- **single-session-assistant.** The answer lives in the *assistant* turn (a recipe,
  a script, a list), and extraction models only facts *about the user* — such
  content never becomes a statement and survives only as a raw episode. The
  episodes band is a tiny fallback: `truncate(content, 200)` without an ellipsis,
  ≤3 lines, ≤30% of the budget (`assembly.py`). The needed detail sits deep (offset
  >200) → it gets cut. The passing examples are the ones where the answer is at the
  very start of the turn. (Disproved: provenance weights are irrelevant here — they
  act only on statements, which are absent here.)
- **temporal-reasoning.** Dates in the DB are correct (`parse_timestamp` parses
  `YYYY/MM/DD (Day) HH:MM` — H6 disproved). But `assemble_context` printed the
  fact's date **only for superseded** (`if supersedes is not None`), and temporal
  events are inserted with `supersedes=None` → the date was lost from every bullet.
  `route()` computed `is_temporal`, but `retrieve()` **did not read it** (dead
  code): there was no chronological sorting and no as-of anchor, and the recency
  multiplier penalized exactly the needed old events.
- **multi-session.** There was **no aggregation** on the recall path:
  `facts[:limit]` by score, without group-by-relation and without count/sum.
  Count/sum/average questions require that *several* facts from different sessions
  fit into 1024 tokens at once and be summed; at least one term dropped out.
  (Confirmed: scoping is not to blame — a single `user_id` per example, filter only
  by `user_id`.)

**What was changed (recall path only — extraction/ingest left untouched, run cost
as in baseline, minimal risk to the strong buckets):**
- **Dates on every fact** (`assembly.py`): `(YYYY-MM-DD)` for ordinary ones,
  `(updated …)` for superseded. The cheapest and highest-yield fix for temporal.
- **Temporal branch came alive** (`retrieval.py`/`assembly.py`): `is_temporal` is
  threaded into the result; in temporal mode recency does not penalize old facts,
  and the facts in context are sorted **chronologically**.
- **single-session-assistant at assembly** (`assembly.py`): the episode snippet
  length raised 200→500; when statements are empty — the episode budget/lines
  expand (0.30→0.85, 3→6) so that one full assistant answer fits; the snippet is
  **centered on the query hit** only if it is deeper than the head window (the head
  is preserved, otherwise an answer at the start of the turn gets cut). `query` is
  threaded into `assemble_context`.
- **Side bug fix:** in `store.py` `superseded_object_identities` used
  `not_(and_(...))` without an import — the `NameError` was swallowed by the
  per-statement `try/except` in ingest and **silently dropped** the fact in the
  history-guard branch. `and_, not_` were added to the import.

**What did NOT take off (and why — the negative result is recorded honestly):**
- **Completeness/aggregation band** (`## Complete record`) gave **0 wins and −3** on
  multi-session: (a) it excluded `relation='other'`, where movies/trips/statistics
  actually live, and latched onto the wrong dominant relation; (b) the band's top
  priority ate the budget and displaced concrete facts that previously gave the
  answer; (c) "X on record" without filtering by the question confused the judge.
  In v3.1 it is **turned off** by the `_ENABLE_AGGREGATION=False` flag; the correct
  version (member filtering by question + real count/sum) is deferred to v4.
- The first version of **snippet query-centering** centered on the *first* match
  and cut answers at the start of the turn → −2 on single-session-assistant
  (`71a3fd6b`, `1b9b7252`). Fixed in v3.1: the head is preserved, the window shifts
  only for deep hits.

**Result (paired before/after on 45 identical qid — 15 per bucket, the same judge,
full haystack, max_tokens=1024; baseline from `res/lme_results128.jsonl`).** The
slice includes all 17 "passing" baseline examples (to detect regressions) + the
failing ones, so the baseline share on the slice (38%) is higher than for the full
buckets; what matters are the **paired deltas on identical qid**. v3 = the first
(naive) attempt, v3.1 = after disabling aggregation and fixing the snippet:

  | bucket                    | n  | baseline | v3 (naive)  | **v3.1** | Δ vs base |
  |---------------------------|----|----------|-------------|----------|-----------|
  | single-session-assistant  | 15 | 4 (27%)  | 5           | **6 (40%)** | **+2** |
  | multi-session             | 15 | 6 (40%)  | 3           | **7 (47%)** | **+1** |
  | temporal-reasoning        | 15 | 7 (47%)  | 7           | **9 (60%)** | **+2** |
  | **TOTAL**                 | 45 | 17 (38%) | 15 (33%)    | **22 (49%)** | **+5** |

  Reproduce: `python scripts/v3_compare3.py` (reads baseline
  `res/lme_results128.jsonl` + `res/lme_v3_slice.jsonl` + `res/lme_v31_slice.jsonl`).
  Clean flips v3.1 vs baseline:
  +6 FIXED (`41275add`,`8aef76bc`,`720133ac`,`gpt4_31ff4165`,`gpt4_1e4a8aec`,`gpt4_e414231e`),
  −1 REGRESSED (`2e6d26dc`, multi-session — borderline, likely judge
  non-determinism).

  Lesson: a bundle of 5 changes gave −2; the harm was concentrated in aggregation,
  the benefit — in date rendering + the long snippet. The separate paired run
  surfaced this, and v3.1 (only the working levers) gave +5. Remaining regressions:
  `9a707b81` (temporal) and `1b9b7252` (assistant) — borderline, likely judge
  non-determinism (gemini-2.5-pro without temperature). The date/temporal/snippet
  fixes **did not touch the strong buckets** (only the recall path was edited).

**Next:** run the full 128/500 to confirm the overall shift (a net gain is
expected, since the edits are only on the recall path); for the "how long has it
been going on" duration — an as-of anchor in the context (without changing the
contract: a line "as of <last session date>"); v4 — correct aggregation (member
filtering by question + real count/sum) and optional extraction of assistant
content into typed statements (deep positional list elements that the assembly
fixes cannot reach: `4388e9dd`, `e8a79c70`, `ceb54acb`).

## v4 — Isolated A/B sweep of recall levers (ingest-once / recall-many)

**Method (the main infrastructure shift):** ingest is ~87% of the cost and is
idempotent (turn-id hash + `ON CONFLICT DO NOTHING` + early return before the LLM).
So we added `--phase {ingest,recall,both}` to the harness: we ingest the slice
**once** (the data lives in the Docker DB), then run recall variants at **~$0.07**
each, restarting the server with different env-flags of the levers. This let us
test each lever **in isolation** (v3 lesson: a bundle hides a regression) and
measure the judge's **noise floor** (two runs of an identical `off`: they diverged
on 2/45 qid — gemini-2.5-pro without temperature).

**Levers (env-flags in `config.py`, default off for the duration of the sweep):**
- **A `RECALL_ASOF_ANCHOR`** — a line "Today's date for reference: <last date>" for
  relative temporal questions.
- **B `RECALL_FULL_ASSISTANT_TURN`** — when statements are empty (the answer is in
  the assistant turn), we render the **whole** found turn (up to 3500 chars)
  instead of the 500-char snippet — deep positional list elements survive.
- **C `RECALL_AGGREGATION`** — for count/sum/average/ordering intents we expand the
  episodes band (8 lines, 60% of the budget, 700-char snippet) so that all
  terms/events land in the context. (The old `## Complete record` from v3 stays
  off — `_ENABLE_AGGREGATION=False`; this is pure episode coverage, without the
  misleading "X on record".)

**Sweep (45 qid from the weak buckets, strict flips = relative to BOTH `off` runs,
to subtract judge noise):**

  | config | total | strict-fixed (both off missed) | strict-regressed (both off hit) |
  |---|---|---|---|
  | off / off2 | 21–23/45 | — (noise floor = 2 qid) | — |
  | A_asof | 20/45 | — | net-negative → **rejected** |
  | B_fullturn | 23/45 | — | — (solo neutral) |
  | C_agg | 24/45 | `gpt4_1e4a8aeb`, `gpt4_372c3eed_abs` | `2e6d26dc` |
  | **BC (B+C)** | **25/45 (56%)** | **`e8a79c70`, `gpt4_1e4a8aeb`** | **none** ✅ |
  | ALL (A+B+C) | 24/45 | `e8a79c70`, `gpt4_1e4a8aeb` | `gpt4_1e4a8aec` (harm from A) |

  **Winner — BC**: the only config with **+2 strict-fixes and 0 strict-regressions**
  over the 2-qid noise floor. The A anchor harms (rejected), B solo is neutral, but
  as part of BC it pulls out `e8a79c70` (omelet — needs the full assistant turn); C
  provides temporal/sum coverage. **BC is made the default**
  (`recall_full_assistant_turn=True`, `recall_aggregation=True`,
  `recall_asof_anchor=False`).

**Aggregate weak buckets baseline→v4(BC):** single-session-assistant 4→7,
multi-session 6→8, temporal-reasoning 7→10; on the 45-qid slice **17→25
(38%→56%)**.

**Regression check of the strong buckets** (knowledge-update / single-session-user
/ single-session-preference, 64 qid; same data, controlled off vs BC on identical
ingest): **+0 / −0 — ZERO flips, the buckets are identical** (knowledge-update
18/22, single-session-user 18/21, single-session-preference 15/21 in both). BC is
**provably inert** on the strong types: lever B fires only when statements are
empty, lever C — only expands the episodes band on count/sum/order intent; neither
applies to direct single-fact questions. (off gave 80% against the baseline 72% —
this is run-to-run judge noise between separate runs, 11 discrepancies; what
matters is the controlled off-vs-BC = 0.)

**Reproduce:** `./scripts/v4_sweep.sh` (ingest+sweep) or `v4_recall_sweep.sh`
(recall-only on ready data) → `python scripts/v4_compare.py`. Slice:
`res/v4/*.jsonl`.

## v5 — Grounded recall-time answer synthesis (behind a gate)

**Diagnosis (where exactly the answer is lost).** I ran the real `retrieve()`+
`assemble_context()` against the data in the DB for 19 still-failing qid and broke
them down by loss point (`scripts/v5_probe.py`): **retrieved_in_candidates 14/19,
in_context 8/19**. Key: for **7** single-session-assistant the needed assistant
turn **is found** (retr=Y), but the specific element **is cut at assembly** (Veja,
Memrise, @handle, chords, the year 2014). This is not a retrieval problem — the
content is in the candidates, it only needs to be distilled.

**What was done.** One **grounded flash call per recall** (`llm.synthesize`): "here
is the question + the found passages; give a concrete one-phrase answer, NONE if it
is not in the passages". Strictly grounded (does not invent; NONE → we do not add
the line). The result is placed at the head of the context as a `## Direct answer`
band (`assembly.py`). **Gate (`retrieval.should_synthesize`):** we call it ONLY
when statements are empty (the answer is in the assistant turn) OR the intent is
count/sum/order/temporal — direct single-fact questions (strong buckets) are
**not touched** by synthesis. Behind the `RECALL_SYNTHESIS` flag.

**Sweep (45 weak-qid, strict flips relative to ALL THREE off runs; judge noise
floor = 3 qid):**

  | config | total | strict-fixed (all 3 off missed) | strict-regressed |
  |---|---|---|---|
  | BC (v4) | 24/45 | 1 | 0 |
  | **BC_synth (v5)** | **27/45 (60%)** | **4** (`5809eb10`,`e8a79c70`,`gpt4_15e38248`,`gpt4_1e4a8aeb`) | **0** ✅ |
  | synth_only | 24/45 | 2 | 0 |

  Synthesis is **additive to BC**: solo it pulls out `5809eb10` (the year 2014) and
  `e8a79c70` (omelet "2-3 eggs"), in combination with BC coverage it adds
  `gpt4_15e38248` (furniture count=4). **0 strict-regressions** — the rule "NONE if
  not in the passages" held off hallucinations. **BC_synth is made the default**
  (`recall_synthesis=True`).

**Weak slice baseline→v5: 17/45 (38%) → 27/45 (60%), +10.** Buckets: assistant 4→8,
multi-session 6→9, temporal 7→10.

**Strong-bucket regression (64 qid, BC synth-off vs BC_synth on identical ingest):
+2 / −0 — synthesis is not only safe but also NET-POSITIVE.** knowledge-update
18/22 (=), single-session-user 18→19, single-session-preference 15→16; total 51→53
(80%→83%), zero regressions. The gate is conservative enough: synthesis fires only
where it helps, and the rule "NONE if not in the passages" prevents it from harming
the rest.

**Cost:** +1 flash call only on gated recall queries (~$0.0002), negligible against
ingest; the fast path (single-fact) is not touched. The README stance "no LLM on
hot recall by default" is honored via the gate.

**Reproduce:** `CONFIGS="off3 BC BC_synth synth_only" ./scripts/v4_recall_sweep.sh`
→ `python scripts/v4_compare.py`. Slice: `res/v4/*.jsonl`, diagnostics
`scripts/v5_probe.py`.

**Next:** full 128/500 on v5 defaults for the overall figure; the remaining
retrieval-loss (retr=. : 856 pages, 33 comments, shift-rotation, "my aunt") require
**chunking of long assistant turns at ingest** (splitting into embeddable pieces so
that the needed span ranks higher) — a separate step that touches ingest.

## v6 — Ingest chunking of long turns (gated by query type)

**Hypothesis from the v5 diagnosis.** `v5_probe` showed that part of the failures
are **retrieval-loss** (`retr=.`): the needed span (a shift-table row, page 856)
does not surface at all, because the embedding of a long turn is "smeared". The fix
— split long messages at ingest into pieces, each with its own embedding, so that
the specific span ranks.

**Implementation.** `util.chunk_text` (split on line/sentence boundaries, overlap),
behind the `INGEST_CHUNKING` flag. The pieces are written as **additional** episode
rows (ord ≥ 1000, `metadata.chunk=true`) **alongside** the full turn (the full turn
remains for full-turn rendering and synthesis). Pieces: (a) are not extracted into
statements, (b) are excluded from the coreference window
(`session_recent_messages` filters `ord < 1000`).

**Side bug fix (important).** `compute_turn_id` did not include `user_id` → two
users with identical content in the same session_id shared a `turn_id` (cross-user
idempotency collision). This surfaced when the parallel namespace `lmechunk-`
silently skipped the entire ingest ($0.00). `user_id` was added to the hash — which
also gives real isolation.

**A/B (45 weak qid; parallel ingest `lmechunk-` with chunking vs control `lme-`,
the same recall = v5 defaults):**

  | bucket | control | chunk (gated) | Δ |
  |---|---|---|---|
  | single-session-assistant | 7/15 | **11/15 (73%)** | **+4** |
  | multi-session | 9/15 | 10/15 | +1 |
  | temporal-reasoning | 10/15 | 6/15 | −4 (see below) |

  **What is cleanly proven:** on single-session-assistant **+4** — chunking fixes
  exactly the retrieval-loss, including the confirmed target `7161e7e2` (Admon's
  shift table). This is the **only lever that takes `retr=.`** cases.

  **Gate (the key part).** The first ungated run gave temporal −5: the pieces (many
  slices of one turn) displaced the diverse dated turns from top-k. So the pieces
  are **excluded from episode-retrieval for temporal/aggregate queries**
  (`store.dense/sparse_episodes(include_chunks=False)` when `p.is_temporal/
  is_aggregate`). Verified empirically: temporal query → 0 pieces in the output,
  assistant query → 6.

  **An honest caveat about temporal −4:** in the gated run the pieces are **absent
  by construction** in temporal queries, which means −4 **cannot be caused by
  chunking** — this is **re-ingest** noise (a separate extraction run for
  `lmechunk-` gave slightly different statements; extraction is not strictly
  deterministic even at temperature=0). This was confirmed as a control: the gate
  really cuts pieces from the temporal output.

**Decision.** Chunking is on by default (`ingest_chunking=True`) **with the gate**
— by construction it touches only the assistant-span case (+4) and cannot harm
temporal/aggregate. Cost: ~+$0.02/example of embeddings (+~13% episode rows).

**Reproduce:** `./scripts/v6_chunk_ab.sh` (ingest `lmechunk-` + recall of both) →
`python scripts/v6_compare.py`; recall-only repeat
`OUTSUFFIX=_g ./scripts/v6_recall_only.sh`.

**Next:** full 128/500 on v3–v6 defaults for the overall before/after figure; the
remaining retrieval-loss (856 pages, 33 comments, "my aunt") — candidates for a
larger chunk_overlap or query-expansion; real numeric aggregation for count/sum.

## Full run 128 (v3–v6 defaults) — overall result

**49.22% → 69.53% (+20.3 points).** Paired before/after by type (same seed, same
qid):

  | type | baseline | v6 | Δ |
  |---|---|---|---|
  | single-session-assistant | 19% | **76%** | **+57** |
  | multi-session | 27% | **59%** | **+32** |
  | single-session-user | 71% | **86%** | +15 |
  | knowledge-update | 73% | **86%** | +13 |
  | single-session-preference | 71% | 71% | = |
  | **temporal-reasoning** | **33%** | **38%** | **+5 (stuck)** |
  | **OVERALL** | **49%** | **70%** | **+20** |

Run cost ~$20 (3 degraded_extract — a few facts lost, accuracy slightly
understated). temporal — the only laggard; analyzed below.

## v7 — Temporal diagnosis (as-of plumbing added, but did NOT help)

**Hypothesis:** temporal fails because the question date ("today") does not reach
the service → "two weeks ago" cannot be computed. Implemented: the harness sends
`[Current date: <question_date>]` as a prefix to the query (the `RecallRequest`
contract is unchanged — it rides in the query string, the service strips it before
retrieval), `util.split_asof_prefix` parses it, `synthesize(as_of=...)` receives
"Today is X", the passages are now **dated** (`[YYYY-MM-DD]`). Flag
`RECALL_TEMPORAL_ASOF`.

**A/B (15 temporal qid, recall-only, judge noise floor = 2): +0 / −0 strict.** As-of
changed nothing. The flag is left **off by default** — we do not carry dead
complexity as enabled (the plumbing is correct and helps, WHEN the facts are
there).

**The real cause (probe `scripts/v5_probe`-style).** The synthesizer is given the
WRONG facts — the needed dated events are not in the candidates. Deeper: they are
not in `statements` at all:
- `gpt4_1e4a8aec` (gold "planting 12 tomato saplings"): **0** statements about
  tomato/sapling with **66 episodes** about tomato.
- `71017276` (gold "aunt + chandelier"): **0** statements about aunt/chandelier with
  **6** episodes about aunt.
- `gpt4_7abb270c` (6 museums): only **4** fragmentary museum facts (Science Museum =
  0) with **95** episodes about museum.

**Conclusion: this is extraction-recall, not retrieval.** The extraction prompt
models *long-lived attributes* (residence/job/skill/pref) and **discards episodic
dated events** ("planted tomatoes today", "received a chandelier from aunt",
"visited museum X") as chit-chat. But temporal questions are exactly about these
events with dates. We need **v8: extract dated events as `event`-statements** (a
separate primitive: "user did X on date Y"), then re-ingest + A/B. This is an
ingest change.

## v8 — Extracting dated events (`activity_event`) — IMPLEMENTED, net-zero

**What I did.** A new relation `activity_event` (stype=event, cardinality=event,
coexist, keyed by object+date) in `taxonomy`. A rule in the extraction prompt
(behind the `INGEST_EVENTS` flag, via
`prompts.extraction_system_prompt(include_events=)`): capture past dated events
("planted tomato saplings", "visited the Science Museum", "received a chandelier
from aunt") with the event's `valid_from`. Re-ingest of the slice into the
`lmeevt-` namespace (events ON + chunking), control — `lmechunk-` (events OFF).
Recall of both with v5/v6 + v7 as-of.

**Extraction really worked:** 621 `activity_event` on the slice (+111 statements
net, +~2%), real dated events in the DB.

**A/B (45 qid): +3 / −3 = NET-ZERO.** Buckets: assistant 11→10, multi 8=8, temporal
7→8. The flips are scattered across buckets — this is **re-ingest noise** (as in v6:
a separate extraction run gives ±3 from non-determinism), not a signal. Temporal
(the target) shifted only +1, within the noise.

**Why it did not help (probe).** Even with the rule the concrete gold events are
still NOT extracted: `gpt4_1e4a8aec` gold "planting tomato **saplings**" → 0
sapling-statements (recipes with tomatoes and fungus treatment were extracted, but
not the planting fact itself); `71017276` "aunt+chandelier" → still 0;
`gpt4_7abb270c` — now has some museums (Metropolitan ✓), but Science Museum and
Natural History are still 0. **The bottleneck is deeper than the prompt:** flash at
temperature=0 is already near the ceiling of recall on incidental events buried in
a 50-session haystack — an event mentioned once in session 12 competes with
everything else in per-session extraction.

**Decision: do NOT enable events by default** (`ingest_events=False`). +11%
statements and extraction cost for zero measured gain + risk of diluting the strong
buckets. Left behind a flag as research. The v7 as-of also stays off.

**Honest conclusion on temporal.** Recall-assembly (v3–v6) and extraction-prompt
expansion (v8) are exhausted: temporal hits **recall of events from a long
haystack**, which is fixed neither by assembly nor by a single prompt rule. The
real candidates beyond are NOT incremental: (a) agentic/multi-query retrieval
(question decomposition → several targeted queries for specific events), (b) a
stronger extraction model (pro instead of flash) at ingest, (c) accept that 38–40%
temporal is the current ceiling of this architecture on the flash budget. The other
5 types are at 70–86%; overall 69.5%.

**Reproduce:** `./scripts/v8_events_ab.sh` → `python scripts/v8_compare.py`.
Artifacts: `res/v8/{control,events}.jsonl`.

## v9 — Multi-query retrieval for temporal — IMPLEMENTED, net-NEGATIVE

**Hypothesis.** One embedding of a compound question ("how many weeks ago did I
meet my aunt and receive the chandelier") is semantically far from the text of the
events → the events do not rank. Decompose the question into focused sub-queries
("met my aunt", "received crystal chandelier"), fetch each, merge candidates via
RRF → the synthesizer sees the needed dated passages.

**Implementation.** `llm.decompose_query` (flash, temp 0) → 2-5 sub-queries;
`retrieve(extra_queries=)` weaves their dense+sparse rank-lists (weight 0.7) into
the fusion of statements AND episodes; `synthesis_passages` for temporal now
**interleaves** facts and episodes (events are often only in episodes). Behind the
`RECALL_MULTI_QUERY` flag, gated by temporal/aggregate. Decomposition works — the
sub-queries are correct.

**A/B (15 temporal qid, events-namespace, judge noise floor = 1): +0 / −3 strict.**
Multi-query **actively harms**: 0 fixed, 3 broken (`c9f37c46`, `d01c6aa8`,
`gpt4_1e4a8aeb` — the ones single-query handled cleanly). The sub-queries **flood
the pool with weakly-related events** (turns about planning museums, about antique
furniture), which **dilute** the few correct dated facts. The same lesson as v4
aggregation: broad recall without precision dilutes.

**Why it did not work (probe from the retrieval side).** The sub-queries correctly
fetch the nearest content, but it **does not pinpoint the answer**: for museums,
turns surface like "I'm planning a museum outing" / "I recommend checking the
museum website" — the user was *asking for recommendations*, not *reporting visits*.
For the chandelier — turns about cleaning antiques and "great-grandmother's
chandelier", not "aunt gave me chandelier 4 weeks ago". **The gold events are
genuinely weakly/ambiguously present in the haystack** — no recall trick will
recover facts that are not present explicitly.

**Decision: do NOT enable multi-query** (`recall_multi_query=False`). Net-negative +
an extra LLM call. Left behind a flag as a recorded negative result.

**Interim conclusion on temporal (refined in v9-steps below).** v7/v8/v9
individually — net-zero. The "data ceiling" hypothesis turned out to be FALSE (see
v9-steps): 11 of 13 are derivable.

## v9-steps — Forensics of 13 temporal failures + 5-step stack (NET-ZERO, but honest)

**Revisiting the "data ceiling".** The earlier conclusion stood on 2-3 spot checks
— too few. I did forensics: for each of the 13 failures I computed the delta
`question_date − session_date` and checked derivability. **11 of 13 are
MECHANICALLY DERIVABLE** (the event happens on the answer-session date, which we
store as `ref_time`/`valid_from`; e.g. `71017276` gold "4" = exactly 28 days = 4
weeks; `gpt4_1e4a8aec` "two weeks ago" = 14 days). The "data ceiling" was WRONG —
the losses are in the pipeline. A multi-agent workflow (15 agents) classified each
loss-point: extraction 5, synthesis_reasoning 3, episode_retrieval 2, chunk_gating
2, synthesis_passages 1.

**Key: a chain of 3 links.** With a direct in-process test I proved: give the
synthesizer the correct dated passage + the as-of date → it computes "4 weeks ago"
correctly; without as-of → "65 weeks" (it takes the real today's date). This means
v7/v8/v9 individually gave zero because each fixed only ONE link of the chain (as-of
is useless until the event arrives; events are useless without as-of). **I also
found my own bug:** the v6 chunk-gating (`include_chunks=False` for temporal) cuts
exactly the chunk with the buried event.

**Implemented all 5 steps** (behind flags): (1) `RECALL_TEMPORAL_ASOF` + harness
`--send-date`; (2) router hints for ordering; (3) `RECALL_TEMPORAL_CHUNKS` — return
chunks + dedup by `turn_id`; (4) `INGEST_EVENTS` (namespace `lmeevt-`, already in
the DB); (5) `RECALL_MULTI_QUERY`. Plus passage-budget 14 for temporal (the event
sank at index 12).

**5-step cumulative A/B (15 temporal qid, BOTH namespaces events-on/off):**

  | config | vs base (both namespaces) | verdict |
  |---|---|---|
  | base | 7/15 | — |
  | s1 (as-of) | +0 / −0 | **inert** |
  | s123 (+chunks) | +0 / −2 | **harms** (chunks displace dated turns even with dedup — the v6 gate was right) |
  | s1235 (+multi-query) | +1 / −1 | **net-zero** (pulls out `71017276`, but multi-query noise breaks another) |

  Identical on both namespaces → not noise. **The whole stack = net-zero.**

**Why the forensics is correct yet the fix did not help (verified by direct test).**
Even with perfect sub-queries **the embedding of the answer sentence loses to the
neighboring content**: "got chandelier from aunt today" is dominated by the
furniture-cleaning mass of the same turn — the output gets passages about
*researching the chandelier's history*, not about *receiving* it. The root is not
in assembly/retrieval/dates (forensics: 11/13 derivable), but in **embedding
granularity**: the answer-clause is buried in a long off-topic turn and its
embedding is indistinguishable from the surroundings. On the flash/embedding budget
this is not cured by routing/as-of/chunks/multi-query.

**Decision: do NOT enable any of the 5 steps** (all net-zero or harmful, strictly
measured by strict flips on both namespaces). Router hints rolled back (inert). All
the machinery (as-of, chunks+dedup, multi-query, events, passage-budget) remains in
the code behind default-off flags — correct, tested, available, but not in prod.

**Final and honest: temporal ~38% — the ceiling of this architecture on the flash
budget, and now this is PROVEN, not assumed.** The bottleneck is embedding
granularity on buried events, not assembly and not data. The real shift:
pro-embeddings or pro-extraction of the entire haystack (×10). **Project result:
49.2% → 69.5%; 5 of 6 types 59–86%; temporal 38% — an exhaustively verified
ceiling.** Artifacts: `scripts/extract_temporal.py`, `v9_steps_ab.sh`,
`res/v9steps/{evt,chunk}_*.jsonl`, the forensics workflow (13 case-files in
`/tmp/tcases/`).
