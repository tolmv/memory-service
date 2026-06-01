"""LongMemEval harness.

Ingests each example's full haystack via POST /turns (chronological), probes POST
/recall with the question, and uses gemini-2.5-pro as an LLM judge to decide whether
the gold answer is derivable from the returned context. Reports per-question-type
accuracy — the same QA-accuracy metric the LongMemEval authors use.

Run against a live service:
    poetry run uvicorn src.main:app --port 8080      # in one terminal
    poetry run python scripts/eval_longmemeval.py    # in another (all 500, full haystack)

Checkpoint/resume: every completed example is appended to --out (JSONL). Re-running
with the same --out skips already-judged question_ids, so an interrupted full run
continues where it stopped instead of restarting. The final report aggregates the
whole file.

Cost note: ingestion dominates — the full haystack is ~tens of sessions per example,
one extraction call per session. The author-style run is all 500 with no session cap.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

import httpx
from dotenv import load_dotenv

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lme_loader import example_turns, load_dataset  # noqa: E402
from report import print_report  # noqa: E402

from src.usage import estimate_cost  # noqa: E402

load_dotenv()

# Judge-model token usage, accumulated across all judge() calls in this run.
_JUDGE_USAGE: dict[str, dict[str, int]] = {}

JUDGE_PROMPT = """You are grading a memory system.

QUESTION: {question}

GOLD ANSWER: {gold}

CONTEXT RETRIEVED BY THE SYSTEM:
\"\"\"
{context}
\"\"\"

Can the gold answer be derived from the context above? Consider it correct if the
context contains the key fact(s) needed to answer, even if phrased differently.
Reply with exactly one word: "yes" or "no"."""


def stratified_sample(data: list[dict], n: int, types: set[str] | None, seed: int) -> list[dict]:
    rng = random.Random(seed)
    by_type: dict[str, list[dict]] = defaultdict(list)
    for ex in data:
        qt = ex.get("question_type", "unknown")
        if types and qt not in types:
            continue
        by_type[qt].append(ex)
    for lst in by_type.values():
        rng.shuffle(lst)
    if n <= 0:
        return [ex for lst in by_type.values() for ex in lst]
    # round-robin across types for balance
    out: list[dict] = []
    keys = sorted(by_type)
    idx = {k: 0 for k in keys}
    while len(out) < n and any(idx[k] < len(by_type[k]) for k in keys):
        for k in keys:
            if idx[k] < len(by_type[k]):
                out.append(by_type[k][idx[k]])
                idx[k] += 1
                if len(out) >= n:
                    break
    return out


async def judge(genai_client, model: str, question: str, gold: str, context: str) -> bool:
    if not context.strip():
        return False
    if genai_client is None:
        # No key: degrade to substring containment of the gold answer.
        return gold.lower() in context.lower()
    prompt = JUDGE_PROMPT.format(question=question, gold=gold, context=context[:8000])
    try:
        resp = await genai_client.aio.models.generate_content(model=model, contents=prompt)
        _record_judge_usage(model, resp)
        text = (resp.text or "").strip().lower()
        return text.startswith("y")
    except Exception as exc:  # pragma: no cover
        print(f"  [judge error] {exc}")
        return gold.lower() in context.lower()


def _record_judge_usage(model: str, resp) -> None:
    try:
        um = getattr(resp, "usage_metadata", None)
        if um is None:
            return
        u = _JUDGE_USAGE.setdefault(model, {"calls": 0, "input_tokens": 0, "output_tokens": 0})
        u["calls"] += 1
        u["input_tokens"] += int(getattr(um, "prompt_token_count", 0) or 0)
        u["output_tokens"] += int(getattr(um, "candidates_token_count", 0) or 0)
    except Exception:
        pass


async def _ingest_with_retry(client, payload, qid, retries=4):
    """POST /turns with backoff so a transient blip doesn't silently drop a
    session's facts (which would understate accuracy)."""
    delay = 2.0
    for attempt in range(retries):
        try:
            r = await client.post("/turns", json=payload)
            if r.status_code == 201:
                return True
            if r.status_code < 500:
                print(f"  [{qid}] turn rejected {r.status_code}: {r.text[:160]}")
                return False
        except Exception as exc:
            if attempt == retries - 1:
                print(f"  [{qid}] turn error after {retries} tries: {exc}")
                return False
        await asyncio.sleep(delay)
        delay *= 2
    return False


def _load_done(out_path):
    """Read prior results so a resumed run skips already-judged examples."""
    done = {}
    if not out_path.exists():
        return done
    for line in out_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
            done[rec["question_id"]] = rec
        except Exception:
            continue
    return done


async def run_example(client, genai_client, ex, args, sem, out_lock, out_path, counter) -> dict:
    qid = ex["question_id"]
    user_id = f"{getattr(args, 'user_prefix', 'lme-')}{qid}"
    qtype = ex.get("question_type", "unknown")
    # phase: "both" (delete+ingest+recall+judge), "ingest" (delete+ingest only, keep
    # data), "recall" (recall+judge against ALREADY-ingested data — for cheap
    # recall-only A/B sweeps where ingest, the 87% cost, is paid once).
    phase = getattr(args, "phase", "both")
    async with sem:
        try:
            if phase in ("both", "ingest"):
                await client.delete(f"/users/{user_id}")
                for turn in example_turns(ex, max_sessions=args.max_sessions):
                    await _ingest_with_retry(
                        client,
                        {
                            "session_id": turn["session_id"],
                            "user_id": user_id,
                            "messages": turn["messages"],
                            "timestamp": turn["timestamp"],
                            "metadata": {},
                        },
                        qid,
                    )

            if phase == "ingest":
                correct = None
            else:
                # v7: a real agent calling a memory service knows the current date;
                # LongMemEval ships it as question_date. Pass it via a query prefix the
                # service strips before retrieval (contract shape unchanged).
                rquery = ex["question"]
                if getattr(args, "send_date", False) and ex.get("question_date"):
                    rquery = f"[Current date: {ex['question_date']}] {rquery}"
                r = await client.post(
                    "/recall",
                    json={
                        "query": rquery,
                        "session_id": f"q-{qid}",
                        "user_id": user_id,
                        "max_tokens": args.max_tokens,
                    },
                )
                context = r.json().get("context", "") if r.status_code == 200 else ""
                correct = await judge(
                    genai_client, args.judge_model, ex["question"], str(ex.get("answer", "")), context
                )
        except Exception as exc:  # pragma: no cover
            print(f"  [{qid}] error: {exc}")
            correct = None if phase == "ingest" else False
        finally:
            if args.cleanup and phase != "ingest":
                try:
                    await client.delete(f"/users/{user_id}")
                except Exception:
                    pass

    if phase == "ingest":
        rec = {"question_id": qid, "ingested": True}
    else:
        rec = {"question_type": qtype, "correct": bool(correct), "question_id": qid}
    # Checkpoint immediately so progress survives interruption.
    async with out_lock:
        with out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        counter["done"] += 1
        done_n, total_n = counter["done"], counter["total"]
    if phase == "ingest":
        print(f"  [{done_n}/{total_n}] INGESTED [{qtype}] {qid}")
    else:
        mark = "OK " if correct else "MISS"
        print(f"  [{done_n}/{total_n}] {mark} [{qtype}] {qid}")
    return rec


async def main_async(args) -> None:
    data = load_dataset(args.data)
    if args.ids_file:
        wanted = [
            ln.strip()
            for ln in Path(args.ids_file).read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        by_id = {ex["question_id"]: ex for ex in data}
        sample = [by_id[q] for q in wanted if q in by_id]
        missing = [q for q in wanted if q not in by_id]
        if missing:
            print(f"  WARNING: {len(missing)} ids from {args.ids_file} not in dataset: {missing[:5]}…")
    else:
        types = set(t.strip() for t in args.types.split(",") if t.strip()) or None
        sample = stratified_sample(data, args.sample, types, args.seed)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = _load_done(out_path) if args.resume else {}
    todo = [ex for ex in sample if ex["question_id"] not in done]

    cap = "full haystack" if args.max_sessions in (None, 0) else f"max {args.max_sessions} sessions/ex"
    print(
        f"LongMemEval: {len(sample)} selected, {len(done)} already done, "
        f"{len(todo)} to run (concurrency={args.concurrency}, {cap}). Checkpoint: {out_path}"
    )

    genai_client = None
    if os.getenv("GOOGLE_API_KEY"):
        from google import genai

        genai_client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))
    else:
        print("  WARNING: no GOOGLE_API_KEY — judge degrades to substring match")

    service_usage_before: dict = {}
    if todo:
        sem = asyncio.Semaphore(args.concurrency)
        out_lock = asyncio.Lock()
        counter = {"done": 0, "total": len(todo)}
        async with httpx.AsyncClient(base_url=args.base_url, timeout=600.0) as client:
            try:
                h = await client.get("/health")
                if h.status_code != 200:
                    print(f"Service not healthy at {args.base_url} ({h.status_code}). Is it running?")
                    return
            except Exception as exc:
                print(f"Cannot reach {args.base_url}: {exc}. Start the service first.")
                return

            # Snapshot service-side token usage so we can attribute only THIS run's cost.
            service_usage_before = await _fetch_service_usage(client)

            await asyncio.gather(
                *(
                    run_example(client, genai_client, ex, args, sem, out_lock, out_path, counter)
                    for ex in todo
                )
            )

            service_usage_after = await _fetch_service_usage(client)
            _report_cost(service_usage_before, service_usage_after, len(todo))

    all_records = list(_load_done(out_path).values())
    if args.phase == "ingest":
        print(f"\nIngest complete: {len(all_records)} users populated. Checkpoint: {out_path}")
        return
    print_report([r for r in all_records if "question_type" in r])
    print(f"\nResults file: {out_path}  ({len(all_records)} examples)")


async def _fetch_service_usage(client) -> dict:
    """Per-model token totals from the service's /admin/usage endpoint."""
    try:
        r = await client.get("/admin/usage")
        if r.status_code == 200:
            return r.json().get("per_model", {})
    except Exception:
        pass
    return {}


def _report_cost(before: dict, after: dict, n: int) -> None:
    """Combine service-side (ingest+embed) and harness-side (judge) token usage for
    this run and print an estimated-cost table."""
    combined: dict[str, dict[str, int]] = {}
    # Service usage delta (after - before) per model.
    for model, ua in after.items():
        ub = before.get(model, {})
        combined[model] = {
            "calls": ua.get("calls", 0) - ub.get("calls", 0),
            "input_tokens": ua.get("input_tokens", 0) - ub.get("input_tokens", 0),
            "output_tokens": ua.get("output_tokens", 0) - ub.get("output_tokens", 0),
        }
    # Judge usage (harness-side).
    for model, u in _JUDGE_USAGE.items():
        c = combined.setdefault(model, {"calls": 0, "input_tokens": 0, "output_tokens": 0})
        c["calls"] += u["calls"]
        c["input_tokens"] += u["input_tokens"]
        c["output_tokens"] += u["output_tokens"]

    cost = estimate_cost(combined)
    print("\n================ Token usage & cost (estimate) ================")
    print(f"{'model':<28}{'calls':>8}{'in_tok':>12}{'out_tok':>12}{'usd':>10}")
    print("-" * 70)
    for model, u in sorted(cost["per_model"].items()):
        print(f"{model:<28}{u['calls']:>8}{u['input_tokens']:>12}{u['output_tokens']:>12}{u['cost_usd']:>10.4f}")
    print("-" * 70)
    total = cost["total_cost_usd"]
    per_ex = total / n if n else 0.0
    print(f"{'TOTAL':<28}{cost['total_calls']:>8}{cost['total_input_tokens']:>12}"
          f"{cost['total_output_tokens']:>12}{total:>10.4f}")
    print(f"  ~${per_ex:.4f}/example   →  projected 500-example full run ≈ ${per_ex*500:.2f}")
    print("  (prices are configurable estimates; see DEFAULT_MODEL_PRICING in src/config.py)")
    # Degraded calls = LLM calls that failed even AFTER retries (data silently dropped).
    deg = {m: u for m, u in combined.items() if m.startswith("_degraded")}
    if deg:
        n_emb = deg.get("_degraded_embed", {}).get("calls", 0)
        n_ext = deg.get("_degraded_extract", {}).get("calls", 0)
        print(f"  ⚠ DEGRADED after retries: {n_ext} extraction, {n_emb} embedding calls "
              f"dropped data — accuracy may be understated. Lower --concurrency or raise "
              f"LLM_RETRY_ATTEMPTS.")
    else:
        print("  retries: no calls degraded after retry (clean run).")
    print("=" * 70)


def main() -> None:
    p = argparse.ArgumentParser(description="LongMemEval harness")
    p.add_argument("--base-url", default="http://localhost:8080")
    p.add_argument("--data", default="data/longmemeval_s_cleaned.json")
    p.add_argument("--sample", type=int, default=0, help="0 = all 500 (author-style)")
    p.add_argument("--types", default="", help="comma-separated question_type filter")
    p.add_argument(
        "--max-sessions", type=int, default=None,
        help="cap haystack sessions per example (default: no cap = full haystack)",
    )
    p.add_argument("--concurrency", type=int, default=20)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--judge-model", default="gemini-2.5-pro")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results/lme_results.jsonl", help="checkpoint JSONL (append + resume)")
    p.add_argument(
        "--ids-file", default="",
        help="run only the question_ids in this file (one per line); overrides --sample/--types "
        "for a paired before/after on identical examples",
    )
    p.add_argument("--no-resume", dest="resume", action="store_false", help="ignore existing --out file")
    p.add_argument("--no-cleanup", dest="cleanup", action="store_false")
    p.add_argument(
        "--phase", choices=["both", "ingest", "recall"], default="both",
        help="both=ingest+recall+judge (default); ingest=populate users and keep data; "
        "recall=judge against already-ingested data (cheap recall-only A/B sweeps)",
    )
    p.add_argument(
        "--user-prefix", default="lme-",
        help="user_id prefix (default 'lme-'). Use a distinct prefix to ingest a parallel "
        "namespace for a paired A/B (e.g. 'lmechunk-' for v6 chunked ingest)",
    )
    p.add_argument(
        "--send-date", action="store_true",
        help="prefix the recall query with '[Current date: <question_date>]' (v7 temporal "
        "as-of). The service strips it before retrieval; needs RECALL_TEMPORAL_ASOF=1",
    )
    p.set_defaults(cleanup=True, resume=True)
    args = p.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
