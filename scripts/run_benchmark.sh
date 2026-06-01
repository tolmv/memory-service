#!/usr/bin/env bash
#
# One-command LongMemEval runner.
#
# Boots the memory service (uvicorn) against the DB/keys in .env, waits for
# /health, runs the benchmark from data/, prints the per-question-type report,
# and shuts the service down afterwards. A timestamped copy of the output is
# saved under results/.
#
# Usage:
#   ./scripts/run_benchmark.sh                   # AUTHOR-STYLE: all 500, full haystack
#   ./scripts/run_benchmark.sh --sample 30       # a quick stratified subset
#   ./scripts/run_benchmark.sh --types temporal-reasoning,multi-session
#
# Defaults match how the LongMemEval authors run it: every question, the full
# haystack (no session cap), gemini-2.5-pro as judge. Any flags pass straight
# through to scripts/eval_longmemeval.py (--sample, --types, --max-sessions,
# --concurrency, --max-tokens, --judge-model, --seed, --out, --no-resume,
# --no-cleanup, --base-url, --data).
#
# Resumable: progress is checkpointed to results/lme_results.jsonl. If the run is
# interrupted, just run the same command again — it skips finished questions and
# continues. Pass --no-resume to start fresh.
#
# Cost note: ingestion dominates — the full haystack is ~tens of sessions per
# example, one LLM extraction call per session (~23k calls across all 500).

set -uo pipefail

# --- locate repo root (this script lives in scripts/) ---
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT_DIR"

PORT="${PORT:-8080}"
BASE_URL="http://localhost:${PORT}"
DATA="${DATA:-data/longmemeval_s_cleaned.json}"

# Defaults applied only if the user did NOT pass the corresponding flag.
# Author-style: all examples (--sample 0), full haystack (no --max-sessions cap).
ARGS=("$@")
have_flag() { for a in "${ARGS[@]:-}"; do [[ "$a" == "$1" ]] && return 0; done; return 1; }
have_flag --sample        || ARGS+=(--sample 0)
have_flag --concurrency   || ARGS+=(--concurrency 4)
have_flag --base-url      || ARGS+=(--base-url "$BASE_URL")
have_flag --data          || ARGS+=(--data "$DATA")
have_flag --out           || ARGS+=(--out results/lme_results.jsonl)

if [[ ! -f "$DATA" ]]; then
  echo "ERROR: benchmark data not found at $DATA" >&2
  exit 1
fi

mkdir -p results
STAMP="$(date +%Y%m%d-%H%M%S)"
LOG="results/benchmark-${STAMP}.log"

SERVER_PID=""
STARTED_SERVER=0

cleanup() {
  if [[ "$STARTED_SERVER" == "1" && -n "$SERVER_PID" ]]; then
    echo "Stopping service (pid $SERVER_PID)..."
    kill "$SERVER_PID" 2>/dev/null
    wait "$SERVER_PID" 2>/dev/null
  fi
}
trap cleanup EXIT INT TERM

# --- reuse an already-running service, else start one ---
if curl -sf "${BASE_URL}/health" >/dev/null 2>&1; then
  echo "Using already-running service at ${BASE_URL}"
else
  echo "Starting service on port ${PORT} ..."
  poetry run uvicorn src.main:app --host 0.0.0.0 --port "$PORT" > "results/server-${STAMP}.log" 2>&1 &
  SERVER_PID=$!
  STARTED_SERVER=1
  for i in $(seq 1 60); do
    if curl -sf "${BASE_URL}/health" >/dev/null 2>&1; then
      echo "Service healthy after ${i}s."
      break
    fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "ERROR: service process exited during startup. Tail of server log:" >&2
      tail -n 25 "results/server-${STAMP}.log" >&2
      exit 1
    fi
    sleep 1
  done
  if ! curl -sf "${BASE_URL}/health" >/dev/null 2>&1; then
    echo "ERROR: service did not become healthy in time. See results/server-${STAMP}.log" >&2
    exit 1
  fi
fi

echo "Running benchmark: poetry run python scripts/eval_longmemeval.py ${ARGS[*]}"
echo "Output is also being saved to ${LOG}"
echo

# Tee so the user sees live progress and we keep a copy.
poetry run python scripts/eval_longmemeval.py "${ARGS[@]}" 2>&1 | tee "$LOG"
STATUS=${PIPESTATUS[0]}

echo
echo "Saved full output to ${LOG}"
exit "$STATUS"
