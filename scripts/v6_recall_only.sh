#!/usr/bin/env bash
#
# v6 recall-only re-run (data already ingested): recall+judge the control (lme-) and
# chunk (lmechunk-) namespaces under v5 recall defaults. Use after a code change to the
# recall/chunk-gating path so we don't pay ingest again.
#
# Usage: OUTSUFFIX=g2 ./scripts/v6_recall_only.sh   (writes res/v6/control_g2.jsonl etc.)

set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT_DIR"

PORT="${PORT:-8080}"; BASE_URL="http://localhost:${PORT}"
IDS="${IDS:-res/v3_slice_ids.txt}"; CONC="${CONC:-12}"
OUTDIR="res/v6"; SUF="${OUTSUFFIX:-}"
mkdir -p "$OUTDIR" results
export DATABASE_URL="${DATABASE_URL:-postgresql://memory:memory@localhost:5433/memory}"
export DB_POOL_SIZE="${DB_POOL_SIZE:-60}"; export DB_MAX_OVERFLOW="${DB_MAX_OVERFLOW:-40}"
RECALL_ENV="RECALL_FULL_ASSISTANT_TURN=1 RECALL_AGGREGATION=1 RECALL_SYNTHESIS=1"

SERVER_PID=""
stop_server(){ if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then kill "$SERVER_PID" 2>/dev/null; wait "$SERVER_PID" 2>/dev/null; fi; SERVER_PID=""; }
trap stop_server EXIT INT TERM
start_server(){ local stamp; stamp="$(date +%H%M%S)"; local log="results/v6-server-${stamp}.log"
  # shellcheck disable=SC2086
  env $RECALL_ENV poetry run uvicorn src.main:app --host 0.0.0.0 --port "$PORT" > "$log" 2>&1 &
  SERVER_PID=$!
  for _ in $(seq 1 60); do curl -sf "${BASE_URL}/health" >/dev/null 2>&1 && return 0
    kill -0 "$SERVER_PID" 2>/dev/null || { echo "died; $log" >&2; tail -20 "$log" >&2; return 1; }; sleep 1; done
  echo "unhealthy; $log" >&2; return 1; }

for arm in control chunk; do
  [[ "$arm" == control ]] && prefix="lme-" || prefix="lmechunk-"
  echo; echo "----- arm: ${arm} (prefix ${prefix}) suffix='${SUF}' -----"
  start_server || { echo "skip $arm"; continue; }
  out="$OUTDIR/${arm}${SUF}.jsonl"; rm -f "$out"
  poetry run python scripts/eval_longmemeval.py --ids-file "$IDS" --phase recall \
    --no-cleanup --no-resume --user-prefix "$prefix" --concurrency "$CONC" \
    --max-tokens 1024 --base-url "$BASE_URL" --out "$out" 2>&1 | tail -10
  stop_server; sleep 1
done
echo; echo "DONE -> res/v6/control${SUF}.jsonl, res/v6/chunk${SUF}.jsonl"
