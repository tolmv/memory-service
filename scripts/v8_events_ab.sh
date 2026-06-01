#!/usr/bin/env bash
#
# v8 A/B: ingest the weak slice under a new namespace (lmeevt-) with INGEST_EVENTS=1
# (+ chunking, the v6 default), then recall+judge both arms under v5/v6 recall defaults.
#   control = lmechunk-  (events OFF, already in DB from v6)
#   events  = lmeevt-    (events ON, ingested here)
# Same qids, same recall; only event-extraction differs. Recall sends the question date
# (v7 plumbing) so any newly-extracted dated events can be reasoned over.

set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"; cd "$ROOT_DIR"

PORT="${PORT:-8080}"; BASE_URL="http://localhost:${PORT}"
IDS="${IDS:-res/v3_slice_ids.txt}"; CONC="${CONC:-12}"
OUTDIR="res/v8"; mkdir -p "$OUTDIR" results
export DATABASE_URL="${DATABASE_URL:-postgresql://memory:memory@localhost:5433/memory}"
export DB_POOL_SIZE="${DB_POOL_SIZE:-60}"; export DB_MAX_OVERFLOW="${DB_MAX_OVERFLOW:-40}"
# Recall defaults = v5/v6 + v7 as-of ON (so events get the reference date).
RECALL_ENV="RECALL_FULL_ASSISTANT_TURN=1 RECALL_AGGREGATION=1 RECALL_SYNTHESIS=1 RECALL_TEMPORAL_ASOF=1"

SERVER_PID=""
stop_server(){ if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then kill "$SERVER_PID" 2>/dev/null; wait "$SERVER_PID" 2>/dev/null; fi; SERVER_PID=""; }
trap stop_server EXIT INT TERM
start_server(){ local envs="$1"; local stamp; stamp="$(date +%H%M%S)"; local log="results/v8-server-${stamp}.log"
  # shellcheck disable=SC2086
  env $envs poetry run uvicorn src.main:app --host 0.0.0.0 --port "$PORT" > "$log" 2>&1 &
  SERVER_PID=$!
  for _ in $(seq 1 60); do curl -sf "${BASE_URL}/health" >/dev/null 2>&1 && return 0
    kill -0 "$SERVER_PID" 2>/dev/null || { echo "died; $log" >&2; tail -20 "$log" >&2; return 1; }; sleep 1; done
  echo "unhealthy; $log" >&2; return 1; }

echo "==================== PHASE 1: ingest events (lmeevt-) ===================="
start_server "INGEST_EVENTS=1 INGEST_CHUNKING=1" || exit 1
poetry run python scripts/eval_longmemeval.py --ids-file "$IDS" --phase ingest \
  --no-cleanup --no-resume --user-prefix "lmeevt-" --concurrency "$CONC" \
  --base-url "$BASE_URL" --out "$OUTDIR/_ingest_evt.jsonl" 2>&1 | tail -6
stop_server; sleep 1

echo
echo "==================== PHASE 2: recall both arms ===================="
for arm in control events; do
  [[ "$arm" == control ]] && prefix="lmechunk-" || prefix="lmeevt-"
  echo; echo "----- arm: ${arm} (prefix ${prefix}) -----"
  start_server "$RECALL_ENV" || { echo "skip $arm"; continue; }
  out="$OUTDIR/${arm}.jsonl"; rm -f "$out"
  poetry run python scripts/eval_longmemeval.py --ids-file "$IDS" --phase recall \
    --no-cleanup --no-resume --user-prefix "$prefix" --send-date --concurrency "$CONC" \
    --max-tokens 1024 --base-url "$BASE_URL" --out "$out" 2>&1 | tail -12
  stop_server; sleep 1
done
echo; echo "DONE. Compare: python scripts/v8_compare.py"
