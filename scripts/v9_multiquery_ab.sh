#!/usr/bin/env bash
#
# v9 multi-query A/B (recall-only, data already in DB). Runs the temporal slice against
# the events namespace (lmeevt-, has activity_events — best chance for multi-query).
#   mq_off  : single query (control)
#   mq_off2 : single query (noise floor)
#   mq_on   : multi-query decomposition
# Same data, same recall config except RECALL_MULTI_QUERY.

set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"; cd "$ROOT_DIR"
PORT="${PORT:-8080}"; BASE_URL="http://localhost:${PORT}"
IDS="${IDS:-res/v7_temporal_ids.txt}"; CONC="${CONC:-8}"
PREFIX="${PREFIX:-lmeevt-}"; OUTDIR="res/v9"; mkdir -p "$OUTDIR" results
export DATABASE_URL="${DATABASE_URL:-postgresql://memory:memory@localhost:5433/memory}"
export DB_POOL_SIZE="${DB_POOL_SIZE:-60}"; export DB_MAX_OVERFLOW="${DB_MAX_OVERFLOW:-40}"
BASE="RECALL_FULL_ASSISTANT_TURN=1 RECALL_AGGREGATION=1 RECALL_SYNTHESIS=1 RECALL_TEMPORAL_ASOF=1"

SERVER_PID=""
stop_server(){ if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then kill "$SERVER_PID" 2>/dev/null; wait "$SERVER_PID" 2>/dev/null; fi; SERVER_PID=""; }
trap stop_server EXIT INT TERM
start_server(){ local envs="$1"; local stamp; stamp="$(date +%H%M%S)"; local log="results/v9-server-${stamp}.log"
  # shellcheck disable=SC2086
  env $envs poetry run uvicorn src.main:app --host 0.0.0.0 --port "$PORT" > "$log" 2>&1 &
  SERVER_PID=$!
  for _ in $(seq 1 60); do curl -sf "${BASE_URL}/health" >/dev/null 2>&1 && return 0
    kill -0 "$SERVER_PID" 2>/dev/null || { echo "died; $log" >&2; tail -20 "$log" >&2; return 1; }; sleep 1; done
  echo "unhealthy; $log" >&2; return 1; }

run(){ # run <name> <env>
  local name="$1"; local senv="$2"
  echo; echo "----- ${name}  [${senv}] -----"
  start_server "$senv" || { echo "skip $name"; return; }
  local out="$OUTDIR/${name}.jsonl"; rm -f "$out"
  poetry run python scripts/eval_longmemeval.py --ids-file "$IDS" --phase recall \
    --no-cleanup --no-resume --user-prefix "$PREFIX" --send-date --concurrency "$CONC" \
    --max-tokens 1024 --base-url "$BASE_URL" --out "$out" 2>&1 | tail -10
  stop_server; sleep 1
}

run mq_off  "$BASE"
run mq_off2 "$BASE"
run mq_on   "$BASE RECALL_MULTI_QUERY=1"
echo; echo "DONE -> res/v9/{mq_off,mq_off2,mq_on}.jsonl"
