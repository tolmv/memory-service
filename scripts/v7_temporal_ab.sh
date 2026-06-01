#!/usr/bin/env bash
#
# v7 temporal as-of A/B (recall-only, data already in DB under lmechunk-).
#   t_off  : current behavior (no date sent)            — control
#   t_off2 : same as t_off                              — judge noise floor
#   t_asof : send [Current date: ...] + RECALL_TEMPORAL_ASOF=1  — v7
# Same chunk-namespace data, same retrieval; only the as-of date differs.

set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"; cd "$ROOT_DIR"

PORT="${PORT:-8080}"; BASE_URL="http://localhost:${PORT}"
IDS="${IDS:-res/v7_temporal_ids.txt}"; CONC="${CONC:-10}"
OUTDIR="res/v7"; mkdir -p "$OUTDIR" results
export DATABASE_URL="${DATABASE_URL:-postgresql://memory:memory@localhost:5433/memory}"
export DB_POOL_SIZE="${DB_POOL_SIZE:-60}"; export DB_MAX_OVERFLOW="${DB_MAX_OVERFLOW:-40}"
RECALL_BASE="RECALL_FULL_ASSISTANT_TURN=1 RECALL_AGGREGATION=1 RECALL_SYNTHESIS=1"

SERVER_PID=""
stop_server(){ if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then kill "$SERVER_PID" 2>/dev/null; wait "$SERVER_PID" 2>/dev/null; fi; SERVER_PID=""; }
trap stop_server EXIT INT TERM
start_server(){ local envs="$1"; local stamp; stamp="$(date +%H%M%S)"; local log="results/v7-server-${stamp}.log"
  # shellcheck disable=SC2086
  env $envs poetry run uvicorn src.main:app --host 0.0.0.0 --port "$PORT" > "$log" 2>&1 &
  SERVER_PID=$!
  for _ in $(seq 1 60); do curl -sf "${BASE_URL}/health" >/dev/null 2>&1 && return 0
    kill -0 "$SERVER_PID" 2>/dev/null || { echo "died; $log" >&2; tail -20 "$log" >&2; return 1; }; sleep 1; done
  echo "unhealthy; $log" >&2; return 1; }

run(){ # run <name> <extra-eval-flags...>
  local name="$1"; shift
  local senv="$RECALL_BASE"; local dflag=""
  if [[ "$name" == "t_asof" ]]; then senv="$RECALL_BASE RECALL_TEMPORAL_ASOF=1"; dflag="--send-date"; fi
  echo; echo "----- ${name}  [${senv}] ${dflag} -----"
  start_server "$senv" || { echo "skip $name"; return; }
  local out="$OUTDIR/${name}.jsonl"; rm -f "$out"
  poetry run python scripts/eval_longmemeval.py --ids-file "$IDS" --phase recall \
    --no-cleanup --no-resume --user-prefix "lmechunk-" $dflag --concurrency "$CONC" \
    --max-tokens 1024 --base-url "$BASE_URL" --out "$out" 2>&1 | tail -10
  stop_server; sleep 1
}

run t_off
run t_off2
run t_asof
echo; echo "DONE -> res/v7/{t_off,t_off2,t_asof}.jsonl"
