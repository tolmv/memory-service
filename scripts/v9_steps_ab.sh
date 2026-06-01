#!/usr/bin/env bash
#
# v9 cumulative 5-step temporal A/B (recall-only; both ingest namespaces already in DB).
# Steps are additive flag stacks. Run on lmeevt- (events ON, step-4 already ingested)
# AND a baseline on lmechunk- (events OFF) to attribute the events contribution.
#
#   base    : current shipped defaults (synth+chunking+fullturn+agg), no --send-date
#   s1      : + RECALL_TEMPORAL_ASOF + --send-date           (as-of)
#   s12     : + router hints are CODE (always on now) — s1 already includes them
#   s123    : + RECALL_TEMPORAL_CHUNKS (un-gate chunks + per-turn dedup)
#   s1235   : + RECALL_MULTI_QUERY                            (step 5)
# (step 4 = events = namespace lmeevt-; compare vs lmechunk- to isolate it)
#
# Usage: PREFIX=lmeevt- ./scripts/v9_steps_ab.sh

set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"; cd "$ROOT_DIR"
PORT="${PORT:-8080}"; BASE_URL="http://localhost:${PORT}"
IDS="${IDS:-res/v7_temporal_ids.txt}"; CONC="${CONC:-8}"
PREFIX="${PREFIX:-lmeevt-}"; TAG="${TAG:-evt}"; OUTDIR="res/v9steps"; mkdir -p "$OUTDIR" results
export DATABASE_URL="${DATABASE_URL:-postgresql://memory:memory@localhost:5433/memory}"
export DB_POOL_SIZE="${DB_POOL_SIZE:-60}"; export DB_MAX_OVERFLOW="${DB_MAX_OVERFLOW:-40}"
DEF="RECALL_FULL_ASSISTANT_TURN=1 RECALL_AGGREGATION=1 RECALL_SYNTHESIS=1"

SERVER_PID=""
stop_server(){ if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then kill "$SERVER_PID" 2>/dev/null; wait "$SERVER_PID" 2>/dev/null; fi; SERVER_PID=""; }
trap stop_server EXIT INT TERM
start_server(){ local envs="$1"; local stamp; stamp="$(date +%H%M%S)"; local log="results/v9s-server-${stamp}.log"
  # shellcheck disable=SC2086
  env $envs poetry run uvicorn src.main:app --host 0.0.0.0 --port "$PORT" > "$log" 2>&1 &
  SERVER_PID=$!
  for _ in $(seq 1 60); do curl -sf "${BASE_URL}/health" >/dev/null 2>&1 && return 0
    kill -0 "$SERVER_PID" 2>/dev/null || { echo "died; $log" >&2; tail -20 "$log" >&2; return 1; }; sleep 1; done
  echo "unhealthy; $log" >&2; return 1; }

run(){ # run <name> <env> <senddate 0/1>
  local name="$1"; local senv="$2"; local sd="$3"
  local dflag=""; [[ "$sd" == 1 ]] && dflag="--send-date"
  echo; echo "----- ${TAG}/${name}  [${senv}] ${dflag} -----"
  start_server "$senv" || { echo "skip $name"; return; }
  local out="$OUTDIR/${TAG}_${name}.jsonl"; rm -f "$out"
  poetry run python scripts/eval_longmemeval.py --ids-file "$IDS" --phase recall \
    --no-cleanup --no-resume --user-prefix "$PREFIX" $dflag --concurrency "$CONC" \
    --max-tokens 1024 --base-url "$BASE_URL" --out "$out" 2>&1 | tail -8
  stop_server; sleep 1
}

run base   "$DEF" 0
run s1     "$DEF RECALL_TEMPORAL_ASOF=1" 1
run s123   "$DEF RECALL_TEMPORAL_ASOF=1 RECALL_TEMPORAL_CHUNKS=1" 1
run s1235  "$DEF RECALL_TEMPORAL_ASOF=1 RECALL_TEMPORAL_CHUNKS=1 RECALL_MULTI_QUERY=1" 1
echo; echo "DONE -> $OUTDIR/${TAG}_*.jsonl"
