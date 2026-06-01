#!/usr/bin/env bash
#
# v4 RECALL-ONLY sweep — assumes data is ALREADY ingested in the DB (run --phase
# ingest first). Restarts the server per lever config and runs recall+judge against
# existing data. ~$0.07/config. Each lever tested IN ISOLATION (v3's lesson).
#
# Usage:  ./scripts/v4_recall_sweep.sh
#         IDS=res/foo.txt CONFIGS="off A_asof ALL" ./scripts/v4_recall_sweep.sh

set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT_DIR"

PORT="${PORT:-8080}"
BASE_URL="http://localhost:${PORT}"
IDS="${IDS:-res/v3_slice_ids.txt}"
CONC="${CONC:-12}"
OUTDIR="${OUTDIR:-res/v4}"
mkdir -p "$OUTDIR" results

export DATABASE_URL="${DATABASE_URL:-postgresql://memory:memory@localhost:5433/memory}"
export DB_POOL_SIZE="${DB_POOL_SIZE:-60}"
export DB_MAX_OVERFLOW="${DB_MAX_OVERFLOW:-40}"

SERVER_PID=""
stop_server() {
  if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" 2>/dev/null; wait "$SERVER_PID" 2>/dev/null
  fi
  SERVER_PID=""
}
trap stop_server EXIT INT TERM

start_server() {
  local envs="$1"; local stamp; stamp="$(date +%H%M%S)"
  local log="results/v4-server-${stamp}.log"
  # shellcheck disable=SC2086
  env $envs poetry run uvicorn src.main:app --host 0.0.0.0 --port "$PORT" > "$log" 2>&1 &
  SERVER_PID=$!
  for _ in $(seq 1 60); do
    if curl -sf "${BASE_URL}/health" >/dev/null 2>&1; then return 0; fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then echo "server died; $log" >&2; tail -20 "$log" >&2; return 1; fi
    sleep 1
  done
  echo "server not healthy; $log" >&2; return 1
}

run_recall() {
  local out="$1"; rm -f "$out"
  poetry run python scripts/eval_longmemeval.py \
    --ids-file "$IDS" --phase recall --no-cleanup --no-resume \
    --concurrency "$CONC" --max-tokens 1024 \
    --base-url "$BASE_URL" --out "$out" 2>&1 | tail -14
}

# macOS ships bash 3.2 (no associative arrays) → map name→env via case.
env_for() {
  case "$1" in
    # BC is now the code default; "off" must explicitly disable every lever so it
    # remains a true all-off control regardless of default changes.
    off|off2|off3) echo "RECALL_ASOF_ANCHOR=0 RECALL_FULL_ASSISTANT_TURN=0 RECALL_AGGREGATION=0 RECALL_SYNTHESIS=0" ;;
    A_asof)        echo "RECALL_ASOF_ANCHOR=1 RECALL_FULL_ASSISTANT_TURN=0 RECALL_AGGREGATION=0" ;;
    B_fullturn)    echo "RECALL_FULL_ASSISTANT_TURN=1 RECALL_AGGREGATION=0" ;;
    C_agg)         echo "RECALL_AGGREGATION=1 RECALL_FULL_ASSISTANT_TURN=0" ;;
    BC)            echo "RECALL_FULL_ASSISTANT_TURN=1 RECALL_AGGREGATION=1 RECALL_SYNTHESIS=0" ;;
    BC_synth)      echo "RECALL_FULL_ASSISTANT_TURN=1 RECALL_AGGREGATION=1 RECALL_SYNTHESIS=1" ;;
    synth_only)    echo "RECALL_FULL_ASSISTANT_TURN=0 RECALL_AGGREGATION=0 RECALL_SYNTHESIS=1" ;;
    ALL)           echo "RECALL_ASOF_ANCHOR=1 RECALL_FULL_ASSISTANT_TURN=1 RECALL_AGGREGATION=1" ;;
    *)             echo "" ;;
  esac
}
CONFIGS="${CONFIGS:-off A_asof B_fullturn C_agg ALL}"

for name in $CONFIGS; do
  envs="$(env_for "$name")"
  echo; echo "----- config: ${name}  [${envs:-<none>}] -----"
  start_server "$envs" || { echo "skip $name"; continue; }
  run_recall "$OUTDIR/${name}.jsonl"
  stop_server
  sleep 1
done

echo; echo "DONE. Compare: python scripts/v4_compare.py"
