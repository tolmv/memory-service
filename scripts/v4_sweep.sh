#!/usr/bin/env bash
#
# v4 recall-lever A/B sweep — ingest ONCE, then recall-many.
#
# Ingest is ~87% of benchmark cost and is idempotent, so we pay it once and then
# sweep recall-only variants (each ~$0.07) by restarting the server with different
# lever env vars. The DB (Docker, persistent) keeps the ingested data between runs.
#
# Each lever is tested IN ISOLATION (v3's lesson: bundling hid a regression).
#
# Usage:  ./scripts/v4_sweep.sh            # full sweep over res/v3_slice_ids.txt
#         IDS=res/foo.txt ./scripts/v4_sweep.sh
#
# Requires: Docker DB up on 5433, GOOGLE_API_KEY + DATABASE_URL exported (or in .env).

set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT_DIR"

PORT="${PORT:-8080}"
BASE_URL="http://localhost:${PORT}"
IDS="${IDS:-res/v3_slice_ids.txt}"
CONC="${CONC:-12}"
OUTDIR="res/v4"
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

# start_server "ENV1=v ENV2=v ..."  — starts uvicorn with the given lever env, waits health
start_server() {
  local envs="$1"
  local stamp; stamp="$(date +%H%M%S)"
  local log="results/v4-server-${stamp}.log"
  # shellcheck disable=SC2086
  env $envs poetry run uvicorn src.main:app --host 0.0.0.0 --port "$PORT" > "$log" 2>&1 &
  SERVER_PID=$!
  for _ in $(seq 1 60); do
    if curl -sf "${BASE_URL}/health" >/dev/null 2>&1; then return 0; fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then echo "server died; see $log" >&2; tail -20 "$log" >&2; return 1; fi
    sleep 1
  done
  echo "server not healthy; see $log" >&2; return 1
}

run_recall() {  # run_recall <out-file>
  local out="$1"
  rm -f "$out"
  poetry run python scripts/eval_longmemeval.py \
    --ids-file "$IDS" --phase recall --no-cleanup --no-resume \
    --concurrency "$CONC" --max-tokens 1024 \
    --base-url "$BASE_URL" --out "$out" 2>&1 | tail -16
}

echo "==================== PHASE 1: INGEST (once) ===================="
start_server "" || exit 1
poetry run python scripts/eval_longmemeval.py \
  --ids-file "$IDS" --phase ingest --no-cleanup --no-resume \
  --concurrency "$CONC" --base-url "$BASE_URL" \
  --out "$OUTDIR/_ingest.jsonl" 2>&1 | tail -8
stop_server

echo
echo "==================== PHASE 2: RECALL SWEEP ===================="
# config name : env vars
declare -a NAMES=(off A_asof B_fullturn C_agg ALL)
declare -a ENVS=(
  ""
  "RECALL_ASOF_ANCHOR=1"
  "RECALL_FULL_ASSISTANT_TURN=1"
  "RECALL_AGGREGATION=1"
  "RECALL_ASOF_ANCHOR=1 RECALL_FULL_ASSISTANT_TURN=1 RECALL_AGGREGATION=1"
)
for i in "${!NAMES[@]}"; do
  name="${NAMES[$i]}"; envs="${ENVS[$i]}"
  echo
  echo "----- config: ${name}  [${envs:-<none>}] -----"
  start_server "$envs" || { echo "skip $name"; continue; }
  run_recall "$OUTDIR/${name}.jsonl"
  stop_server
done

echo
echo "==================== DONE. Compare: ===================="
echo "  python scripts/v4_compare.py"
