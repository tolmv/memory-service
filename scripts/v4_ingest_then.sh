#!/usr/bin/env bash
#
# Ingest a slice ONCE, then run a chosen set of recall configs against it.
# Parameterized so it works for any slice (weak slice, strong-bucket regression guard).
#
# Env:
#   IDS=res/foo_ids.txt   (required) one question_id per line
#   OUTDIR=res/v4x        (required) where to write _ingest.jsonl + <config>.jsonl
#   CONFIGS="off BC"      configs to sweep (default "off BC")
#   CONC=12
#
# Each config maps to lever env via env_for() (bash 3.2-safe, no assoc arrays).

set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT_DIR"

PORT="${PORT:-8080}"
BASE_URL="http://localhost:${PORT}"
IDS="${IDS:?set IDS}"
OUTDIR="${OUTDIR:?set OUTDIR}"
CONC="${CONC:-12}"
CONFIGS="${CONFIGS:-off BC}"
mkdir -p "$OUTDIR" results

export DATABASE_URL="${DATABASE_URL:-postgresql://memory:memory@localhost:5433/memory}"
export DB_POOL_SIZE="${DB_POOL_SIZE:-60}"
export DB_MAX_OVERFLOW="${DB_MAX_OVERFLOW:-40}"

env_for() {
  case "$1" in
    off|off2|off3) echo "" ;;
    A_asof)        echo "RECALL_ASOF_ANCHOR=1" ;;
    B_fullturn)    echo "RECALL_FULL_ASSISTANT_TURN=1" ;;
    C_agg)         echo "RECALL_AGGREGATION=1" ;;
    BC)            echo "RECALL_FULL_ASSISTANT_TURN=1 RECALL_AGGREGATION=1 RECALL_SYNTHESIS=0" ;;
    BC_synth)      echo "RECALL_FULL_ASSISTANT_TURN=1 RECALL_AGGREGATION=1 RECALL_SYNTHESIS=1" ;;
    ALL)           echo "RECALL_ASOF_ANCHOR=1 RECALL_FULL_ASSISTANT_TURN=1 RECALL_AGGREGATION=1" ;;
    *)             echo "" ;;
  esac
}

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

echo "==================== INGEST $IDS -> $OUTDIR ===================="
start_server "" || exit 1
poetry run python scripts/eval_longmemeval.py \
  --ids-file "$IDS" --phase ingest --no-cleanup --no-resume \
  --concurrency "$CONC" --base-url "$BASE_URL" \
  --out "$OUTDIR/_ingest.jsonl" 2>&1 | tail -6
stop_server
sleep 1

echo
echo "==================== RECALL SWEEP [$CONFIGS] ===================="
for name in $CONFIGS; do
  envs="$(env_for "$name")"
  echo; echo "----- config: ${name}  [${envs:-<none>}] -----"
  start_server "$envs" || { echo "skip $name"; continue; }
  out="$OUTDIR/${name}.jsonl"; rm -f "$out"
  poetry run python scripts/eval_longmemeval.py \
    --ids-file "$IDS" --phase recall --no-cleanup --no-resume \
    --concurrency "$CONC" --max-tokens 1024 \
    --base-url "$BASE_URL" --out "$out" 2>&1 | tail -12
  stop_server
  sleep 1
done

echo; echo "DONE -> $OUTDIR"
