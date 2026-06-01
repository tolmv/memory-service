#!/usr/bin/env bash
#
# v6 A/B: ingest the weak slice a SECOND time under a parallel user namespace
# (lmechunk-) with INGEST_CHUNKING=1, then recall+judge both namespaces under the
# SAME recall config (v5 defaults). Paired comparison isolates the ingest-chunking
# effect: same qids, same recall, only chunked-vs-not ingest differs.
#
# The non-chunked control (lme-) is already in the DB from the v3/v4/v5 sweeps; this
# only ingests the chunked copy, then runs recall on both.
#
# Usage:  ./scripts/v6_chunk_ab.sh
#         IDS=res/foo.txt ./scripts/v6_chunk_ab.sh

set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT_DIR"

PORT="${PORT:-8080}"
BASE_URL="http://localhost:${PORT}"
IDS="${IDS:-res/v3_slice_ids.txt}"
CONC="${CONC:-12}"
OUTDIR="res/v6"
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
  local log="results/v6-server-${stamp}.log"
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

echo "==================== PHASE 1: chunked ingest (lmechunk-) ===================="
start_server "INGEST_CHUNKING=1" || exit 1
poetry run python scripts/eval_longmemeval.py \
  --ids-file "$IDS" --phase ingest --no-cleanup --no-resume \
  --user-prefix "lmechunk-" --concurrency "$CONC" --base-url "$BASE_URL" \
  --out "$OUTDIR/_ingest_chunk.jsonl" 2>&1 | tail -6
stop_server
sleep 1

# Recall config = v5 defaults (full-turn + aggregation + synthesis). Same for both arms.
RECALL_ENV="RECALL_FULL_ASSISTANT_TURN=1 RECALL_AGGREGATION=1 RECALL_SYNTHESIS=1"

echo
echo "==================== PHASE 2: recall both arms (v5 defaults) ===================="
for arm in control chunk; do
  if [[ "$arm" == "control" ]]; then prefix="lme-"; else prefix="lmechunk-"; fi
  echo; echo "----- arm: ${arm}  (prefix ${prefix}) -----"
  start_server "$RECALL_ENV" || { echo "skip $arm"; continue; }
  out="$OUTDIR/${arm}.jsonl"; rm -f "$out"
  poetry run python scripts/eval_longmemeval.py \
    --ids-file "$IDS" --phase recall --no-cleanup --no-resume \
    --user-prefix "$prefix" --concurrency "$CONC" --max-tokens 1024 \
    --base-url "$BASE_URL" --out "$out" 2>&1 | tail -12
  stop_server
  sleep 1
done

echo; echo "DONE. Compare: python scripts/v6_compare.py"
