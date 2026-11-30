#!/usr/bin/env bash
# Parallel bot evaluation.
#   scripts/eval-bots.sh <lineup> <total-games> [workers] [outdir]
# Writes <outdir>/<lineup>.<worker>.jsonl and prints a summary.
set -euo pipefail
cd "$(dirname "$0")/.."
LINEUP=${1:?lineup}; GAMES=${2:?games}; WORKERS=${3:-8}; OUT=${4:-eval-results}
mkdir -p "$OUT"; rm -f "$OUT/$LINEUP".*.jsonl
PER=$(( (GAMES + WORKERS - 1) / WORKERS ))
# Wall-clock cap per worker (games normally take ~3s): a bot stuck in an
# infinite loop inside a single action can't be caught by the step-level stall
# detector, so kill the worker instead of hanging the batch.
LIMIT=$(( PER * ${SECONDS_PER_GAME:-60} ))
for w in $(seq 1 "$WORKERS"); do
  ( timeout "$LIMIT" npx ts-node -T src/server/headless/evaluate.ts play --lineup "$LINEUP" --games "$PER" \
      --out "$OUT/$LINEUP.$w.jsonl" 2>"$OUT/$LINEUP.$w.log" \
    || echo "WORKER $w FAILED OR TIMED OUT after ${LIMIT}s (exit $?) - see $OUT/$LINEUP.$w.log" >&2 ) &
done
wait
DONE=$(cat "$OUT/$LINEUP".*.jsonl 2>/dev/null | wc -l)
[ "$DONE" -lt "$GAMES" ] && echo "WARNING: only $DONE/$GAMES games recorded" >&2
npx ts-node -T src/server/headless/evaluate.ts summarize "$OUT/$LINEUP".*.jsonl --focus "${FOCUS:-SmartBot}" ${THRESHOLD:+--threshold $THRESHOLD}
