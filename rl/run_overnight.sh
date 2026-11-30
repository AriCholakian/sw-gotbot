#!/usr/bin/env bash
# Detached training run that survives the terminal/session and keeps the
# laptop from suspending while it runs.
#   ./run_overnight.sh <run-name> <stop-at HH:MM> [extra train.py args]
set -euo pipefail
cd "$(dirname "$0")"
RUN=${1:?run name}; STOP=${2:?stop time HH:MM}; shift 2
mkdir -p "runs/$RUN"
setsid nohup systemd-inhibit --what=sleep:idle --who="agot-rl" --why="RL training $RUN" \
  env -u CUDA_VISIBLE_DEVICES .venv/bin/python train.py --run "runs/$RUN" --device cuda \
  --total-hours 24 --stop-at "$STOP" "$@" > "runs/$RUN.out" 2>&1 < /dev/null &
echo "started $RUN (pid $!), stops at $STOP; log: runs/$RUN.out, runs/$RUN/log.jsonl"
