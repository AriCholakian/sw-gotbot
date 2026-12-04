#!/usr/bin/env bash
# A/B experiment: each arm trains from scratch for the same wall-clock budget,
# then its final checkpoint is evaluated against the same lineups (every house
# dealt equally; sampled, plus greedy vs 5 SmartBots).
#   ./run_experiment.sh <name> <hours-per-arm> [armset]   (detaches; log in runs/<name>.out)
# armset: exp1 = reward/curriculum arms (A/B/C), v2 = order-placement arms on the v2 network (default)
set -uo pipefail
cd "$(dirname "$0")"
NAME=${1:?experiment name}; HOURS=${2:?hours per arm}; ARMSET=${3:-v2}
if [[ "${4:-}" != "--inner" ]]; then
  mkdir -p "runs/$NAME"
  setsid nohup systemd-inhibit --what=sleep:idle --who="agot-rl" --why="RL experiment $NAME" \
    "$0" "$NAME" "$HOURS" "$ARMSET" --inner > "runs/$NAME.out" 2>&1 < /dev/null &
  echo "started $NAME (pid $!): $ARMSET arms x ${HOURS}h + evals; log runs/$NAME.out"
  exit 0
fi

declare -A ARMS
if [[ "$ARMSET" == exp1 ]]; then
  ARMS=(
    [a-control]="--curriculum default"
    [b-ladder]="--curriculum ladder --rank-reward 1"
    [c-ladder-mid]="--curriculum ladder --rank-reward 1 --mid-shaping 1 --anneal-start 0.3 --anneal-end 0.8"
  )
  ORDER=(a-control b-ladder c-ladder-mid)
else
  # v2 network (cards, stars, reach, border attention, context heads), arm B's recipe
  # (ladder + rank reward) on the 8-rung ladder (stricter promotion, two past-self
  # rungs at the top); the arms differ only in how orders are placed.
  ARMS=(
    [b1-fixed]="--curriculum ladder --rank-reward 1 --order-mode fixed"
    [b2-choose]="--curriculum ladder --rank-reward 1 --order-mode choose"
    [b3-intent]="--curriculum ladder --rank-reward 1 --order-mode intent"
  )
  ORDER=(b1-fixed b2-choose b3-intent)
fi

for arm in "${ORDER[@]}"; do
  echo "== $(date +%H:%M) train $arm: ${ARMS[$arm]}"
  env -u CUDA_VISIBLE_DEVICES .venv/bin/python train.py --run "runs/$NAME/$arm" --device cuda \
    --total-hours "$HOURS" --seed 1 ${ARMS[$arm]} > "runs/$NAME/$arm.train.out" 2>&1
  echo "   $(date +%H:%M) done (exit $?)"
done

for arm in "${ORDER[@]}"; do
  for ev in "allsmart" "pool" "allsmart --greedy" "allsimple"; do
    echo "== $(date +%H:%M) eval $arm vs $ev"
    timeout 2400 .venv/bin/python evaluate.py "runs/$NAME/$arm/latest.pt" --opponents $ev --games 288 \
      --procs 12 --envs 8 --device cpu --agent-house rotate --json >> "runs/$NAME/eval-$arm.txt" 2>&1
    echo "   exit $?"
  done
done
echo "== $(date +%H:%M) all done"
grep -h "vs 5x\|house-balanced\|play quality" runs/"$NAME"/eval-*.txt
