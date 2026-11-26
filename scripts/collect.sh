#!/usr/bin/env bash
# Collects PEAR trajectories on LIBERO with PEAR's own evaluation recipe, on one H200: a one-GPU Ray head
# (ray_1gpu.sh), then examples/eval/eval_libero.sh with model_h200x1.sh. Records with token ids (pearflash's patch of
# pear/eval/embodied.py) land in $RUN/val_dumps/eval_0.jsonl, flushed per episode: stopping early keeps what finished.
#   EPISODES=episodes/smoke.json RUN=/data/oasys/jacobli/pearwork/runs/smoke bash scripts/collect.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
source "$HERE/scripts/env.sh"
EPISODES=$(readlink -f "${EPISODES:?an episode file of episodes/}")
RUN=${RUN:?the run directory}
mkdir -p "$RUN"

bash "$HERE/scripts/ray_1gpu.sh" > "$RUN/ray.log" 2>&1 &
RAY_PID=$!
# only this head: ray start --block stops what it started on SIGTERM; `ray stop` would hit every Ray of this user
trap 'kill $RAY_PID 2> /dev/null || true; wait $RAY_PID 2> /dev/null || true' EXIT
until "$WORK_DIR/envs/verl/bin/ray" status --address="$RAY_ADDRESS" > /dev/null 2>&1; do
  kill -0 $RAY_PID 2> /dev/null || { echo "Ray did not start: $RUN/ray.log"; exit 1; }
  sleep 2
done

cd "$PEAR_ROOT"
GPU=h100 ROLLOUT_NNODES=1 MODEL=$PEAR_MODEL EVAL_STEP=0 MODEL_FILE=$HERE/scripts/model_h200x1.sh \
  EPISODES=$EPISODES RUN=$RUN bash examples/eval/eval_libero.sh "$@"
