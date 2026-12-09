#!/usr/bin/env bash
#SBATCH --job-name=l90-khattab
#SBATCH --account=oasys
#SBATCH --partition=khattab-h200
#SBATCH --qos=oasys-main
#SBATCH --array=0-19%4
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=/data/oasys/jacobli/server-logs/%x-%A_%a.out

# Stream A (guaranteed): libero_90 backward trial_id 49 -> 30 (20 trials x 90 tasks = 1,800 eps).
# 1x H200 per array task, capped at 4 GPUs (%4), ~3.2 hrs per 90-episode shard.
set -euo pipefail
REPO=/data/oasys/jacobli/pearflash-clean
source "$REPO/scripts/env.sh"

TASK_ID=${SLURM_ARRAY_TASK_ID:?must run as Slurm array}
TRIAL=$((49 - TASK_ID))
EXPECTED_EPS=90

ROOT="$WORK_DIR/runs/l90_collect"
RUN="$ROOT/l90_t${TRIAL}"
EP_FILE="$ROOT/episodes/l90_t${TRIAL}.json"
mkdir -p "$ROOT/episodes" "$RUN"

# Skip-if-done check
if [ -f "$RUN/val_dumps/eval_0.jsonl" ]; then
  DONE=$(wc -l < "$RUN/val_dumps/eval_0.jsonl")
  if [ "$DONE" -ge "$EXPECTED_EPS" ]; then
    echo "[$(date +%T)] Shard l90_t${TRIAL} already complete ($DONE/$EXPECTED_EPS eps). Skipping."
    exit 0
  fi
  echo "[$(date +%T)] Cleaning partial shard l90_t${TRIAL} ($DONE/$EXPECTED_EPS eps) before restart."
  rm -rf "$RUN/val_dumps" "$RUN/images"
fi

cat > "$EP_FILE" << EOF
{
 "env_class": "pear.envs.libero.env.LiberoEnv",
 "data_source": "suite",
 "env": {
  "suite": ["libero_90"],
  "task_id": "0-89",
  "trial_id": "${TRIAL}-${TRIAL}"
 }
}
EOF

RAY_PORT=$((6410 + TASK_ID))
MIN_WORKER_PORT=$((3000 + TASK_ID * 300))
MAX_WORKER_PORT=$((MIN_WORKER_PORT + 299))
RAY_TEMP_DIR="/var/tmp/$USER/pear/ray_a_${SLURM_JOB_ID}_${TASK_ID}"
trap 'rm -rf "$RAY_TEMP_DIR"' EXIT

echo "[$(date +%T)] Stream A | host=$(hostname) | gpu=${CUDA_VISIBLE_DEVICES:-unset} | l90_t${TRIAL} (90 eps) | ray=$RAY_PORT"
RAY_PORT="$RAY_PORT" \
  RAY_TEMP_DIR="$RAY_TEMP_DIR" \
  MIN_WORKER_PORT="$MIN_WORKER_PORT" \
  MAX_WORKER_PORT="$MAX_WORKER_PORT" \
  NUM_CPUS=24 \
  LIBERO_SERVERS=8 \
  SESSIONS_PER_REPLICA=8 \
  EPISODES="$EP_FILE" \
  RUN="$RUN" \
  bash "$REPO/scripts/collect.sh" \
    transfer_queue.backend.SimpleStorage.num_data_storage_units=4

DONE=$(wc -l < "$RUN/val_dumps/eval_0.jsonl")
echo "[$(date +%T)] Finished l90_t${TRIAL}: $DONE/$EXPECTED_EPS episodes."
[ "$DONE" -ge "$EXPECTED_EPS" ]
