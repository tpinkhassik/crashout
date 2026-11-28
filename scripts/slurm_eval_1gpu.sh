#!/usr/bin/env bash
#SBATCH --job-name=pearflash-eval-1gpu
#SBATCH --account=oasys
#SBATCH --partition=khattab-h200
#SBATCH --qos=oasys-main
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=192G
#SBATCH --time=03:00:00
#SBATCH --output=/data/oasys/jacobli/server-logs/%x-%j.out

# Single-GPU live vLLM 0.28.0 DFlash 2 serving benchmark on LIBERO.
# Accepts either DRAFT=<path> OR RUN_DIR=<drafter_run_dir> (auto-picks latest consolidated checkpoint).
set -euo pipefail
REPO=/data/oasys/jacobli/pearflash-clean
source "$REPO/scripts/env.sh"

EVAL_NAME=${EVAL_NAME:?set EVAL_NAME}
EPISODES=${EPISODES:-$REPO/episodes/test_libero10_10ep.json}
SESSIONS_PER_REPLICA=${SESSIONS_PER_REPLICA:-1}

if [ -z "${DRAFT:-}" ] && [ -n "${RUN_DIR:-}" ]; then
  DRAFT=$(ls -d "$RUN_DIR"/checkpoints/*/model/consolidated | sort -V | tail -n 1)
fi
echo "[$(date +%T)] Live serving eval: EVAL_NAME=$EVAL_NAME DRAFT=${DRAFT:-NONE} EPISODES=$EPISODES"

SLOT=$(( ${SLURM_JOB_ID:-0} % 8 ))
export RAY_PORT=$(( 6400 + (${SLURM_JOB_ID:-0} % 500) ))
export RAY_TEMP_DIR="/var/tmp/$USER/pear/ray_${RAY_PORT}_${SLURM_JOB_ID:-0}"
export MIN_WORKER_PORT=$(( 3000 + SLOT * 350 ))
export MAX_WORKER_PORT=$(( MIN_WORKER_PORT + 349 ))
export NUM_CPUS=24
export LIBERO_SERVERS=8
export PEARFLASH_SAVE_IMAGES=0

OUT="$WORK_DIR/runs/live_eval/${EVAL_NAME}_job${SLURM_JOB_ID:-local}"
mkdir -p "$OUT"

DRAFT="${DRAFT:-}" EPISODES="$EPISODES" RUN="$OUT" SESSIONS_PER_REPLICA="$SESSIONS_PER_REPLICA" \
  bash "$REPO/scripts/bench_serving.sh"

echo "=== PARSED LIVE SERVING METRICS ($EVAL_NAME) ==="
python3 "$REPO/parse_serving.py" "$OUT" | tee "$OUT/summary.json"
