#!/usr/bin/env bash
#SBATCH --job-name=pearflash-collect-4gpu
#SBATCH --account=oasys
#SBATCH --partition=khattab-h200
#SBATCH --qos=oasys-main
#SBATCH --gres=gpu:h200:4
#SBATCH --cpus-per-task=96
#SBATCH --mem=384G
#SBATCH --time=12:00:00
#SBATCH --output=/data/oasys/jacobli/server-logs/%x-%j.out

# Collects 450 multimodal LIBERO episodes (goal/spatial/object, trial_id 0-14)
# sharded across 4x H200 GPUs in parallel (~4 hours total).
set -euo pipefail
REPO=/data/oasys/jacobli/pearflash-clean
source "$REPO/scripts/env.sh"

IFS=',' read -ra GPUS <<< "${CUDA_VISIBLE_DEVICES:?Slurm must assign 4 GPUs}"
if [ "${#GPUS[@]}" -lt 4 ]; then
  echo "Expected 4 GPUs in CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" >&2
  exit 1
fi

SHARD_DIR="$WORK_DIR/runs/gso_t0_14_job${SLURM_JOB_ID:-local}"
mkdir -p "$SHARD_DIR/episodes"

make_shard() {
  local name=$1 trials=$2
  cat > "$SHARD_DIR/episodes/${name}.json" << EOF
{
 "env_class": "pear.envs.libero.env.LiberoEnv",
 "data_source": "suite",
 "env": {
  "suite": ["libero_goal", "libero_spatial", "libero_object"],
  "task_id": "0-9",
  "trial_id": "${trials}"
 }
}
EOF
}

make_shard gso_t0_3   "0-3"
make_shard gso_t4_7   "4-7"
make_shard gso_t8_11  "8-11"
make_shard gso_t12_14 "12-14"

launch_shard() {
  local idx=$1 name=$2 port=$3 wmin=$4 wmax=$5
  local gpu=${GPUS[$idx]}
  local run="$SHARD_DIR/$name"
  echo "[$(date +%T)] Launching $name on GPU $gpu (Ray port $port) -> $run"
  CUDA_VISIBLE_DEVICES="$gpu" \
    RAY_PORT="$port" \
    RAY_TEMP_DIR="/var/tmp/$USER/pear/ray_${port}_${SLURM_JOB_ID:-0}" \
    MIN_WORKER_PORT="$wmin" \
    MAX_WORKER_PORT="$wmax" \
    NUM_CPUS=24 \
    LIBERO_SERVERS=8 \
    SESSIONS_PER_REPLICA=8 \
    EPISODES="$SHARD_DIR/episodes/${name}.json" \
    RUN="$run" \
    bash "$REPO/scripts/collect.sh" \
      transfer_queue.backend.SimpleStorage.num_data_storage_units=4 \
    > "$SHARD_DIR/${name}.log" 2>&1 &
  PIDS+=($!)
}

PIDS=()
launch_shard 0 gso_t0_3   6401 3000 3749
launch_shard 1 gso_t4_7   6402 3750 4499
launch_shard 2 gso_t8_11  6403 4500 5249
launch_shard 3 gso_t12_14 6404 5250 5999

FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=1
done

echo "=== Collection finished (FAIL=$FAIL). Verifying alignment with convert.py ==="
python3 "$REPO/convert.py" \
  "$SHARD_DIR/gso_t0_3" "$SHARD_DIR/gso_t4_7" "$SHARD_DIR/gso_t8_11" "$SHARD_DIR/gso_t12_14" \
  --out "$SHARD_DIR/converted" --val-trials ""

exit "$FAIL"
