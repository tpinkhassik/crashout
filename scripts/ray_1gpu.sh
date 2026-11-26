#!/usr/bin/env bash
# PEAR's scripts/start_ray_node.sh as a rollout head with one GPU: theirs offers every GPU `nvidia-smi -L` lists.
# Runs in the foreground until Ray stops.
set -euo pipefail
source "$(dirname "$0")/env.sh"
VERL_ENV=$WORK_DIR/envs/verl
LOCAL_DIR=/var/tmp/$USER/pear
RAY_TEMP_DIR=${RAY_TEMP_DIR:-$LOCAL_DIR/ray}
LIBERO_SERVERS=${LIBERO_SERVERS:-16}
mkdir -p -m 700 "$RAY_TEMP_DIR"
source "$PEAR_ROOT/scripts/gpu_process_variables.sh" "$VERL_ENV"
cd "$PEAR_ROOT"
PYTHONPATH=$PEAR_ROOT/pear/utils/sitecustomize exec "$VERL_ENV/bin/ray" start --block --disable-usage-stats \
  --head --port="$RAY_PORT" --include-dashboard=false \
  --num-cpus="${NUM_CPUS:-64}" --num-gpus=1 \
  --resources="{\"rollout\": 1, \"libero\": $LIBERO_SERVERS}" \
  --temp-dir="$RAY_TEMP_DIR" --object-store-memory=$((32 << 30)) \
  --min-worker-port="${MIN_WORKER_PORT:-3000}" --max-worker-port="${MAX_WORKER_PORT:-5999}"
