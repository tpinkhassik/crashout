#!/usr/bin/env bash
# Live speculative-decoding benchmark of PEAR in LIBERO on 1x H200 (vLLM 0.28.0 + DFlash 2).
#   CUDA_VISIBLE_DEVICES=0 DRAFT=$INCO_DRAFT EPISODES=episodes/smoke.json \
#     RUN=/data/oasys/jacobli/pearwork/runs/bench_inco bash scripts/bench_serving.sh
# Omit DRAFT (or set DRAFT="") to benchmark PEAR without speculative decoding.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export RAY_PORT=${RAY_PORT:-6391}
export RAY_TEMP_DIR=${RAY_TEMP_DIR:-/var/tmp/$USER/pear/ray_$RAY_PORT}
export SESSIONS_PER_REPLICA=${SESSIONS_PER_REPLICA:-1}
export NUM_CPUS=${NUM_CPUS:-64}
export LIBERO_SERVERS=${LIBERO_SERVERS:-8}

source "$HERE/scripts/env.sh"

EXTRA_ARGS=(
  "transfer_queue.backend.SimpleStorage.num_data_storage_units=4"
  "run_sizes.seqs_per_agent_worker=1"
  "+ray_kwargs.ray_init.runtime_env.env_vars.VLLM_LOGGING_LEVEL='INFO'"
)
if [ -n "${DRAFT:-}" ]; then
  export VLLM_USE_V2_MODEL_RUNNER=1
  EXTRA_ARGS+=(
    "+ray_kwargs.ray_init.runtime_env.env_vars.VLLM_USE_V2_MODEL_RUNNER='1'"
    "+actor_rollout_ref.rollout.engine_kwargs.vllm.speculative_config={method: dflash, model: '$DRAFT', num_speculative_tokens: ${NUM_SPEC_TOKENS:-7}, draft_sample_method: probabilistic}"
  )
fi

exec bash "$HERE/scripts/collect.sh" "${EXTRA_ARGS[@]}" "$@"
