# shellcheck shell=bash disable=SC2034
# Sourced by PEAR's eval recipes as MODEL_FILE: PEAR's own model file on its H100 settings, then one GPU, TP1 and no
# LMCache sidecar (theirs is TP4 with a 700 GB host tier), on vLLM's own kernels.
GPU=h100
TP=1
SESSIONS_PER_REPLICA=${SESSIONS_PER_REPLICA:-8}  # 16 thrash the KV cache once long episodes pile up
source /data/oasys/jacobli/pear/examples/models/qwen3_8_27b_pear/qwen3_8_27b.sh
GPUS_PER_NODE=1
LMCACHE_ARGS=("+actor_rollout_ref.rollout.custom.lmcache={enable: false}")
MODEL_ROLLOUT_ARGS=(
  actor_rollout_ref.rollout.tensor_model_parallel_size="$TP"
  "${LMCACHE_ARGS[@]}"
  actor_rollout_ref.rollout.standalone_gpu_memory_utilization=0.85
  # vLLM's own Qwen3.5 model: PEAR's Hopper rollout kernels are written for TP4 only
  actor_rollout_ref.rollout.kernels=null
)
