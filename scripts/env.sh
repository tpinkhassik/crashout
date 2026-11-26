# shellcheck shell=bash
# Sourced: where everything lives on this machine. One H200 (GPU 3).
export PEAR_ROOT=/data/oasys/jacobli/pear
export WORK_DIR=/data/oasys/jacobli/pearwork
export MODELS=/data/oasys/jacobli/models
export PEAR_MODEL=$MODELS/Qwen3.8-27B-PEAR
export INCO_DRAFT=$MODELS/drafters/Qwen3.8-27B-DFlash2
export PEAR_DRAFT=$MODELS/drafters/Qwen3.8-27B-PEAR-DFlash2
export AUTOMODEL_ROOT=/data/oasys/jacobli/Automodel
export AUTOMODEL_PY=$WORK_DIR/envs/automodel/bin/python
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export HF_HOME=/data/oasys/jacobli/hf_cache
export RAY_PORT=${RAY_PORT:-6391}  # not Ray's default: the machine is shared
export RAY_ADDRESS=127.0.0.1:$RAY_PORT
export PYTORCH_ALLOC_CONF=expandable_segments:True
