#!/usr/bin/env bash
# Fail-fast multimodal DFlash 2 drafter training launcher (1-GPU or multi-GPU DDP).
#   RUN_NAME=gso_ce bash scripts/train.sh
#   NPROC=4 CUDA_VISIBLE_DEVICES=0,1,2,3 RUN_NAME=gso_kl bash scripts/train.sh \
#     --recipe_args.loss_type=dpace --recipe_args.distill_loss=kl
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
source "$HERE/scripts/env.sh"
export PYTHONPATH=$AUTOMODEL_ROOT${PYTHONPATH:+:$PYTHONPATH}

RUN_NAME=${RUN_NAME:?set RUN_NAME=<name>}
NPROC=${NPROC:-1}
OUT=$WORK_DIR/runs/drafter/$RUN_NAME
mkdir -p "$OUT"
cd "$HERE"

ARGS=(
  --config configs/dflash2_pear.yaml
  "--recipe_args.output_dir=$OUT"
  "--checkpoint.checkpoint_dir=$OUT/checkpoints"
  "$@"
)

if [ "$NPROC" -gt 1 ]; then
  "$WORK_DIR/envs/automodel/bin/torchrun" --nproc_per_node="$NPROC" --standalone \
    train_drafter.py "${ARGS[@]}" 2>&1 | tee "$OUT/train.log"
else
  "$AUTOMODEL_PY" train_drafter.py "${ARGS[@]}" 2>&1 | tee "$OUT/train.log"
fi
