#!/usr/bin/env bash
#SBATCH --job-name=pearflash-train-1gpu
#SBATCH --account=oasys
#SBATCH --partition=khattab-h200
#SBATCH --qos=oasys-main
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=192G
#SBATCH --time=08:00:00
#SBATCH --output=/data/oasys/jacobli/server-logs/%x-%j.out

# Single-GPU multimodal DFlash 2 training job.
#   sbatch --job-name=gso420_kl --export=ALL,RUN_NAME=gso420_kl,DATA_DIR=...,LOSS_TYPE=dpace,DISTILL_LOSS=kl scripts/slurm_train_1gpu.sh
set -euo pipefail
REPO=/data/oasys/jacobli/pearflash-clean
source "$REPO/scripts/env.sh"
export PYTHONPATH=/data/oasys/jacobli/Automodel${PYTHONPATH:+:$PYTHONPATH}

RUN_NAME=${RUN_NAME:?set RUN_NAME}
DATA_DIR=${DATA_DIR:?set DATA_DIR containing train.jsonl and val.jsonl}
LOSS_TYPE=${LOSS_TYPE:-dflash}
DISTILL_LOSS=${DISTILL_LOSS:-ce}
DISTILL_ALPHA=${DISTILL_ALPHA:-0.5}
NUM_ANCHORS=${NUM_ANCHORS:-512}
EPOCHS=${EPOCHS:-4}
LR=${LR:-3.0e-4}

OUT="$WORK_DIR/runs/drafter/$RUN_NAME"
mkdir -p "$OUT"
export MASTER_PORT=$((29500 + (${SLURM_JOB_ID:-0} % 1000)))
cd "$REPO"

echo "[$(date +%T)] Starting $RUN_NAME on GPU=$CUDA_VISIBLE_DEVICES MASTER_PORT=$MASTER_PORT (loss_type=$LOSS_TYPE distill_loss=$DISTILL_LOSS anchors=$NUM_ANCHORS epochs=$EPOCHS lr=$LR)"
"$AUTOMODEL_PY" "$REPO/train_drafter.py" \
  --config "$REPO/configs/dflash2_pear.yaml" \
  --recipe_args.train_data_path="$DATA_DIR/train.jsonl" \
  --recipe_args.val_data_path="$DATA_DIR/val.jsonl" \
  --recipe_args.output_dir="$OUT" \
  --checkpoint.checkpoint_dir="$OUT/checkpoints" \
  --recipe_args.num_epochs="$EPOCHS" \
  --recipe_args.num_anchors="$NUM_ANCHORS" \
  --optimizer.lr="$LR" \
  --recipe_args.loss_type="$LOSS_TYPE" \
  --recipe_args.distill_loss="$DISTILL_LOSS" \
  --recipe_args.distill_alpha="$DISTILL_ALPHA" \
  --recipe_args.ckpt_every_steps=200 \
  --checkpoint.save_consolidated=final \
  2>&1 | tee "$OUT/train.log"

echo "=== Finished $RUN_NAME ==="
grep "Finished epoch" "$OUT/train.log" || true
ls -d "$OUT"/checkpoints/*/model/consolidated 2>/dev/null | sort -V | tail -n 1 || true
