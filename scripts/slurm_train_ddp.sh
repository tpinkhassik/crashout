#!/usr/bin/env bash
#SBATCH --job-name=pearflash-ddp
#SBATCH --account=oasys
#SBATCH --partition=khattab-h200
#SBATCH --qos=oasys-main
#SBATCH --gres=gpu:h200:4
#SBATCH --cpus-per-task=64
#SBATCH --mem=384G
#SBATCH --time=24:00:00
#SBATCH --output=/data/oasys/jacobli/server-logs/%x-%j.out

# 4x H200 DDP multimodal DFlash 2 drafter distillation.
# Effective batch size = 4 GPUs x micro_batch_size(1) x grad_accum(1) = 4 episodes/step
# (matches our 1-GPU grad_accum=4 runs so lr=6e-4 transfers directly).
set -euo pipefail
REPO=/data/oasys/jacobli/pearflash-clean
source "$REPO/scripts/env.sh"
export PYTHONPATH=/data/oasys/jacobli/Automodel${PYTHONPATH:+:$PYTHONPATH}

RUN_NAME=${RUN_NAME:?set RUN_NAME}
DATA_DIR=${DATA_DIR:?set DATA_DIR containing train.jsonl and val.jsonl}
LOSS_TYPE=${LOSS_TYPE:-dpace}
DISTILL_LOSS=${DISTILL_LOSS:-eal}
DISTILL_ALPHA=${DISTILL_ALPHA:-0.5}
NUM_ANCHORS=${NUM_ANCHORS:-1024}
EPOCHS=${EPOCHS:-7}
LR=${LR:-6.0e-4}
GRAD_ACCUM=${GRAD_ACCUM:-1}
NGPUS=${NGPUS:-4}

OUT="$WORK_DIR/runs/drafter/$RUN_NAME"
mkdir -p "$OUT"
MASTER_PORT=$((29500 + (${SLURM_JOB_ID:-0} % 1000)))
TORCHRUN="$WORK_DIR/envs/automodel/bin/torchrun"
cd "$REPO"

echo "[$(date +%T)] Starting 4xH200 DDP $RUN_NAME on GPUs=$CUDA_VISIBLE_DEVICES MASTER_PORT=$MASTER_PORT"
echo "  DATA_DIR=$DATA_DIR | loss_type=$LOSS_TYPE distill_loss=$DISTILL_LOSS anchors=$NUM_ANCHORS epochs=$EPOCHS lr=$LR grad_accum=$GRAD_ACCUM"

"$TORCHRUN" \
  --nproc_per_node="$NGPUS" \
  --master_port="$MASTER_PORT" \
  "$REPO/train_drafter.py" \
  --config "$REPO/configs/dflash2_pear.yaml" \
  --recipe_args.train_data_path="$DATA_DIR/train.jsonl" \
  --recipe_args.val_data_path="$DATA_DIR/val.jsonl" \
  --recipe_args.output_dir="$OUT" \
  --checkpoint.checkpoint_dir="$OUT/checkpoints" \
  --recipe_args.num_epochs="$EPOCHS" \
  --recipe_args.num_anchors="$NUM_ANCHORS" \
  --recipe_args.grad_accumulation_steps="$GRAD_ACCUM" \
  --optimizer.lr="$LR" \
  --recipe_args.loss_type="$LOSS_TYPE" \
  --recipe_args.distill_loss="$DISTILL_LOSS" \
  --recipe_args.distill_alpha="$DISTILL_ALPHA" \
  --recipe_args.ckpt_every_steps=500 \
  --checkpoint.save_consolidated=true \
  2>&1 | tee "$OUT/train.log"

echo "=== Finished $RUN_NAME ==="
grep "Finished epoch" "$OUT/train.log" || true
ls -d "$OUT"/checkpoints/*/model/consolidated 2>/dev/null | sort -V | tail -n 5 || true
