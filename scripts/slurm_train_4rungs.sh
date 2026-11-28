#!/usr/bin/env bash
#SBATCH --job-name=pearflash-train-4rungs
#SBATCH --account=oasys
#SBATCH --partition=khattab-h200
#SBATCH --qos=oasys-main
#SBATCH --gres=gpu:h200:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=384G
#SBATCH --time=08:00:00
#SBATCH --output=/data/oasys/jacobli/server-logs/%x-%j.out

# Runs all 4 multimodal distillation rungs in parallel on 4x H200s:
#   GPU 0: Hard CE (loss_type=dflash, distill_loss=ce)
#   GPU 1: D-PACE  (loss_type=dpace,  distill_loss=ce)
#   GPU 2: Soft KL (loss_type=dpace,  distill_loss=kl)
#   GPU 3: EAL     (loss_type=dpace,  distill_loss=eal)
#
# Usage:
#   sbatch --dependency=afterok:<collect_job_id> --export=ALL,COLLECT_DIR=/path/to/shards scripts/slurm_train_4rungs.sh
set -euo pipefail
REPO=/data/oasys/jacobli/pearflash-clean
source "$REPO/scripts/env.sh"
export PYTHONPATH=/data/oasys/jacobli/Automodel${PYTHONPATH:+:$PYTHONPATH}

COLLECT_DIR=${COLLECT_DIR:?set COLLECT_DIR to the parent dir containing gso_t* shards}
VAL_TRIALS=${VAL_TRIALS:-14}
EPOCHS=${EPOCHS:-4}
LR=${LR:-3.0e-4}
TAG=${TAG:-gso420}

IFS=',' read -ra GPUS <<< "${CUDA_VISIBLE_DEVICES:?Slurm must assign 4 GPUs}"
if [ "${#GPUS[@]}" -lt 4 ]; then
  echo "Expected 4 GPUs in CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" >&2
  exit 1
fi

DATA_DIR="$WORK_DIR/runs/drafter/${TAG}_data"
mkdir -p "$DATA_DIR"
cd "$REPO"

echo "=== STEP 1: Convert collected multimodal shards ($COLLECT_DIR) ==="
python3 convert.py "$COLLECT_DIR"/gso_t*/ --out "$DATA_DIR" --val-trials "$VAL_TRIALS" | tee "$DATA_DIR/summary.json"

launch_rung() {
  local idx=$1 name=$2 port=$3
  shift 3
  local gpu=${GPUS[$idx]}
  local out="$WORK_DIR/runs/drafter/${TAG}_${name}"
  mkdir -p "$out"
  echo "[$(date +%T)] Launching ${TAG}_${name} on GPU $gpu (MASTER_PORT=$port) -> $out"
  CUDA_VISIBLE_DEVICES="$gpu" MASTER_PORT="$port" \
    "$AUTOMODEL_PY" "$REPO/train_drafter.py" \
      --config "$REPO/configs/dflash2_pear.yaml" \
      --recipe_args.train_data_path="$DATA_DIR/train.jsonl" \
      --recipe_args.val_data_path="$DATA_DIR/val.jsonl" \
      --recipe_args.output_dir="$out" \
      --checkpoint.checkpoint_dir="$out/checkpoints" \
      --recipe_args.num_epochs="$EPOCHS" \
      --optimizer.lr="$LR" \
      --recipe_args.ckpt_every_steps=200 \
      --checkpoint.save_consolidated=final \
      "$@" \
    > "$out/train.log" 2>&1 &
  PIDS+=($!)
  NAMES+=("${TAG}_${name}")
}

PIDS=()
NAMES=()
launch_rung 0 ce    29511 --recipe_args.loss_type=dflash --recipe_args.distill_loss=ce
launch_rung 1 dpace 29512 --recipe_args.loss_type=dpace  --recipe_args.distill_loss=ce
launch_rung 2 kl    29513 --recipe_args.loss_type=dpace  --recipe_args.distill_loss=kl  --recipe_args.distill_alpha=0.5
launch_rung 3 eal   29514 --recipe_args.loss_type=dpace  --recipe_args.distill_loss=eal --recipe_args.distill_alpha=0.5

FAIL=0
for i in "${!PIDS[@]}"; do
  if wait "${PIDS[$i]}"; then
    echo "=== DONE: ${NAMES[$i]} ==="
  else
    echo "=== FAILED: ${NAMES[$i]} (check $WORK_DIR/runs/drafter/${NAMES[$i]}/train.log) ==="
    FAIL=1
  fi
done

echo "=== SUMMARY (last epoch val metrics per rung) ==="
for name in "${NAMES[@]}"; do
  echo "--- $name ---"
  grep "Finished epoch" "$WORK_DIR/runs/drafter/$name/train.log" | tail -n 2 || true
  ls -d "$WORK_DIR/runs/drafter/$name"/checkpoints/*/model/consolidated 2>/dev/null | sort -V | tail -n 1 || true
done

exit "$FAIL"
