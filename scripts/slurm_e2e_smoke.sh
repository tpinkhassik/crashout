#!/usr/bin/env bash
#SBATCH --job-name=pearflash-e2e-smoke
#SBATCH --account=oasys
#SBATCH --partition=khattab-h200
#SBATCH --qos=oasys-main
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=00:40:00
#SBATCH --output=/data/oasys/jacobli/server-logs/%x-%j.out

# True end-to-end smoke test on 1x H200:
#   1. Collect 4 multimodal LIBERO episodes (with lossless PNG images)
#   2. Convert with strict 1:1 image <-> <|image_pad|> alignment
#   3. Train DFlash 2 (multimodal D-PACE + Soft KL, 2 epochs) & export consolidated checkpoint
#   4. Serve THAT exact checkpoint in live vLLM 0.28.0 DFlash 2 on LIBERO & print live acceptance length

set -euo pipefail
REPO=/data/oasys/jacobli/pearflash-clean
source "$REPO/scripts/env.sh"
export PYTHONPATH=/data/oasys/jacobli/Automodel${PYTHONPATH:+:$PYTHONPATH}

SMOKE_ROOT=/data/oasys/jacobli/pearwork/runs/e2e_smoke_${SLURM_JOB_ID:-local}
mkdir -p "$SMOKE_ROOT/data"
cd "$REPO"

cat > "$SMOKE_ROOT/episodes_4.json" << 'EOF'
{
 "env_class": "pear.envs.libero.env.LiberoEnv",
 "data_source": "suite",
 "env": {
  "suite": ["libero_goal"],
  "task_id": "0-3",
  "trial_id": "0-0"
 }
}
EOF

echo "=== STEP 1: Collect 4 multimodal LIBERO episodes (capped at 8k tok/ep for speed) ==="
RAY_PORT=6395 RAY_TEMP_DIR=/var/tmp/$USER/pear/ray_6395_${SLURM_JOB_ID:-0} \
  SESSIONS_PER_REPLICA=4 MAX_RESPONSE=8000 \
  EPISODES="$SMOKE_ROOT/episodes_4.json" RUN="$SMOKE_ROOT/collect" \
  bash "$REPO/scripts/collect.sh" \
    transfer_queue.backend.SimpleStorage.num_data_storage_units=4 \
    run_sizes.seqs_per_agent_worker=1

echo "=== STEP 2: Convert & verify 1:1 image-to-token alignment ==="
python3 "$REPO/convert.py" "$SMOKE_ROOT/collect" --out "$SMOKE_ROOT/data" --val-trials ""
# Use 3 eps for train, 1 ep for val
head -n 3 "$SMOKE_ROOT/data/train.jsonl" > "$SMOKE_ROOT/data/train_split.jsonl"
tail -n 1 "$SMOKE_ROOT/data/train.jsonl" > "$SMOKE_ROOT/data/val_split.jsonl"
mv "$SMOKE_ROOT/data/train_split.jsonl" "$SMOKE_ROOT/data/train.jsonl"
mv "$SMOKE_ROOT/data/val_split.jsonl" "$SMOKE_ROOT/data/val.jsonl"

echo "=== STEP 3: Train multimodal DFlash 2 (D-PACE + Soft KL, 2 epochs) ==="
"$AUTOMODEL_PY" "$REPO/train_drafter.py" \
  --config "$REPO/configs/dflash2_pear.yaml" \
  --recipe_args.train_data_path="$SMOKE_ROOT/data/train.jsonl" \
  --recipe_args.val_data_path="$SMOKE_ROOT/data/val.jsonl" \
  --recipe_args.output_dir="$SMOKE_ROOT/train" \
  --checkpoint.checkpoint_dir="$SMOKE_ROOT/train/checkpoints" \
  --recipe_args.num_epochs=2 \
  --recipe_args.grad_accumulation_steps=1 \
  --recipe_args.loss_type=dpace \
  --recipe_args.distill_loss=kl \
  --recipe_args.ckpt_every_steps=100 \
  --checkpoint.save_consolidated=true

CKPT=$(ls -d "$SMOKE_ROOT"/train/checkpoints/epoch_*_step_*/model/consolidated | sort -V | tail -n 1)
echo "Exported checkpoint: $CKPT"
test -f "$CKPT/config.json"

echo "=== STEP 4: Live vLLM 0.28.0 DFlash 2 serving eval of our newly trained checkpoint ==="
RAY_PORT=6396 RAY_TEMP_DIR=/var/tmp/$USER/pear/ray_6396_${SLURM_JOB_ID:-0} \
  SESSIONS_PER_REPLICA=1 MAX_RESPONSE=4000 \
  DRAFT="$CKPT" EPISODES="$REPO/episodes/smoke_1ep.json" RUN="$SMOKE_ROOT/serve_eval" \
  bash "$REPO/scripts/bench_serving.sh"

echo "=== STEP 5: Parse live serving metrics ==="
python3 "$REPO/parse_serving.py" "$SMOKE_ROOT/serve_eval"
echo "=== END-TO-END SMOKE TEST PASSED 100% ==="
