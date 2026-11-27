#!/usr/bin/env bash
#SBATCH --job-name=pearflash-gpu-smoke
#SBATCH --account=oasys
#SBATCH --partition=khattab-h200
#SBATCH --qos=oasys-main
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=192G
#SBATCH --time=00:20:00
#SBATCH --output=/data/oasys/jacobli/server-logs/%x-%j.out

set -euo pipefail
REPO=/data/oasys/jacobli/pearflash-clean
source "$REPO/scripts/env.sh"
export PYTHONPATH=/data/oasys/jacobli/Automodel${PYTHONPATH:+:$PYTHONPATH}

SMOKE_DIR=/data/oasys/jacobli/pearwork/runs/gpu_smoke_${SLURM_JOB_ID:-local}
mkdir -p "$SMOKE_DIR/data"
cd "$REPO"

echo "=== 1. Convert real multimodal episode ==="
python3 convert.py /data/oasys/jacobli/pearwork/runs/verify_mm_1ep --out "$SMOKE_DIR/data" --val-trials ""
cp "$SMOKE_DIR/data/train.jsonl" "$SMOKE_DIR/data/val.jsonl"

echo "=== 2. Verify vision tower changes 27B PEAR hidden states + test D-PACE/KL/EAL ==="
"$AUTOMODEL_PY" -u -c "
import sys, torch
sys.path.insert(0, '$REPO')
import train_drafter as td
import nemo_automodel.recipes.speculative_decoding.train_dflash as train_dflash
from nemo_automodel.components.config._arg_parser import parse_args_and_load_config

train_dflash.build_eagle3_dataloader = td.build_token_dataloader
train_dflash.packing_kwargs = td._multimodal_packing_kwargs

sys.argv = [
    'train_drafter.py',
    '--config', '$REPO/configs/dflash2_pear.yaml',
    '--recipe_args.train_data_path=$SMOKE_DIR/data/train.jsonl',
    '--recipe_args.val_data_path=$SMOKE_DIR/data/val.jsonl',
    '--recipe_args.output_dir=$SMOKE_DIR/out_kl',
    '--checkpoint.checkpoint_dir=$SMOKE_DIR/out_kl/checkpoints',
    '--recipe_args.num_epochs=1',
    '--recipe_args.grad_accumulation_steps=1',
    '--recipe_args.loss_type=dpace',
    '--recipe_args.distill_loss=kl',
    '--recipe_args.ckpt_every_steps=1',
]
cfg = parse_args_and_load_config()
recipe = td.PearDFlash2Recipe(cfg)
recipe.setup()

# Verify vision-conditioned hidden states differ from text-only hidden states on real 27B PEAR!
batch = next(iter(recipe.train_dataloader))
batch = {k: v.to(recipe.device) for k, v in batch.items()}
tb_mm = recipe.target_wrapper.generate_batch(
    input_ids=batch['input_ids'],
    attention_mask=batch['attention_mask'],
    loss_mask=batch['loss_mask'],
    pixel_values=batch['pixel_values'],
    image_grid_thw=batch['image_grid_thw'],
)
tb_txt = recipe.target_wrapper.generate_batch(
    input_ids=batch['input_ids'],
    attention_mask=batch['attention_mask'],
    loss_mask=batch['loss_mask'],
)
diff = (tb_mm.hidden_states.float() - tb_txt.hidden_states.float()).abs().max().item()
print(f'GPU CHECK: mm vs text-only hidden_states max_abs_diff = {diff:.4f}', flush=True)
assert diff > 0.1, f'Vision tower had no effect on hidden states (diff={diff})!'
assert tb_mm.final_hidden is not None and tb_mm.final_hidden.shape[-1] == 5120

# Test KL step + backward
m_kl = recipe._run_trainer_step(tb_mm)
assert torch.isfinite(m_kl.loss), f'non-finite KL loss: {m_kl.loss}'
m_kl.loss.backward()
print(f'GPU CHECK KL: loss={m_kl.loss.item():.4f} acc={m_kl.accuracy.item():.4f} accept_len={m_kl.accept_len.item():.3f}', flush=True)
recipe.optimizer.zero_grad(set_to_none=True)

# Test EAL step + backward
recipe.trainer_module.distill_loss = 'eal'
m_eal = recipe._run_trainer_step(tb_mm)
assert torch.isfinite(m_eal.loss), f'non-finite EAL loss: {m_eal.loss}'
m_eal.loss.backward()
print(f'GPU CHECK EAL: loss={m_eal.loss.item():.4f} acc={m_eal.accuracy.item():.4f} accept_len={m_eal.accept_len.item():.3f}', flush=True)
recipe.optimizer.zero_grad(set_to_none=True)

# Test full training loop + consolidated checkpoint save (1 epoch, D-PACE + KL)
recipe.trainer_module.distill_loss = 'kl'
recipe.run_train_validation_loop()
print('GPU CHECK: full train+val+checkpoint loop PASSED!', flush=True)
"

echo "=== 3. Verify saved consolidated checkpoint config ==="
CKPT=$(ls -d "$SMOKE_DIR"/out_kl/checkpoints/epoch_*_step_*/model/consolidated | head -n 1)
echo "Saved checkpoint: $CKPT"
python3 -c "
import json, glob, os
cfg = json.load(open('$CKPT/config.json'))
assert cfg['architectures'] == ['DFlash2DraftModel'], cfg['architectures']
assert cfg['is_causal'] is False
st = glob.glob('$CKPT/*.safetensors')
assert st, 'no safetensors saved'
print('CHECKPOINT OK:', cfg['architectures'], 'safetensors:', [os.path.basename(x) for x in st])
"
echo "=== ALL GPU SMOKE CHECKS PASSED ==="
