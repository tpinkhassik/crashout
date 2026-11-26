"""DFlash 2 drafter training on PEAR trajectories: NeMo AutoModel's TrainDFlash2Recipe with three changes.

1. Starts from an existing drafter (recipe_args.init_draft_path); the stock recipe refuses a warm start.
2. Reads trajectories as exact token ids with PEAR's own mask of the tokens it generated (data/*.jsonl rows of
   {"input_ids": [...], "loss_mask": [...]}), not chat messages the recipe would re-render.
3. --eval-only: the validation metrics of the starting drafter, no training (the baselines);
   --eval-drafters=<dir>,<dir>: several drafters on the val trajectories from one target forward each.

    python train_drafter.py --config configs/dflash2_pear.yaml [--eval-only | --eval-drafters=a,b] [--recipe_args.x=y]
"""

from __future__ import annotations

import copy
import glob
import json
import os
import sys

import torch
from safetensors.torch import load_file
from torch.utils.data import DataLoader, Dataset, DistributedSampler

import nemo_automodel.recipes.speculative_decoding.train_dflash as train_dflash
from nemo_automodel.components.config._arg_parser import parse_args_and_load_config
from nemo_automodel.recipes.speculative_decoding.train_dflash2 import TrainDFlash2Recipe


class TokenTrajectories(Dataset):
    """One trajectory per row, truncated to seq_length tokens."""

    def __init__(self, path: str, seq_length: int):
        self.rows = []
        with open(path) as f:
            for line in f:
                row = json.loads(line)
                ids, mask = row["input_ids"][:seq_length], row["loss_mask"][:seq_length]
                assert len(ids) == len(mask), path
                self.rows.append((ids, mask))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        ids, mask = self.rows[i]
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "loss_mask": torch.tensor(mask, dtype=torch.long),
            "attention_mask": torch.ones(len(ids), dtype=torch.long),
        }


def _collate(features):
    assert len(features) == 1, "micro_batch_size must be 1: trajectories are not padded"
    return {k: v.unsqueeze(0) for k, v in features[0].items()}


def build_token_dataloader(data_path, seq_length, batch_size, shuffle, distributed=False, shuffle_seed=42, **_):
    dataset = TokenTrajectories(data_path, seq_length)
    sampler = DistributedSampler(dataset, shuffle=shuffle, seed=shuffle_seed) if distributed else None
    generator = torch.Generator().manual_seed(shuffle_seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle and sampler is None,
        sampler=sampler,
        collate_fn=_collate,
        generator=generator,
    )


def load_drafter(path: str, device) -> dict[str, torch.Tensor]:
    """A drafter directory's weights: the published model.safetensors or AutoModel's consolidated shards."""
    files = sorted(glob.glob(os.path.join(path, "*.safetensors")))
    assert files, f"no .safetensors in {path}"
    weights = {}
    for f in files:
        weights.update(load_file(f, device=str(device)))
    return weights


class PearDFlash2Recipe(TrainDFlash2Recipe):
    def setup(self):
        super().setup()
        path = self.cfg.recipe_args.get("init_draft_path", None)
        if path:
            weights = load_drafter(path, self.device)
            draft = getattr(self.draft_model, "module", self.draft_model)
            missing, unexpected = draft.load_state_dict(weights, strict=False)
            if missing or unexpected:
                raise RuntimeError(f"drafter {path}: missing {missing}, unexpected {unexpected}")
            print(f"pearflash: drafter initialized from {path} ({len(weights)} tensors)", flush=True)


@torch.no_grad()
def eval_drafters(recipe: PearDFlash2Recipe, paths: list[str], seed: int = 0) -> dict[str, dict]:
    """Validation metrics of several drafters from one target forward per trajectory: the target is the cost. Each
    drafter sees the same sampled blocks (the RNG is reset before each)."""
    rc = recipe.cfg.recipe_args
    modules = {}
    for path in paths:
        draft = copy.deepcopy(getattr(recipe.draft_model, "module", recipe.draft_model))
        draft.load_state_dict(load_drafter(path, recipe.device))
        # a temporary swap the recipe's own __setattr__ refuses for tracked state (checkpointing): eval only
        saved = recipe.draft_model
        object.__setattr__(recipe, "draft_model", draft)
        modules[path] = recipe._build_trainer_module(rc.get("attention_backend", "flex_attention"), rc)
        modules[path].to(recipe.device).eval()
        object.__setattr__(recipe, "draft_model", saved)
    sums = {p: torch.zeros(6, device=recipe.device, dtype=torch.float64) for p in paths}
    for i, batch in enumerate(recipe.val_dataloader):
        batch = {k: v.to(recipe.device) for k, v in batch.items()}
        tb = recipe.target_wrapper.generate_batch(
            input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], loss_mask=batch["loss_mask"]
        )
        for path, module in modules.items():
            torch.manual_seed(seed + i)
            object.__setattr__(recipe, "trainer_module", module)
            try:
                m = recipe._run_trainer_step(tb)
            except train_dflash.NoValidAnchorsError:
                continue
            sums[path] += torch.stack([
                m.accept_len_sum.double(), m.valid_blocks.double(), m.correct_tokens.double(),
                m.valid_tokens.double(), m.base_accept_len_sum.double(), m.loss.double() * m.loss_weight.double(),
            ])
        print(f"pearflash eval: {i + 1}/{len(recipe.val_dataloader)} trajectories", flush=True)
    out = {}
    for path, s in sums.items():
        s = s.tolist()
        out[path] = {"accept_len": s[0] / max(s[1], 1), "base_accept_len": s[4] / max(s[1], 1),
                     "accuracy": s[2] / max(s[3], 1), "blocks": s[1], "tokens": s[3]}
    return out


def main():
    eval_only = "--eval-only" in sys.argv
    if eval_only:
        sys.argv.remove("--eval-only")
    drafters = None
    for arg in list(sys.argv):
        if arg.startswith("--eval-drafters="):
            drafters = arg.split("=", 1)[1].split(",")
            sys.argv.remove(arg)
    train_dflash.build_eagle3_dataloader = build_token_dataloader
    cfg = parse_args_and_load_config()
    recipe = PearDFlash2Recipe(cfg)
    recipe.setup()
    if eval_only or drafters:
        result = eval_drafters(recipe, drafters) if drafters else recipe._run_eval()
        out = os.path.join(cfg.recipe_args.output_dir, "eval.json")
        os.makedirs(cfg.recipe_args.output_dir, exist_ok=True)
        with open(out, "w") as f:
            json.dump(result, f, indent=1)
        print("pearflash eval:", json.dumps(result), flush=True)
    else:
        recipe.run_train_validation_loop()


if __name__ == "__main__":
    main()
