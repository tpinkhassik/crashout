"""Multimodal DFlash 2 drafter distillation on PEAR LIBERO trajectories.

Extends NeMo AutoModel's TrainDFlash2Recipe with five production fixes:
1. Vision-conditioned target forward: passes exact camera images (pixel_values + image_grid_thw) into
   Qwen3_5ForConditionalGeneration so the 5 conditioning layers match live serving. (--text-only for ablation.)
2. Image-aligned sequence slicing: never cuts inside an image token block, and supports random/tail windowing
   for >64k-token episodes so late-episode turns are trained on without breaking image alignment.
3. Warm-start from Inco's DFlash 2 drafter (recipe_args.init_draft_path), guarded against clobbering
   checkpoint.restore_from on resume.
4. vLLM-compatible checkpoint config: stamps architectures=["DFlash2DraftModel"] so every saved checkpoint
   serves directly in vLLM 0.28.0 without manual config edits.
5. Distillation objective ladder: supports stock hard CE (loss_type=dflash), D-PACE (loss_type=dpace),
   Soft-target KL (distill_loss=kl), and Expected Accepted Length (distill_loss=eal) computed only at
   the sampled anchor-block positions (no full-sequence vocab logit allocation).

Usage:
    python train_drafter.py --config configs/dflash2_pear.yaml [--eval-only | --eval-drafters=a,b]
"""

from __future__ import annotations

import copy
import glob
import inspect
import json
import os
import random
import sys
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from transformers import AutoImageProcessor

import nemo_automodel.recipes.speculative_decoding.train_dflash as train_dflash
from nemo_automodel.components.config._arg_parser import parse_args_and_load_config
from nemo_automodel.components.speculative.dflash.core import _to_full_tensor, compute_acceptance_stats
from nemo_automodel.components.speculative.dflash.dflash2_core import DFlash2StepMetrics, DFlash2TrainerModule
from nemo_automodel.components.speculative.dflash.target import DFlashTargetBatch, HFDFlashTargetModel
from nemo_automodel.recipes.speculative_decoding.train_dflash2 import TrainDFlash2Recipe

IMAGE_PAD_TOKEN_ID = 248056
VISION_START_TOKEN_ID = 248053
VISION_END_TOKEN_ID = 248054
TOKENS_PER_IMAGE = 256


def _find_image_spans(ids: list[int]) -> list[tuple[int, int]]:
    """Return sorted [(start, end), ...] spans covering every image block (including vision start/end if present)."""
    spans: list[tuple[int, int]] = []
    n = len(ids)
    i = 0
    while i < n:
        if ids[i] == IMAGE_PAD_TOKEN_ID:
            j = i
            while j < n and ids[j] == IMAGE_PAD_TOKEN_ID:
                j += 1
            s = i - 1 if i > 0 and ids[i - 1] == VISION_START_TOKEN_ID else i
            e = j + 1 if j < n and ids[j] == VISION_END_TOKEN_ID else j
            spans.append((s, e))
            i = e
        else:
            i += 1
    return spans


def slice_multimodal_trajectory(
    ids: list[int],
    mask: list[int],
    image_paths: list[str],
    seq_length: int,
    *,
    window_long: bool = False,
    rng: random.Random | None = None,
) -> tuple[list[int], list[int], list[str]]:
    """Slice a trajectory to <= seq_length tokens without ever splitting an image block.

    Guarantees that kept_ids.count(IMAGE_PAD_TOKEN_ID) == len(kept_images) * TOKENS_PER_IMAGE
    whenever image_paths is non-empty.
    """
    n = len(ids)
    if n <= seq_length:
        if image_paths:
            n_pad = ids.count(IMAGE_PAD_TOKEN_ID)
            assert len(image_paths) * TOKENS_PER_IMAGE == n_pad, (
                f"image/token mismatch: {len(image_paths)} images vs {n_pad} image_pad tokens"
            )
        return ids, mask, list(image_paths)

    spans = _find_image_spans(ids)
    if window_long and rng is not None and rng.random() < 0.5:
        max_start = n - seq_length
        start = rng.randint(0, max_start)
        end = start + seq_length
    else:
        start = 0
        end = seq_length

    # Snap start forward past any image span it lands inside, and end backward before any image span it lands inside.
    for s, e in spans:
        if s < start < e:
            start = e
        if s < end < e:
            end = s

    if end <= start:
        start, end = 0, seq_length
        for s, e in spans:
            if s < end < e:
                end = s

    kept_ids = ids[start:end]
    kept_mask = mask[start:end]

    if not image_paths:
        return kept_ids, kept_mask, []

    before_pad = ids[:start].count(IMAGE_PAD_TOKEN_ID)
    kept_pad = kept_ids.count(IMAGE_PAD_TOKEN_ID)
    assert before_pad % TOKENS_PER_IMAGE == 0, f"internal error: start={start} split an image ({before_pad})"
    assert kept_pad % TOKENS_PER_IMAGE == 0, f"internal error: end={end} split an image ({kept_pad})"
    img_start = before_pad // TOKENS_PER_IMAGE
    img_count = kept_pad // TOKENS_PER_IMAGE
    kept_images = image_paths[img_start : img_start + img_count]
    assert len(kept_images) == img_count, (
        f"image slice out of range: needed [{img_start}:{img_start + img_count}] from {len(image_paths)} images"
    )
    return kept_ids, kept_mask, kept_images


class MultimodalTokenTrajectories(Dataset):
    """One trajectory per row, image-aligned to <= seq_length tokens."""

    def __init__(
        self,
        path: str,
        seq_length: int,
        image_processor=None,
        *,
        text_only: bool = False,
        window_long: bool = False,
        seed: int = 42,
    ):
        self.seq_length = seq_length
        self.image_processor = None if text_only else image_processor
        self.text_only = text_only
        self.window_long = window_long
        self.rng = random.Random(seed)
        self.rows: list[tuple[list[int], list[int], list[str]]] = []
        with open(path) as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                ids, mask = row["input_ids"], row["loss_mask"]
                assert len(ids) == len(mask), f"input_ids/loss_mask length mismatch in {path}"
                img_paths = [] if text_only else list(row.get("image_paths", []))
                if not text_only:
                    assert img_paths, (
                        f"row {row.get('uid')} in {path} has no image_paths; "
                        "pass --recipe_args.text_only=true to run text-only ablation explicitly"
                    )
                self.rows.append((ids, mask, img_paths))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        raw_ids, raw_mask, raw_imgs = self.rows[i]
        ids, mask, img_paths = slice_multimodal_trajectory(
            raw_ids, raw_mask, raw_imgs, self.seq_length, window_long=self.window_long, rng=self.rng
        )
        item = {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "loss_mask": torch.tensor(mask, dtype=torch.long),
            "attention_mask": torch.ones(len(ids), dtype=torch.long),
        }
        if not self.text_only and img_paths and self.image_processor is not None:
            pil_images = []
            for p in img_paths:
                with Image.open(p) as im:
                    pil_images.append(im.convert("RGB"))
            mm = self.image_processor(images=pil_images, return_tensors="pt")
            item["pixel_values"] = mm["pixel_values"]
            item["image_grid_thw"] = mm["image_grid_thw"]
        return item


_SEQ_KEYS = {"input_ids", "loss_mask", "attention_mask"}


def _collate(features):
    assert len(features) == 1, "micro_batch_size must be 1: trajectories are not padded"
    row = features[0]
    out = {}
    for k, v in row.items():
        # Sequence tensors become [1, S]; pixel_values [N_patches, D] and image_grid_thw [N_img, 3] stay 2D!
        out[k] = v.unsqueeze(0) if k in _SEQ_KEYS else v
    return out


_ACTIVE_IMAGE_PROCESSOR = None
_ACTIVE_TEXT_ONLY = False
_ACTIVE_WINDOW_LONG = True


def build_token_dataloader(
    data_path, seq_length, batch_size, shuffle, distributed=False, shuffle_seed=42, dp_mesh=None, **_
):
    dataset = MultimodalTokenTrajectories(
        data_path,
        seq_length,
        image_processor=_ACTIVE_IMAGE_PROCESSOR,
        text_only=_ACTIVE_TEXT_ONLY,
        window_long=_ACTIVE_WINDOW_LONG and shuffle,
        seed=shuffle_seed,
    )
    if distributed:
        if dp_mesh is not None:
            sampler = DistributedSampler(
                dataset,
                num_replicas=dp_mesh.size(),
                rank=dp_mesh.get_local_rank(),
                shuffle=shuffle,
                seed=shuffle_seed,
            )
        else:
            sampler = DistributedSampler(dataset, shuffle=shuffle, seed=shuffle_seed)
    else:
        sampler = None
    generator = torch.Generator().manual_seed(shuffle_seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle and sampler is None,
        sampler=sampler,
        collate_fn=_collate,
        generator=generator,
    )


_ORIG_PACKING_KWARGS = train_dflash.packing_kwargs


def _multimodal_packing_kwargs(batch: dict) -> dict:
    kw = dict(_ORIG_PACKING_KWARGS(batch))
    if "pixel_values" in batch and batch["pixel_values"] is not None:
        kw["pixel_values"] = batch["pixel_values"]
    if "image_grid_thw" in batch and batch["image_grid_thw"] is not None:
        kw["image_grid_thw"] = batch["image_grid_thw"]
    return kw


@dataclass
class PearTargetBatch(DFlashTargetBatch):
    final_hidden: torch.Tensor | None = None  # [B, S, H] post-norm hidden state for on-demand teacher logits


class MultimodalHFDFlashTargetModel(HFDFlashTargetModel):
    """HFDFlashTargetModel extended with VLM pixel_values/image_grid_thw and optional final-norm hidden capture."""

    def __init__(self, model, target_layer_ids, *, capture_final_hidden: bool = False, cp_mesh=None):
        super().__init__(model, target_layer_ids=target_layer_ids, capture_logits=False, cp_mesh=cp_mesh)
        self.capture_final_hidden = bool(capture_final_hidden)

    def _get_final_norm(self):
        if hasattr(self.model, "model") and hasattr(self.model.model, "language_model"):
            return self.model.model.language_model.norm
        if hasattr(self.model, "model") and hasattr(self.model.model, "norm"):
            return self.model.model.norm
        raise ValueError("Cannot locate final norm module for teacher logit distillation")

    @torch.no_grad()
    def generate_batch(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        loss_mask: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        seq_lens: torch.Tensor | None = None,
        doc_remaining: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
    ) -> PearTargetBatch:
        layers = self._get_transformer_layers()
        captured: dict[int, torch.Tensor] = {}
        final_hidden_box: list[torch.Tensor] = []
        handles = []

        def _make_hook(layer_id: int):
            def _hook(_module, _inputs, outputs):
                captured[layer_id] = outputs[0] if isinstance(outputs, tuple) else outputs

            return _hook

        for layer_id in self.target_layer_ids:
            handles.append(layers[layer_id].register_forward_hook(_make_hook(layer_id)))

        if self.capture_final_hidden:
            def _norm_hook(_module, _inputs, outputs):
                final_hidden_box.append(outputs[0] if isinstance(outputs, tuple) else outputs)

            handles.append(self._get_final_norm().register_forward_hook(_norm_hook))

        forward_params = inspect.signature(self.model.forward).parameters
        extra_kwargs = {
            name: False for name in ("output_hidden_states", "output_attentions", "use_cache") if name in forward_params
        }
        if pixel_values is not None:
            param_dtype = next(self.model.parameters()).dtype
            extra_kwargs["pixel_values"] = pixel_values.to(device=input_ids.device, dtype=param_dtype)
        if image_grid_thw is not None:
            extra_kwargs["image_grid_thw"] = image_grid_thw.to(device=input_ids.device, dtype=torch.long)
            # Qwen3.5 M-RoPE requires mm_token_type_ids (0=text, 1=image, 2=video).
            extra_kwargs["mm_token_type_ids"] = (input_ids == IMAGE_PAD_TOKEN_ID).to(dtype=torch.int32)

        order = list(self.target_layer_ids)
        try:
            self.model(input_ids=input_ids, attention_mask=attention_mask, **extra_kwargs)
            self._check_captured(captured)
        finally:
            for handle in handles:
                handle.remove()

        hidden_states = torch.cat([captured[layer_id] for layer_id in order], dim=-1)
        final_hidden = final_hidden_box[0] if final_hidden_box else None
        return PearTargetBatch(
            hidden_states=hidden_states,
            input_ids=input_ids,
            attention_mask=attention_mask,
            loss_mask=loss_mask,
            logits=None,
            position_ids=position_ids,
            seq_lens=seq_lens,
            doc_remaining=doc_remaining,
            final_hidden=final_hidden,
        )


def _apply_temperature_top_p(
    logits: torch.Tensor, temperature: float = 1.0, top_p: float = 1.0, chunk_size: int = 128
) -> torch.Tensor:
    """Convert logits [..., V] to probabilities after optional temperature and top-p nucleus filtering.

    Processes along the flattened leading dimension in chunks to avoid allocating a multi-GB full-vocab
    sort index tensor when num_anchors is large (e.g. 1024+).
    """
    orig_shape = logits.shape
    v = orig_shape[-1]
    flat = logits.reshape(-1, v)
    inv_t = 1.0 / max(temperature, 1e-6)
    if top_p >= 1.0:
        return F.softmax(flat.float() * inv_t, dim=-1).view(orig_shape)

    out = torch.empty_like(flat, dtype=logits.dtype)
    for start in range(0, flat.size(0), chunk_size):
        chunk = flat[start : start + chunk_size].float() * inv_t
        probs = F.softmax(chunk, dim=-1)
        sorted_probs, sorted_idx = torch.sort(probs, dim=-1, descending=True)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        remove = (cum_probs - sorted_probs) > top_p
        sorted_probs = sorted_probs.masked_fill(remove, 0.0)
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        filtered = torch.zeros_like(probs).scatter(-1, sorted_idx, sorted_probs)
        out[start : start + chunk_size] = filtered.to(logits.dtype)
    return out.view(orig_shape)


class PearDFlash2TrainerModule(DFlash2TrainerModule):
    """DFlash 2 trainer supporting hard CE / D-PACE plus optional Soft-KL or Expected Accepted Length (EAL) loss."""

    def __init__(
        self,
        *args,
        distill_loss: str = "ce",
        distill_alpha: float = 0.5,
        distill_temperature: float = 1.0,
        distill_top_p: float = 0.95,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if distill_loss not in ("ce", "kl", "eal"):
            raise ValueError(f"Unsupported distill_loss={distill_loss!r}; expected 'ce', 'kl', or 'eal'.")
        self.distill_loss = distill_loss
        self.distill_alpha = float(distill_alpha)
        self.distill_temperature = float(distill_temperature)
        self.distill_top_p = float(distill_top_p)

    def forward(
        self,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        loss_mask: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        seq_lens: torch.Tensor | None = None,
        doc_remaining: torch.Tensor | None = None,
        label_ids: torch.Tensor | None = None,
        final_hidden: torch.Tensor | None = None,
    ) -> DFlash2StepMetrics:
        if self.distill_loss == "ce":
            return super().forward(
                input_ids=input_ids,
                hidden_states=hidden_states,
                loss_mask=loss_mask,
                position_ids=position_ids,
                seq_lens=seq_lens,
                doc_remaining=doc_remaining,
                label_ids=label_ids,
            )

        assert final_hidden is not None, f"distill_loss={self.distill_loss!r} requires target final_hidden"
        bsz, seq_len = input_ids.shape
        supervision_ids = self._resolve_supervision_ids(input_ids, label_ids)
        anchor_positions, block_keep_mask, noise_embedding, full_position_ids, dflash_attn_mask, _ = (
            self._prepare_block_inputs(
                input_ids, loss_mask, position_ids=position_ids, seq_lens=seq_lens, doc_remaining=doc_remaining
            )
        )
        output_hidden = self.draft_model(
            position_ids=full_position_ids,
            noise_embedding=noise_embedding,
            target_hidden=hidden_states,
            attention_mask=dflash_attn_mask,
        )
        logits = _to_full_tensor(self.draft_model.compute_logits(output_hidden, self.lm_head))

        n, bs = anchor_positions.size(1), self.block_size
        _, target_ids, block_mask = self._build_block_targets(
            supervision_ids, loss_mask, anchor_positions, block_keep_mask, seq_len, doc_remaining=doc_remaining
        )
        pred_hidden = output_hidden.view(bsz, n, bs, -1)[:, :, 1:, :]
        pred_logits = logits.view(bsz, n, bs, -1)[:, :, 1:, :]
        pred_targets = target_ids[:, :, 1:]
        pred_mask = block_mask[:, :, 1:]

        loss_fn = self.loss_fn
        loss_details = loss_fn.forward_with_token_nll(
            pred_logits, pred_targets, pred_mask, num_tokens=None, total_blocks=self.num_anchors
        )
        base_token_nll = loss_details.token_nll
        base_ce_loss = loss_details.output.total_loss

        # Gather teacher final hidden ONLY at the N*(bs-1) predicted positions:
        # pred_logits[:, :, k-1] predicts token (anchor + k), whose teacher distribution is lm_head(h[anchor + k - 1]).
        offsets = torch.arange(bs - 1, device=input_ids.device, dtype=torch.long).view(1, 1, bs - 1)
        teacher_pos = (anchor_positions.unsqueeze(-1) + offsets).clamp(0, seq_len - 1)  # [B, N, bs-1]
        flat_pos = teacher_pos.view(bsz, -1).unsqueeze(-1).expand(-1, -1, final_hidden.size(-1))
        teacher_h = torch.gather(final_hidden, 1, flat_pos).view(bsz, n, bs - 1, -1)
        with torch.no_grad():
            teacher_logits = _to_full_tensor(self.lm_head(teacher_h))
            teacher_probs = _apply_temperature_top_p(
                teacher_logits, temperature=self.distill_temperature, top_p=self.distill_top_p
            )

        if self.distill_loss == "kl":
            draft_log_probs = F.log_softmax(pred_logits.float() / max(self.distill_temperature, 1e-6), dim=-1)
            # Soft cross-entropy H(p, q) = -sum p log q (same gradient as Forward KL(p || q))
            soft_ce_per_tok = -(teacher_probs * draft_log_probs).sum(dim=-1)
            distill_term, _ = loss_fn.weighted_mean(
                soft_ce_per_tok, base_token_nll, pred_mask, value_mask=pred_mask, total_blocks=self.num_anchors
            )
        else:  # "eal": direct Expected Accepted Length maximization
            draft_probs = F.softmax(pred_logits.float() / max(self.distill_temperature, 1e-6), dim=-1)
            # Per-position speculative acceptance probability alpha_k = sum_x min(p_k(x), q_k(x))
            alpha = torch.minimum(teacher_probs, draft_probs).sum(dim=-1) * pred_mask.float()
            # Expected accepted draft tokens in a block = sum_{k=1}^{bs-1} prod_{j=1}^k alpha_j
            cum_accept = torch.cumprod(alpha.clamp(min=1e-7), dim=-1) * pred_mask.float()
            block_valid = (pred_mask.sum(dim=-1) > 0).float()
            mean_eal = (cum_accept.sum(dim=-1) * block_valid).sum() / block_valid.sum().clamp_min(1.0)
            distill_term = 1.0 - mean_eal / float(bs - 1)

        combined_base = (1.0 - self.distill_alpha) * base_ce_loss + self.distill_alpha * distill_term

        scores, candidate_ids, target_index, has_target = self._selector_scores(pred_hidden, pred_logits, target_ids)
        selector_mask = pred_mask * has_target.to(pred_mask.dtype)
        selector_nll = F.cross_entropy(
            scores.reshape(-1, scores.shape[-1]).float(), target_index.reshape(-1), reduction="none"
        ).view_as(selector_mask)
        selector_loss, selector_loss_denominator = loss_fn.weighted_mean(
            selector_nll, base_token_nll, pred_mask, value_mask=selector_mask, total_blocks=self.num_anchors
        )
        loss = combined_base + self.selector_loss_weight * selector_loss

        with torch.no_grad():
            eval_mask = pred_mask.bool()
            valid_tokens = pred_mask.sum()
            selected_ids = candidate_ids.gather(-1, scores.argmax(dim=-1, keepdim=True)).squeeze(-1)
            correct_tokens = ((selected_ids == pred_targets) & eval_mask).sum()
            accept_len, accept_len_sum, valid_blocks = compute_acceptance_stats(selected_ids, pred_targets, eval_mask)
            base_ids = loss_details.pred_ids
            base_correct_tokens = ((base_ids == pred_targets) & eval_mask).sum()
            base_accept_len, base_accept_len_sum, _ = compute_acceptance_stats(base_ids, pred_targets, eval_mask)
            denominator = valid_tokens.clamp_min(1)

        return DFlash2StepMetrics(
            loss=loss,
            loss_weight=loss_details.denominator,
            accuracy=(correct_tokens / denominator).detach(),
            valid_tokens=valid_tokens.detach(),
            correct_tokens=correct_tokens.detach(),
            accept_len=accept_len.detach(),
            accept_len_sum=accept_len_sum.detach(),
            valid_blocks=valid_blocks.detach(),
            base_loss=combined_base,
            selector_loss=selector_loss,
            selector_loss_denominator=selector_loss_denominator,
            base_accuracy=(base_correct_tokens / denominator).detach(),
            base_correct_tokens=base_correct_tokens.detach(),
            base_accept_len=base_accept_len.detach(),
            base_accept_len_sum=base_accept_len_sum.detach(),
            candidate_recall=(selector_mask.sum() / denominator).detach(),
        )


def load_drafter(path: str, device) -> dict[str, torch.Tensor]:
    """Load a drafter directory's weights (published model.safetensors or consolidated shards)."""
    files = sorted(glob.glob(os.path.join(path, "*.safetensors")))
    assert files, f"no .safetensors in {path}"
    weights = {}
    for f in files:
        weights.update(load_file(f, device=str(device)))
    return weights


class PearDFlash2Recipe(TrainDFlash2Recipe):
    def _build_qwen3_draft_config(self, *args, **kwargs):
        cfg = super()._build_qwen3_draft_config(*args, **kwargs)
        # Match vLLM 0.28.0's expected DFlash 2 architecture name so saved checkpoints serve out of the box.
        cfg.architectures = ["DFlash2DraftModel"]
        return cfg

    def _build_target_wrapper(self, target_layer_ids: list[int]):
        distill_loss = str(self.cfg.recipe_args.get("distill_loss", "ce") or "ce")
        return MultimodalHFDFlashTargetModel(
            self.target_model,
            target_layer_ids=target_layer_ids,
            capture_final_hidden=(distill_loss != "ce"),
            cp_mesh=getattr(self, "cp_mesh", None),
        )

    def _build_trainer_module(self, attention_backend: str, recipe_cfg):
        return PearDFlash2TrainerModule(
            draft_model=self.draft_model,
            target_lm_head=self.target_model.get_output_embeddings(),
            target_embed_tokens=self.target_model.get_input_embeddings(),
            mask_token_id=self.mask_token_id,
            block_size=self.block_size,
            attention_backend=attention_backend,
            num_anchors=int(recipe_cfg.get("num_anchors", 512)),
            loss_decay_gamma=recipe_cfg.get("loss_decay_gamma", 4.0),
            loss_type=str(recipe_cfg.get("loss_type", None) or "dflash"),
            dpace_alpha=float(recipe_cfg.get("dpace_alpha", 0.5)),
            selector_loss_weight=float(recipe_cfg.get("selector_loss_weight", 1.0)),
            sliding_window=self.draft_sliding_window,
            distill_loss=str(recipe_cfg.get("distill_loss", "ce") or "ce"),
            distill_alpha=float(recipe_cfg.get("distill_alpha", 0.5)),
            distill_temperature=float(recipe_cfg.get("distill_temperature", 1.0)),
            distill_top_p=float(recipe_cfg.get("distill_top_p", 0.95)),
        )

    def _run_trainer_step(self, target_batch):
        distill_loss = str(self.cfg.recipe_args.get("distill_loss", "ce") or "ce")
        kwargs = dict(
            input_ids=target_batch.input_ids,
            hidden_states=target_batch.hidden_states,
            loss_mask=target_batch.loss_mask,
            position_ids=target_batch.position_ids,
            seq_lens=target_batch.seq_lens,
            doc_remaining=target_batch.doc_remaining,
        )
        if distill_loss != "ce":
            kwargs["final_hidden"] = target_batch.final_hidden
        metrics = self.trainer_module(**kwargs)
        self._last_dflash2_metrics = metrics
        return metrics

    def setup(self):
        global _ACTIVE_IMAGE_PROCESSOR, _ACTIVE_TEXT_ONLY, _ACTIVE_WINDOW_LONG
        rc = self.cfg.recipe_args
        _ACTIVE_TEXT_ONLY = bool(rc.get("text_only", False))
        _ACTIVE_WINDOW_LONG = bool(rc.get("window_long_episodes", True))
        if not _ACTIVE_TEXT_ONLY:
            _ACTIVE_IMAGE_PROCESSOR = AutoImageProcessor.from_pretrained(
                rc.target_model_name_or_path, backend="pil"
            )
        else:
            _ACTIVE_IMAGE_PROCESSOR = None

        super().setup()

        # Only warm-start from init_draft_path on a fresh run (never overwrite a resumed checkpoint!).
        path = rc.get("init_draft_path", None)
        restore_from = self.cfg.get("checkpoint.restore_from", None)
        if path and not restore_from:
            weights = load_drafter(path, self.device)
            draft = getattr(self.draft_model, "module", self.draft_model)
            missing, unexpected = draft.load_state_dict(weights, strict=False)
            if missing or unexpected:
                raise RuntimeError(f"drafter {path}: missing {missing}, unexpected {unexpected}")
            if self.dist_env.is_main:
                print(
                    f"pearflash: drafter initialized from {path} ({len(weights)} tensors, "
                    f"text_only={_ACTIVE_TEXT_ONLY}, loss_type={rc.get('loss_type', 'dflash')}, "
                    f"distill_loss={rc.get('distill_loss', 'ce')})",
                    flush=True,
                )


@torch.no_grad()
def eval_drafters(recipe: PearDFlash2Recipe, paths: list[str], seed: int = 0) -> dict[str, dict]:
    """Score several drafters on the same held-out trajectories and sampled blocks from one target forward each."""
    rc = recipe.cfg.recipe_args
    modules = {}
    for path in paths:
        draft = copy.deepcopy(getattr(recipe.draft_model, "module", recipe.draft_model))
        draft.load_state_dict(load_drafter(path, recipe.device))
        saved = recipe.draft_model
        object.__setattr__(recipe, "draft_model", draft)
        modules[path] = recipe._build_trainer_module(rc.get("attention_backend", "flex_attention"), rc)
        modules[path].to(recipe.device).eval()
        object.__setattr__(recipe, "draft_model", saved)
    sums = {p: torch.zeros(6, device=recipe.device, dtype=torch.float64) for p in paths}
    for i, batch in enumerate(recipe.val_dataloader):
        batch = {k: v.to(recipe.device) for k, v in batch.items()}
        tb = recipe.target_wrapper.generate_batch(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            loss_mask=batch["loss_mask"],
            **_multimodal_packing_kwargs(batch),
        )
        for path, module in modules.items():
            torch.manual_seed(seed + i)
            object.__setattr__(recipe, "trainer_module", module)
            try:
                m = recipe._run_trainer_step(tb)
            except train_dflash.NoValidAnchorsError:
                continue
            sums[path] += torch.stack(
                [
                    m.accept_len_sum.double(),
                    m.valid_blocks.double(),
                    m.correct_tokens.double(),
                    m.valid_tokens.double(),
                    m.base_accept_len_sum.double(),
                    m.loss.double() * m.loss_weight.double(),
                ]
            )
        print(f"pearflash eval: {i + 1}/{len(recipe.val_dataloader)} trajectories", flush=True)
    out = {}
    for path, s in sums.items():
        s = s.tolist()
        out[path] = {
            "accept_len": s[0] / max(s[1], 1),
            "base_accept_len": s[4] / max(s[1], 1),
            "accuracy": s[2] / max(s[3], 1),
            "blocks": s[1],
            "tokens": s[3],
        }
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
    train_dflash.packing_kwargs = _multimodal_packing_kwargs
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
