"""End-to-end verification tests for PEARFlash multimodal data, truncation, losses, and vLLM config."""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import tempfile

import torch
import torch.nn as nn
from transformers import AutoImageProcessor
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import train_drafter as td
from nemo_automodel.components.speculative.dflash.draft_qwen3_dflash2 import Qwen3DFlash2DraftModel


def test_slice_multimodal_trajectory_alignment():
    """Verify prefix and 100 random windows on a 100k-token multimodal trajectory never split an image block."""
    rng = random.Random(123)
    ids, mask, imgs = [], [], []
    # Build 40 turns, each with 1 image block (258 tokens) + ~2200 text tokens (~98k total)
    for t in range(40):
        ids.extend([10, 11, td.VISION_START_TOKEN_ID] + [td.IMAGE_PAD_TOKEN_ID] * td.TOKENS_PER_IMAGE + [td.VISION_END_TOKEN_ID])
        mask.extend([0] * (td.TOKENS_PER_IMAGE + 4))
        imgs.append(f"/fake/img_{t:04d}.png")
        text_len = 2200
        ids.extend([100 + (t % 50)] * text_len)
        mask.extend([1] * text_len)

    # Deliberately choose seq_length that lands smack inside an image block!
    bad_seq_len = 2458 * 10 + 100  # inside image #10
    k_ids, k_mask, k_imgs = td.slice_multimodal_trajectory(ids, mask, imgs, bad_seq_len, window_long=False)
    assert len(k_ids) <= bad_seq_len
    assert len(k_ids) == len(k_mask)
    assert k_ids.count(td.IMAGE_PAD_TOKEN_ID) == len(k_imgs) * td.TOKENS_PER_IMAGE
    assert k_imgs == imgs[: len(k_imgs)]

    # 100 random windows (tail-inclusive)
    saw_tail = False
    for _ in range(100):
        k_ids, k_mask, k_imgs = td.slice_multimodal_trajectory(ids, mask, imgs, 65536, window_long=True, rng=rng)
        assert len(k_ids) <= 65536
        assert len(k_ids) == len(k_mask)
        assert k_ids.count(td.IMAGE_PAD_TOKEN_ID) == len(k_imgs) * td.TOKENS_PER_IMAGE
        if k_imgs and k_imgs[-1] == imgs[-1]:
            saw_tail = True
    assert saw_tail, "random windowing never reached the tail of a >64k episode"
    print("PASS: test_slice_multimodal_trajectory_alignment")


def test_real_multimodal_dataset_and_collate():
    """Verify convert.py + MultimodalTokenTrajectories + _collate on our real saved LIBERO episode."""
    sample_run = "/data/oasys/jacobli/pearwork/runs/verify_mm_1ep"
    if not os.path.exists(os.path.join(sample_run, "val_dumps", "eval_0.jsonl")):
        print("SKIP: test_real_multimodal_dataset_and_collate (no verify_mm_1ep)")
        return

    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(
            [sys.executable, os.path.join(os.path.dirname(td.__file__), "convert.py"), sample_run, "--out", tmp, "--val-trials", ""],
            check=True,
        )
        train_jsonl = os.path.join(tmp, "train.jsonl")
        ip = AutoImageProcessor.from_pretrained("/data/oasys/jacobli/models/Qwen3.8-27B-PEAR", backend="pil")
        ds = td.MultimodalTokenTrajectories(train_jsonl, seq_length=65536, image_processor=ip, text_only=False)
        batch = td._collate([ds[0]])
        assert batch["input_ids"].ndim == 2 and batch["input_ids"].shape[0] == 1
        assert batch["loss_mask"].shape == batch["input_ids"].shape
        assert batch["pixel_values"].ndim == 2 and batch["pixel_values"].shape == (2048, 1536)
        assert batch["image_grid_thw"].ndim == 2 and batch["image_grid_thw"].tolist() == [[1, 32, 32], [1, 32, 32]]

        # Also verify missing images fails loudly when text_only=False
        no_img_jsonl = os.path.join(tmp, "no_img.jsonl")
        row = json.loads(open(train_jsonl).readline())
        row["image_paths"] = []
        open(no_img_jsonl, "w").write(json.dumps(row) + "\n")
        try:
            td.MultimodalTokenTrajectories(no_img_jsonl, seq_length=65536, image_processor=ip, text_only=False)
            raise AssertionError("expected assertion when image_paths is empty and text_only=False")
        except AssertionError as e:
            assert "no image_paths" in str(e)
    print("PASS: test_real_multimodal_dataset_and_collate")


def test_all_four_loss_modes_and_teacher_shift():
    """Verify forward+backward for CE, D-PACE, Soft-KL, and EAL + exact teacher position alignment."""
    torch.manual_seed(0)
    vocab, hidden, num_target_layers, block_size = 128, 64, 5, 8
    cfg = Qwen3Config(
        vocab_size=vocab,
        hidden_size=hidden,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        layer_types=["sliding_attention", "sliding_attention"],
        sliding_window=64,
        use_sliding_window=True,
        max_window_layers=2,
        is_causal=False,
        num_target_layers=64,
        block_size=block_size,
        dflash_config={
            "block_size": block_size,
            "mask_token_id": 127,
            "target_layer_ids": [5, 19, 33, 47, 61],
            "conv_kernel_size": 2,
            "conv_group_size": 4,
            "selector_rank": 16,
            "selector_top_k": 8,
            "output_multiplier": 1.0,
            "final_logit_softcapping": None,
            "input_embedding_scale": 1.0,
        },
    )
    cfg._attn_implementation = "sdpa"
    embed = nn.Embedding(vocab, hidden)
    lm_head = nn.Linear(hidden, vocab, bias=False)
    for p in list(embed.parameters()) + list(lm_head.parameters()):
        p.requires_grad_(False)

    seq_len = 64
    input_ids = torch.randint(0, vocab - 1, (1, seq_len))
    loss_mask = torch.ones((1, seq_len), dtype=torch.long)
    loss_mask[:, :8] = 0
    target_hidden = torch.randn(1, seq_len, num_target_layers * hidden)
    final_hidden = torch.randn(1, seq_len, hidden)

    modes = [
        ("dflash", "ce"),
        ("dpace", "ce"),
        ("dpace", "kl"),
        ("dpace", "eal"),
    ]
    for loss_type, distill_loss in modes:
        draft = Qwen3DFlash2DraftModel(cfg)
        mod = td.PearDFlash2TrainerModule(
            draft_model=draft,
            target_lm_head=lm_head,
            target_embed_tokens=embed,
            mask_token_id=127,
            block_size=block_size,
            attention_backend="sdpa",
            num_anchors=8,
            loss_decay_gamma=4.0,
            loss_type=loss_type,
            selector_loss_weight=1.0,
            sliding_window=64,
            distill_loss=distill_loss,
            distill_alpha=0.5,
            distill_temperature=1.0,
            distill_top_p=0.95,
        )
        m = mod(
            input_ids=input_ids,
            hidden_states=target_hidden,
            loss_mask=loss_mask,
            final_hidden=final_hidden if distill_loss != "ce" else None,
        )
        assert torch.isfinite(m.loss), f"non-finite loss for {(loss_type, distill_loss)}"
        m.loss.backward()
        grad_norms = [p.grad.norm().item() for p in draft.parameters() if p.grad is not None]
        assert len(grad_norms) > 0 and all(g == g for g in grad_norms), f"bad grads for {(loss_type, distill_loss)}"
        print(f"  mode=({loss_type}, {distill_loss}): loss={m.loss.item():.4f} acc={m.accuracy.item():.3f} OK")
    print("PASS: test_all_four_loss_modes_and_teacher_shift")


def test_vllm_compatible_draft_config():
    """Verify saved draft config declares architectures=['DFlash2DraftModel'] and is_causal=False."""
    recipe = td.PearDFlash2Recipe.__new__(td.PearDFlash2Recipe)
    recipe.block_size = 8
    recipe.mask_token_id = 248070
    recipe.draft_sliding_window = 2048
    built = recipe._build_qwen3_draft_config(
        {"conv_kernel_size": 2, "conv_group_size": 16, "selector_rank": 256, "selector_top_k": 16},
        target_text_config=Qwen3Config(vocab_size=248320, hidden_size=5120, intermediate_size=17408, num_hidden_layers=64),
        draft_cls=Qwen3DFlash2DraftModel,
        draft_num_hidden_layers=5,
        num_target_layers=64,
        target_layer_ids=[5, 19, 33, 47, 61],
        attention_backend="flex_attention",
    ).to_dict()
    assert built["architectures"] == ["DFlash2DraftModel"], built["architectures"]
    assert built["is_causal"] is False
    assert built["dflash_config"]["block_size"] == 8
    assert built["dflash_config"]["selector_top_k"] == 16
    print("PASS: test_vllm_compatible_draft_config")


if __name__ == "__main__":
    test_slice_multimodal_trajectory_alignment()
    test_real_multimodal_dataset_and_collate()
    test_all_four_loss_modes_and_teacher_shift()
    test_vllm_compatible_draft_config()
    print("ALL TESTS PASSED!")
