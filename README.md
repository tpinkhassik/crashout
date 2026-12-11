# PEARFlash

Distilling a robotics-aware **DFlash 2** speculative decoding drafter (`incoai/Qwen3.8-27B-DFlash2`) for **PEAR** (`mit-han-lab/Qwen3.8-27B-PEAR`) on LIBERO trajectories, keeping PEAR frozen.

## Verified Live Serving Baselines (LIBERO, vLLM 0.28.0 DFlash 2)

Measured on real multimodal LIBERO episodes (`SESSIONS_PER_REPLICA=1`, `method=dflash`, `num_speculative_tokens=7`, `draft_sample_method=probabilistic`, `temperature=1.0`, `top_p=0.95`):

| Drafter | Live Mean Acceptance Length | vs. Inco Base | Pos 0 → Pos 6 Accept Rate |
| --- | ---: | ---: | --- |
| `Inco base` (`incoai/Qwen3.8-27B-DFlash2`) | **3.257** | — | 76.8% → 54.3% → 36.7% → 24.4% → 16.0% → 10.5% → 7.0% |
| Text-only prototype *(vision-blind hidden states)* | **3.026** | **−7.1%** | 74.5% → 50.4% → 33.0% → 20.2% → 12.2% → 7.5% → 4.7% |
| `MIT PEAR-DFlash2` *(official reference)* | **4.231** | **+29.9%** | 85.2% → 69.7% → 54.5% → 41.5% → 31.3% → 23.4% → 17.6% |

> **Key finding:** Training DFlash 2 on text-only (vision-blind) hidden states scored `+9.4%` on an offline text-only proxy, but **regressed by −7.1%** in real multimodal serving. Conditioning PEAR on real camera frames during hidden-state extraction is mandatory.

## Out-of-Distribution Held-Out Live Serving Results (`LIBERO-10`)

Evaluated on all 10 unseen OOD `libero_10` tasks (`trial_id=0`, `task_id=0..9`, zero `libero_10` episodes in training or validation; full breakdown in `results/ood_libero10_live.json`). Acceptance length is strictly token-weighted across the entire run (`1 + 7 * sum(accepted) / sum(drafted)`):

| Drafter | Accepted / Drafted Tokens | Token-Weighted Accept Length | vs. Inco Base | Pos 0 → Pos 6 Accept Rate | Avg `tok/s` |
| --- | ---: | ---: | ---: | --- | ---: |
| `Inco base` (`incoai/Qwen3.8-27B-DFlash2`) | `731,651 / 2,280,985` | **3.245** | — | 76.6% → 54.1% → 36.7% → 24.4% → 15.9% → 10.3% → 6.6% | 117.8 |
| `PEARFlash` (`N = 2,542`, 7 ep, D-PACE + EAL) | `478,845 / 1,226,603` | **3.733** | **+15.0%** | 80.9% → 61.9% → 45.7% → 32.9% → 23.5% → 16.7% → 11.6% | 128.0 |
| `MIT PEAR-DFlash2` *(official reference)* | `716,145 / 1,798,391` | **3.788** | **+16.7%** | 81.9% → 63.2% → 46.9% → 33.9% → 24.1% → 17.0% → 11.8% | 125.1 |
| **`PEARFlash` (`N = 5,820`, 7 ep, D-PACE + EAL)** | **`866,410 / 2,153,984`** | **3.816** | **+17.6%** | **82.0% → 63.5% → 47.5% → 34.6% → 24.7% → 17.3% → 11.9%** | **130.2** |

## Repository Layout

- `scripts/env.sh` — Environment and model paths (defaults to `CUDA_VISIBLE_DEVICES=0`).
- `scripts/bench_serving.sh` — Live vLLM 0.28.0 + DFlash 2 serving benchmark on LIBERO.
- `scripts/collect.sh` — 1-GPU H200 LIBERO trajectory collection via PEAR/Ray.
- `scripts/ray_1gpu.sh`, `scripts/model_h200x1.sh`, `scripts/killtree.sh` — 1-GPU Ray and vLLM rollout helpers.
- `patches/pear-record-token-ids.patch` — PEAR patch to record exact `prompt_ids`, `response_ids`, and `response_mask`.
- `episodes/` — LIBERO episode configs (`smoke.json`, `collect.json`, `collect_b.json`).
- `convert.py` — Converts PEAR rollout dumps into train/val JSONL splits.
- `train_drafter.py` — NeMo AutoModel `TrainDFlash2Recipe` wrapper with warm-start from Inco's drafter and shared-forward eval.
- `configs/dflash2_pear.yaml` — DFlash 2 drafter training config.
- `parse_serving.py` — Parses live serving logs and episode records.

## Quickstart

### 1. Live Serving Benchmark (vLLM + DFlash 2)
```bash
source scripts/env.sh
CUDA_VISIBLE_DEVICES=0 DRAFT=$INCO_DRAFT EPISODES=episodes/smoke.json \
  RUN=$WORK_DIR/runs/bench_inco bash scripts/bench_serving.sh
```
Omit `DRAFT` to benchmark PEAR without speculative decoding.

### 2. Trajectory Collection (1× H200)
```bash
source scripts/env.sh
EPISODES=episodes/collect.json RUN=$WORK_DIR/runs/collect1 bash scripts/collect.sh
```

### 3. Drafter Distillation (Multimodal, 1–4× H200)
```bash
# Convert collected runs (strictly asserts 1:1 image <-> <|image_pad|> alignment):
python3 convert.py $WORK_DIR/runs/gso_t0_14 $WORK_DIR/runs/gso_t15_29 --out data/ --val-trials 45,46

# Rung 1: Multimodal Hard CE (1x H200 or NPROC=4 DDP):
RUN_NAME=gso_ce bash scripts/train.sh

# Rung 2: D-PACE confidence-weighted block loss:
RUN_NAME=gso_dpace bash scripts/train.sh --recipe_args.loss_type=dpace

# Rung 3: Soft-target KL (T=1.0, top_p=0.95) or Expected Accepted Length (EAL):
RUN_NAME=gso_kl  bash scripts/train.sh --recipe_args.loss_type=dpace --recipe_args.distill_loss=kl
RUN_NAME=gso_eal bash scripts/train.sh --recipe_args.loss_type=dpace --recipe_args.distill_loss=eal
```

### 4. Verify Pipeline Before Launching Big Runs
```bash
PYTHONPATH=/data/oasys/jacobli/Automodel /data/oasys/jacobli/pearwork/envs/automodel/bin/python tests/test_pipeline.py
```

## Roadmap

1. **Multimodal hidden states:** Save LIBERO camera frames during collection and forward `pixel_values` + `image_grid_thw` into PEAR's target pass in `train_drafter.py`.
2. **Scaled data + generalization splits:** Collect 400–600 LIBERO episodes with both **unseen-trial** and **unseen-task/suite** held-out splits, and replace `[:65536]` tail truncation with turn-boundary windowing.
3. **Distillation objective ladder:** Compare stock DFlash hard CE → **D-PACE** (`loss_type="dpace*"`) → **Soft-target KL** / **Expected Accepted Length (EAL)** on sampled anchor blocks.
4. **End-to-end live evaluation:** Benchmark No-spec, Inco base, PEARFlash, and MIT `PEAR-DFlash2` in live LIBERO serving (acceptance length, tok/s, sec/action, task success rate).
