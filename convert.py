"""Convert PEAR evaluation records (val_dumps/eval_<step>.jsonl) into drafter training rows.

Each output row contains:
    {"input_ids": [...], "loss_mask": [...], "image_paths": [...], "uid": ..., "score": ..., "env": ...}

Verifies exact 1:1 alignment between saved images and <|image_pad|> tokens (256 tokens per 512x512 LIBERO frame).

    python convert.py <run_dir_or_jsonl>... --out data/ [--val-trials 45,46] [--val-suites libero_10]
"""

import argparse
import json
import os

IMAGE_PAD_TOKEN_ID = 248056
TOKENS_PER_IMAGE = 256


def resolve_record_paths(inputs: list[str]) -> list[tuple[str, str]]:
    """Return list of (jsonl_path, run_dir) pairs from either run directories or jsonl file paths."""
    out = []
    for p in inputs:
        p = os.path.abspath(p)
        if os.path.isdir(p):
            jsonl = os.path.join(p, "val_dumps", "eval_0.jsonl")
            assert os.path.exists(jsonl), f"no val_dumps/eval_0.jsonl in {p}"
            out.append((jsonl, p))
        else:
            # .../RUN/val_dumps/eval_0.jsonl -> run_dir is .../RUN
            run_dir = os.path.dirname(os.path.dirname(p))
            out.append((p, run_dir))
    return out


def to_row(record: dict, run_dir: str, require_images: bool = True) -> dict:
    p, r, m = record["prompt_ids"], record["response_ids"], record["response_mask"]
    assert len(r) == len(m), "response ids and mask differ in length"
    extra = record.get("extra_fields") if isinstance(record.get("extra_fields"), dict) else {}
    env = extra.get("episode", {}).get("env", {}) if isinstance(extra.get("episode"), dict) else {}
    rel_images = extra.get("image_paths", [])
    abs_images = [os.path.join(run_dir, rel) for rel in rel_images]

    input_ids = p + r
    n_img_pad = input_ids.count(IMAGE_PAD_TOKEN_ID)
    if require_images:
        assert abs_images, f"episode {record.get('uid')} has no saved image_paths (re-collect with updated patch)"
        assert len(abs_images) * TOKENS_PER_IMAGE == n_img_pad, (
            f"episode {record.get('uid')}: {len(abs_images)} images * {TOKENS_PER_IMAGE} != {n_img_pad} image_pad tokens"
        )
        missing = [img for img in abs_images if not os.path.exists(img)]
        assert not missing, f"episode {record.get('uid')}: missing {len(missing)} image files (e.g. {missing[0]})"

    return {
        "input_ids": input_ids,
        "loss_mask": [0] * len(p) + [int(x) for x in m],
        "image_paths": abs_images,
        "uid": record["uid"],
        "data_source": record["data_source"],
        "score": record["score"],
        "num_turns": record["num_turns"],
        "env": env,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("records", nargs="+", help="run directories or val_dumps/eval_0.jsonl files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--val-trials", default="45,46", help="comma-separated trial_ids held out for val (empty to disable)")
    ap.add_argument("--val-suites", default="", help="comma-separated suite names held out for val")
    ap.add_argument("--allow-text-only", action="store_true", help="allow records without saved images")
    args = ap.parse_args()

    val_trials = {int(t) for t in args.val_trials.split(",") if t.strip()}
    val_suites = {s.strip() for s in args.val_suites.split(",") if s.strip()}
    os.makedirs(args.out, exist_ok=True)

    rows, skipped = [], 0
    for jsonl_path, run_dir in resolve_record_paths(args.records):
        with open(jsonl_path) as f:
            for line in f:
                if not line.strip():
                    continue
                record = json.loads(line)
                if "response_ids" not in record:
                    skipped += 1
                    continue
                rows.append(to_row(record, run_dir, require_images=not args.allow_text_only))
    assert rows, f"no valid records found ({skipped} skipped)"

    split = {"train": [], "val": []}
    for row in rows:
        env = row["env"]
        t = int(env["trial_id"]) if env.get("trial_id") is not None else None
        s = env.get("suite")
        is_val = (t in val_trials) or (s in val_suites)
        split["val" if is_val else "train"].append(row)

    for name, part in split.items():
        with open(os.path.join(args.out, f"{name}.jsonl"), "w") as f:
            for row in part:
                f.write(json.dumps(row) + "\n")

    summary = {"skipped_without_ids": skipped}
    for k, v in split.items():
        summary[k] = {
            "episodes": len(v),
            "images": sum(len(r["image_paths"]) for r in v),
            "tokens": sum(len(r["input_ids"]) for r in v),
            "generated_tokens": sum(sum(r["loss_mask"]) for r in v),
            "success": sum(r["score"] > 0 for r in v),
        }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
