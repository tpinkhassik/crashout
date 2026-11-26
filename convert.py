"""PEAR evaluation records (val_dumps/eval_<step>.jsonl, with the token ids pearflash's patch records) -> drafter
training rows {"input_ids", "loss_mask", "trial_id", ...}, split by LIBERO trial: the held-out trials go to val.

    python convert.py <records.jsonl>... --out data/ [--val-trials 4]

loss_mask is 1 on the tokens PEAR generated (its response_mask) and 0 on the prompt and on what the simulator returned
(observations, images). Image placeholder tokens stay in the sequence: training runs the target on text only.
"""

import argparse
import json
import os


def to_row(record: dict) -> dict:
    p, r, m = record["prompt_ids"], record["response_ids"], record["response_mask"]
    assert len(r) == len(m), "response ids and mask differ in length"
    env = record["extra_fields"].get("episode", {}).get("env", {}) if isinstance(record["extra_fields"], dict) else {}
    return {
        "input_ids": p + r,
        "loss_mask": [0] * len(p) + [int(x) for x in m],
        "uid": record["uid"],
        "data_source": record["data_source"],
        "score": record["score"],
        "num_turns": record["num_turns"],
        "env": env,
    }


def trial_of(row: dict) -> int | None:
    t = row["env"].get("trial_id")
    return int(t) if t is not None else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("records", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--val-trials", default="4", help="comma-separated LIBERO trial ids held out for val")
    args = ap.parse_args()
    val_trials = {int(t) for t in args.val_trials.split(",")}
    os.makedirs(args.out, exist_ok=True)

    rows, skipped = [], 0
    for path in args.records:
        with open(path) as f:
            for line in f:
                record = json.loads(line)
                if "response_ids" not in record:
                    skipped += 1
                    continue
                rows.append(to_row(record))
    assert rows, f"no record has token ids ({skipped} without)"

    split = {"train": [], "val": []}
    for row in rows:
        split["val" if trial_of(row) in val_trials else "train"].append(row)
    # an unknown trial id would put everything in train: check val got something when there is enough data
    assert split["val"] or len(rows) < 10, "no row landed in val: is trial_id in the episode's env?"

    for name, part in split.items():
        with open(os.path.join(args.out, f"{name}.jsonl"), "w") as f:
            for row in part:
                f.write(json.dumps(row) + "\n")
    gen = {k: sum(sum(r["loss_mask"]) for r in v) for k, v in split.items()}
    tot = {k: sum(len(r["input_ids"]) for r in v) for k, v in split.items()}
    print(json.dumps({"skipped_without_ids": skipped, **{
        k: {"episodes": len(v), "tokens": tot[k], "generated_tokens": gen[k],
            "success": sum(r["score"] > 0 for r in v)} for k, v in split.items()}}, indent=1))


if __name__ == "__main__":
    main()
