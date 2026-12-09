"""Parse live-serving LIBERO benchmark metrics from a bench_serving.sh run directory.

    python parse_serving.py <run_dir> [<run_dir2> ...]
"""

import json
import os
import re
import sys


def parse_run(run_dir: str) -> dict:
    log_path = os.path.join(run_dir, "train.log")
    eval_path = os.path.join(run_dir, "val_dumps", "eval_0.jsonl")
    out = {"run": os.path.basename(run_dir.rstrip("/"))}

    # Parse vLLM speculative decoding & throughput logs
    if os.path.exists(log_path):
        text = open(log_path, errors="replace").read()
        # vLLM SpecDecodingLogging prints:
        # Draft acceptance rate: XX.X%, Mean acceptance length: X.XX, Accepted: N tokens, Total drafted: M tokens, ...
        accept_lens = [float(x) for x in re.findall(r"Mean acceptance length:\s*([0-9.]+)", text)]
        accept_rates = [float(x) for x in re.findall(r"Draft acceptance rate:\s*([0-9.]+)%", text)]
        accepted_toks = [int(x) for x in re.findall(r"Accepted:\s*(\d+)\s*tokens", text)]
        drafted_toks = [int(x) for x in re.findall(r"(?:Total drafted|Drafted):\s*(\d+)\s*tokens", text)]
        gen_tps = [float(x) for x in re.findall(r"Avg generation throughput:\s*([0-9.]+)\s*tokens/s", text)]
        gen_tps_nz = [x for x in gen_tps if x > 0]
        if accept_lens:
            out["mean_accept_len_last"] = accept_lens[-1]
            out["mean_accept_len_unweighted_interval_avg"] = sum(accept_lens) / len(accept_lens)
            out["spec_log_count"] = len(accept_lens)
        if accept_rates:
            out["draft_accept_rate_pct_last"] = accept_rates[-1]
        if accepted_toks and drafted_toks and sum(drafted_toks) > 0:
            acc_sum = sum(accepted_toks)
            drf_sum = sum(drafted_toks)
            out["accepted_tokens_sum"] = acc_sum
            out["drafted_tokens_sum"] = drf_sum
            out["token_weighted_draft_accept_rate"] = acc_sum / drf_sum
            # num_speculative_tokens = 7 -> mean accepted tokens per step = 1 + 7 * (accepted / drafted)
            out["token_weighted_accept_len"] = 1.0 + 7.0 * (acc_sum / drf_sum)
        if gen_tps_nz:
            out["gen_tok_s_avg"] = sum(gen_tps_nz) / len(gen_tps_nz)
            out["gen_tok_s_max"] = max(gen_tps_nz)

    # Parse episode records
    if os.path.exists(eval_path):
        rows = [json.loads(line) for line in open(eval_path) if line.strip()]
        out["episodes"] = len(rows)
        out["successes"] = sum(1 for r in rows if r.get("score", 0) > 0)
        out["total_turns"] = sum(r.get("num_turns", 0) for r in rows)
        out["gen_tokens"] = sum(sum(r.get("response_mask", [])) for r in rows)

    return out


def main():
    for run_dir in sys.argv[1:]:
        print(json.dumps(parse_run(run_dir), indent=2))


if __name__ == "__main__":
    main()
