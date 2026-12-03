"""Per-(config, concurrency) speculative-decoding table from sweep.jsonl rows.

Columns: throughput, verified drafts per verify step (draft_tokens / drafts -- equals k
without adaptive verification, < k when it trims), acceptance length, and the per-position
survival curve P(first i drafts accepted) for the first positions.

Usage: .venv/bin/python analysis/spec_table.py results/R-007/sweep.jsonl [--positions 8]
"""
import argparse, json, re
from pathlib import Path


def parse(delta):
    drafts = sum(v for k, v in delta.items() if k.startswith("vllm:spec_decode_num_drafts_total"))
    dtoks = sum(v for k, v in delta.items() if k.startswith("vllm:spec_decode_num_draft_tokens_total"))
    acc = sum(v for k, v in delta.items() if k.startswith("vllm:spec_decode_num_accepted_tokens_total"))
    per_pos = {}
    for k, v in delta.items():
        m = re.match(r'vllm:spec_decode_num_accepted_tokens_per_pos_total\{.*position="(\d+)"', k)
        if m:
            per_pos[int(m.group(1))] = v
    surv = [per_pos.get(i, 0) / drafts for i in range(max(per_pos) + 1)] if drafts and per_pos else []
    return drafts, dtoks, acc, surv


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("sweep_jsonl")
    ap.add_argument("--positions", type=int, default=8)
    a = ap.parse_args()
    print(f"{'config':<22}{'c':>4}{'tok/s':>9}{'V/step':>8}{'accept':>8}  survival P(first i accepted), i=1..{a.positions}")
    for line in Path(a.sweep_jsonl).read_text().splitlines():
        r = json.loads(line)
        if "error" in r:
            print(f"{r['config']:<22} ERROR {r['error'][:100]}")
            continue
        drafts, dtoks, acc, surv = parse(r.get("spec_delta", {}))
        v = dtoks / drafts if drafts else 0
        al = 1 + acc / drafts if drafts else 0
        s = " ".join(f"{x:.2f}" for x in surv[: a.positions])
        print(f"{r['config']:<22}{r['concurrency']:>4}{(r.get('output_token_throughput') or 0):>9.0f}{v:>8.2f}{al:>8.2f}  {s}")
