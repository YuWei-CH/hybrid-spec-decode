"""R-068/R-069 P3 (D-030, D-031): per-machine paired C3b / base ratios.
Usage: python3 analysis/r068_p3_pairs.py <repo root> [--pair <base cfg>,<c3b cfg>] [runs...]
Pre-registered: "gain" iff on both datasets x 2 machines the c=128 and c=256 tok/s/gpu ratios are all
>= 1.02 and the AL ratios are in [0.99, 1.01]; c=1 and c=16 ratios should be >= 0.985 (else a regression)."""
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
args = sys.argv[2:]
BASE, C3B = "dflash_k8_rc1_pb4g8sw_cg2304", "dflash_k8_rc1_pb4g8sw_c3b_cg2304"
OUT = "R-068x_pairs.json"
if args and args[0] == "--pair":                      # e.g. --pair <base cfg>,<c3b cfg>
    BASE, C3B = args[1].split(",")
    OUT = f"pairs_{C3B}_{'_'.join(args[2:4])}.json"
    args = args[2:]
runs = args or ["R-068x1", "R-068x2", "R-068x3", "R-068x4"]
KA, KD = 'vllm:spec_decode_num_accepted_tokens_total', 'vllm:spec_decode_num_drafts_total'


def al(row):
    d = row.get("spec_delta") or {}
    a = sum(v for k, v in d.items() if k.startswith(KA + "{"))
    n = sum(v for k, v in d.items() if k.startswith(KD + "{"))
    return 1 + a / n if n else float("nan")


table = []
for run in runs:
    p = root / "results" / run / "sweep.jsonl"
    if not p.exists():
        print(f"{run}: no sweep.jsonl")
        continue
    rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    ds = None
    by = {}
    for r in rows:
        cmd = r.get("aiperf_cmd") or []
        if "--public-dataset" in cmd:
            ds = cmd[cmd.index("--public-dataset") + 1]
        if r.get("error"):
            print(f"{run}: {r.get('config')} c={r.get('concurrency')} ERROR {str(r.get('error'))[:120]}")
            continue
        by[(r["config"], r["concurrency"])] = r
    order = [r["config"] for r in rows if r.get("config")]
    first = order[0] if order else None
    for c in sorted({k[1] for k in by}):
        b, x = by.get((BASE, c)), by.get((C3B, c))
        if not (b and x):
            print(f"{run} c={c}: missing arm")
            continue
        rec = {"run": run, "dataset": ds, "first": "base" if first == BASE else "c3b", "c": c,
               "tok_s_gpu_ratio": x["output_token_throughput"] / b["output_token_throughput"],
               "tok_s_user_ratio": x["output_token_throughput_per_user"] / b["output_token_throughput_per_user"],
               "al_ratio": al(x) / al(b),
               "ttft_p99_ratio": (x.get("time_to_first_token_p99") or 0) / (b.get("time_to_first_token_p99") or 1),
               "e2e_p99_ratio": (x.get("request_latency_p99") or 0) / (b.get("request_latency_p99") or 1),
               "base_tok_s_gpu": b["output_token_throughput"], "c3b_tok_s_gpu": x["output_token_throughput"],
               "gpu": b.get("gpu")}
        table.append(rec)

print(f"{'run':8} {'ds':16} {'first':5} {'c':>4} {'gpu ratio':>9} {'user':>7} {'AL':>7} {'TTFTp99':>8} {'e2ep99':>7}  base -> c3b tok/s/gpu")
for t in table:
    print(f"{t['run']:8} {t['dataset'] or '?':16} {t['first']:5} {t['c']:>4} {t['tok_s_gpu_ratio']:9.4f} "
          f"{t['tok_s_user_ratio']:7.4f} {t['al_ratio']:7.4f} {t['ttft_p99_ratio']:8.3f} {t['e2e_p99_ratio']:7.3f}  "
          f"{t['base_tok_s_gpu']:.0f} -> {t['c3b_tok_s_gpu']:.0f}")

hi = [t for t in table if t["c"] in (128, 256)]
lo = [t for t in table if t["c"] in (1, 16)]
cells = {(t["dataset"], t["run"], t["c"]) for t in hi}
gain = (len(hi) == 8 and all(t["tok_s_gpu_ratio"] >= 1.02 for t in hi)
        and all(0.99 <= t["al_ratio"] <= 1.01 for t in hi))
regress = [f"{t['run']} c={t['c']} {t['tok_s_gpu_ratio']:.4f}" for t in lo if t["tok_s_gpu_ratio"] < 0.985]
print(json.dumps({"high_conc_cells": len(hi), "gain_criterion_met": gain,
                  "min_high_ratio": min((t["tok_s_gpu_ratio"] for t in hi), default=None),
                  "max_high_ratio": max((t["tok_s_gpu_ratio"] for t in hi), default=None),
                  "al_range_high": [min((t["al_ratio"] for t in hi), default=None), max((t["al_ratio"] for t in hi), default=None)],
                  "low_conc_regressions(<0.985)": regress}, indent=1))
json.dump(table, open(root / "results" / OUT, "w"), indent=1)
