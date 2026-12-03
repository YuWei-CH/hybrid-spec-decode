"""Diagnose vLLM adaptive verification from the C-001 instrumentation (R-008).

Inputs: <run>/<cfg>.av_trace.jsonl and <run>/sweep.jsonl.
Steps are bucketed to the nearest swept concurrency by their batch size (num_reqs).

Prints
 1. the profiled cost curves (draft ms vs #reqs, verify ms vs #target tokens),
 2. per concurrency: admitted/scheduled drafts (= real trim ratio), predicted accepted
    drafts per request vs the *measured* accepted drafts per verify (calibration),
 3. modelled step cost (cost tables) vs the measured step time (ITL x accept length).

Usage: .venv/bin/python analysis/av_diag.py results/R-008 dflash_k8_av_cg2304 [--ref dflash_k8_cg2304]
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def interp(curve, x):
    xs, ys = zip(*curve)
    return float(np.interp(x, xs, ys))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("config")
    ap.add_argument("--ref", default=None, help="non-AV config in the same run, for the fixed-k step time")
    a = ap.parse_args()
    run = Path(a.run_dir)

    recs = [json.loads(l) for l in (run / f"{a.config}.av_trace.jsonl").read_text().splitlines() if l.strip()]
    kinds = defaultdict(int)
    for r in recs:
        kinds[r["type"]] += 1
    print("trace record types:", dict(kinds))
    curves = [r for r in recs if r["type"] == "cost_curves"]
    if curves:
        c0 = curves[0]
        print(f"\n== cost curves (cudagraph_limit={c0['cudagraph_limit']}, k={c0['num_speculative_steps']})")
        print("draft  ms vs #reqs  :", [(int(x), round(y, 3)) for x, y in c0["draft_curve"]])
        print("verify ms vs #tokens:", [(int(x), round(y, 3)) for x, y in c0["verify_curve"]])

    rows = {(r["config"], r["concurrency"]): r for r in
            (json.loads(l) for l in (run / "sweep.jsonl").read_text().splitlines() if l.strip())
            if "error" not in r}
    concs = sorted({c for (cfg, c) in rows if cfg == a.config})
    buckets = defaultdict(list)
    for r in recs:
        if r["type"] == "step" and r["num_reqs"] > 0:
            c = min(concs, key=lambda c: abs(np.log2(c) - np.log2(r["num_reqs"])))
            buckets[c].append(r)

    print(f"\n{'c':>4}{'steps':>7}{'reqs':>6}{'V adm':>7}{'trim%':>7}{'pred acc/req':>13}{'meas acc/req':>13}"
          f"{'model ms':>10}{'meas ms':>9}{'ref ms':>8}")
    for c in concs:
        st = [s for s in buckets.get(c, []) if s["num_reqs"] >= max(1, 0.75 * c)]  # steady-state steps
        row = rows.get((a.config, c))
        if not st or not row:
            continue
        reqs = np.mean([s["num_reqs"] for s in st])
        sched = np.mean([s["sched_drafts"] for s in st])
        budget = np.mean([s["budget"] for s in st])
        pred = np.mean([s["pred_accept_admitted"] / s["num_reqs"] for s in st])
        d = row.get("spec_delta", {})
        drafts = sum(v for k, v in d.items() if k.startswith("vllm:spec_decode_num_drafts_total"))
        acc = sum(v for k, v in d.items() if k.startswith("vllm:spec_decode_num_accepted_tokens_total"))
        meas = acc / drafts if drafts else float("nan")
        model_ms = float("nan")
        if curves:
            model_ms = interp(c0["draft_curve"], reqs) + interp(c0["verify_curve"], reqs + budget)
        meas_ms = row["inter_token_latency"] * (row["accept_len"] or 1)  # one verify step emits accept_len tokens
        ref = rows.get((a.ref, c)) if a.ref else None
        ref_ms = ref["inter_token_latency"] * (ref["accept_len"] or 1) if ref else float("nan")
        print(f"{c:>4}{len(st):>7}{reqs:>6.0f}{budget / reqs:>7.2f}{100 * (1 - budget / sched):>6.0f}%"
              f"{pred:>13.2f}{meas:>13.2f}{model_ms:>10.1f}{meas_ms:>9.1f}{ref_ms:>8.1f}")
    print("\nV adm = admitted drafts per request per step; pred/meas acc/req = accepted drafts per verify"
          " (predicted from stale confidences vs measured from /metrics).")


if __name__ == "__main__":
    main()
