"""R-024: error bars from 4 machines x (baseline, upstream DFlash CUDA, ours rc1), prefix caching on.

Each machine ran the three configs back to back (rotated order), so ratios are computed WITHIN a
machine (removes the ~10% machine-to-machine spread, R-006) and then summarised across machines
as mean +/- sample std (n = 4), plus min/max.

Usage: .venv/bin/python analysis/errorbars.py [--runs R-024a,R-024b,R-024c,R-024d] [--out report/figures]
"""
import argparse
import json
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import figures as F  # shared style / palette

BASE, CUDA, OURS = "baseline", "dflash_k8_cg2304", "dflash_k8_rc1_cg2304"
LABEL = {BASE: "no speculation", CUDA: "DFlash k8, upstream", OURS: "DFlash k8, 1 slot (ours)"}


def load(run):
    out = {}
    for line in (Path("results") / run / "sweep.jsonl").read_text().splitlines():
        r = json.loads(line)
        if "error" not in r and r.get("output_token_throughput"):
            out[(r["config"], r["concurrency"])] = r
    return out


def ms(xs):
    return (st.mean(xs), st.stdev(xs) if len(xs) > 1 else 0.0, min(xs), max(xs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="R-024a,R-024b,R-024c,R-024d")
    ap.add_argument("--out", default="report/figures")
    a = ap.parse_args()
    runs = [load(r) for r in a.runs.split(",")]
    concs = sorted({c for rs in runs for (_, c) in rs})
    summary = {"runs": a.runs.split(","), "per_concurrency": {}}
    print(f"{'c':>4} | {'tok/s/gpu  base':>16} {'upstream':>16} {'ours':>16} | "
          f"{'ours/upstream':>16} {'ours/base':>16} {'upstream/base':>16} | TTFT ms up / ours")
    for c in concs:
        row = {}
        for cfg in (BASE, CUDA, OURS):
            row[cfg] = ms([rs[(cfg, c)]["output_token_throughput"] for rs in runs if (cfg, c) in rs])
        ratios = {}
        for num, den, key in ((OURS, CUDA, "ours_vs_upstream"), (OURS, BASE, "ours_vs_baseline"),
                              (CUDA, BASE, "upstream_vs_baseline")):
            xs = [rs[(num, c)]["output_token_throughput"] / rs[(den, c)]["output_token_throughput"]
                  for rs in runs if (num, c) in rs and (den, c) in rs]
            ratios[key] = ms(xs)
        ttft = {cfg: ms([rs[(cfg, c)]["time_to_first_token"] for rs in runs if (cfg, c) in rs])
                for cfg in (CUDA, OURS)}
        al = {cfg: ms([rs[(cfg, c)]["accept_len"] for rs in runs if (cfg, c) in rs and rs[(cfg, c)]["accept_len"]])
              for cfg in (CUDA, OURS)}
        summary["per_concurrency"][c] = {"tok_s_gpu": row, "ratios": ratios, "ttft_ms": ttft, "accept_len": al,
                                         "n_machines": len(runs)}
        f = lambda t: f"{t[0]:8.0f}±{t[1]:<6.0f}"
        g = lambda t: f"{t[0]:7.3f}±{t[1]:.3f}  "
        print(f"{c:>4} | {f(row[BASE])} {f(row[CUDA])} {f(row[OURS])} | {g(ratios['ours_vs_upstream'])} "
              f"{g(ratios['ours_vs_baseline'])} {g(ratios['upstream_vs_baseline'])} | "
              f"{ttft[CUDA][0]:.0f} / {ttft[OURS][0]:.0f}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    Path("results/R-024_summary.json").write_text(json.dumps(summary, indent=2, default=list))

    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for key, lab, col, mk in (("ours_vs_upstream", "ours / upstream DFlash", F.AQUA, "D"),
                              ("ours_vs_baseline", "ours / no speculation", F.ORANGE, "o"),
                              ("upstream_vs_baseline", "upstream DFlash / no speculation", F.BLUE, "s")):
        m = [summary["per_concurrency"][c]["ratios"][key][0] for c in concs]
        sd = [summary["per_concurrency"][c]["ratios"][key][1] for c in concs]
        axs[0].errorbar(concs, m, yerr=sd, marker=mk, color=col, label=lab, capsize=4)
    axs[0].axhline(1.0, color=F.INK2, lw=1, ls="--")
    F.log2x(axs[0])
    axs[0].set(xlabel="client concurrency", ylabel="throughput ratio (tok/s/gpu)",
               title=f"Same-machine ratios, mean ± std over {len(runs)} H100s")
    axs[0].legend(loc="upper right", fontsize=9)
    for cfg, col, mk in ((BASE, F.INK2, "o"), (CUDA, F.BLUE, "s"), (OURS, F.AQUA, "D")):
        m = [summary["per_concurrency"][c]["tok_s_gpu"][cfg][0] for c in concs]
        sd = [summary["per_concurrency"][c]["tok_s_gpu"][cfg][1] for c in concs]
        axs[1].errorbar(concs, m, yerr=sd, marker=mk, color=col, label=LABEL[cfg], capsize=4)
    F.log2x(axs[1])
    axs[1].set(xlabel="client concurrency", ylabel="tok/s/gpu", title="Absolute throughput (machine spread included)")
    axs[1].legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "fig11_errorbars.png", dpi=180)
    print("wrote", out / "fig11_errorbars.png")


if __name__ == "__main__":
    main()
