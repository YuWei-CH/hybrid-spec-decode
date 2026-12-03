"""Plot Pareto curves (tok/s/user vs tok/s/gpu) from one or more sweep.jsonl files.

Usage:
  .venv/bin/python analysis/pareto.py results/R-004/sweep.jsonl [results/R-006/sweep.jsonl ...] \
      [-o out.png] [--configs baseline,dflash_k8,...]

Panels: (1) Pareto frontier the task asks for, (2) throughput / baseline at equal
concurrency, (3) TTFT vs concurrency -- tok/s/user = 1/ITL hides queueing, so TTFT
shows when requests wait for KV/state capacity.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load(paths, only=None):
    by_cfg = defaultdict(dict)  # later files override earlier ones for the same (cfg, conc)
    for p in paths:
        for line in Path(p).read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if only and r["config"] not in only:
                continue
            if r.get("output_token_throughput") and r.get("output_token_throughput_per_user"):
                by_cfg[r["config"]][r["concurrency"]] = r
    return {cfg: [d[c] for c in sorted(d)] for cfg, d in by_cfg.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sweep_jsonl", nargs="+")
    ap.add_argument("-o", "--out")
    ap.add_argument("--configs", help="comma-separated subset to plot")
    args = ap.parse_args()

    by_cfg = load(args.sweep_jsonl, set(args.configs.split(",")) if args.configs else None)
    base = {r["concurrency"]: r for r in by_cfg.get("baseline", [])}
    palette = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    color = {cfg: palette[i % len(palette)] for i, cfg in enumerate(sorted(by_cfg))}

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(19, 5.2))
    for cfg, rs in sorted(by_cfg.items()):
        x = [r["output_token_throughput_per_user"] for r in rs]
        y = [r["output_token_throughput"] for r in rs]
        ax1.plot(x, y, marker="o", label=cfg, color=color[cfg])
        for r, xi, yi in zip(rs, x, y):
            ax1.annotate(str(r["concurrency"]), (xi, yi), fontsize=7,
                         textcoords="offset points", xytext=(3, 3))
        conc = [r["concurrency"] for r in rs]
        ax3.plot(conc, [r["time_to_first_token"] for r in rs], marker="o", label=cfg, color=color[cfg])
        if cfg != "baseline":
            pts = [(r["concurrency"], r["output_token_throughput"] / base[r["concurrency"]]["output_token_throughput"])
                   for r in rs if r["concurrency"] in base]
            if pts:
                ax2.plot(*zip(*pts), marker="o", label=cfg, color=color[cfg])

    ax1.set(xlabel="tokens/s/user  (= 1/ITL, excludes queueing)", ylabel="tokens/s/gpu",
            title="Pareto: throughput vs interactivity (labels = concurrency)")
    ax2.axhline(1.0, color="k", lw=1, ls="--")
    ax2.set(xscale="log", xlabel="concurrency", ylabel="throughput / baseline",
            title="Speedup vs baseline (<1 = speculation hurts)")
    ax2.set_xscale("log", base=2)
    ax3.set(xscale="log", yscale="log", xlabel="concurrency", ylabel="TTFT (ms)",
            title="Time to first token (queueing shows up here)")
    ax3.set_xscale("log", base=2)
    for ax in (ax1, ax2, ax3):
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    out = args.out or str(Path(args.sweep_jsonl[-1]).with_name("pareto.png"))
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")

    print(f"{'config':<18}{'conc':>6}{'tok/s/gpu':>12}{'tok/s/user':>12}{'TTFT ms':>10}{'accept':>8}{'vs base':>9}")
    for cfg, rs in sorted(by_cfg.items()):
        for r in rs:
            b = base.get(r["concurrency"])
            sp = r["output_token_throughput"] / b["output_token_throughput"] if b else float("nan")
            print(f"{cfg:<18}{r['concurrency']:>6}{r['output_token_throughput']:>12.1f}"
                  f"{r['output_token_throughput_per_user']:>12.1f}{r['time_to_first_token']:>10.0f}"
                  f"{(r.get('accept_len') or 0):>8.2f}{sp:>9.2f}")


if __name__ == "__main__":
    main()
