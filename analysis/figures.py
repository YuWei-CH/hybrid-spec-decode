"""Presentation figures from the run results (all numbers come from results/R-*/).

Usage: .venv/bin/python analysis/figures.py [--out report/figures]

Style: validated categorical palette (dataviz skill reference instance, light mode);
identity is never color-only (distinct markers + direct labels), one y-axis per panel,
recessive grid.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
R = Path("results")

plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 2, "lines.markersize": 7, "legend.frameon": False,
    "figure.facecolor": "white", "axes.facecolor": "white", "axes.titlesize": 12, "axes.axisbelow": True,
})


def rows(run):
    out = {}
    for line in (R / run / "sweep.jsonl").read_text().splitlines():
        r = json.loads(line)
        if "error" not in r and r.get("output_token_throughput"):
            out[(r["config"], r["concurrency"])] = r
    return out


def series(rs, cfg, key="output_token_throughput"):
    pts = sorted((c, r[key]) for (k, c), r in rs.items() if k == cfg)
    return [p[0] for p in pts], [p[1] for p in pts]


def label_end(ax, x, y, text, color=INK, dx=4, dy=0):
    ax.annotate(text, (x[-1], y[-1]), textcoords="offset points", xytext=(dx, dy),
                color=color, fontsize=10, va="center")


def log2x(ax):
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{int(v)}"))


def fig1_crossover(out):
    """R-004: Pareto + speedup vs concurrency + TTFT (queueing)."""
    rs = rows("R-004")
    cfgs = [("baseline", "no speculation", INK2, "o"), ("dflash_k4", "DFlash k=4", ORANGE, "s"),
            ("dflash_k8", "DFlash k=8", BLUE, "D")]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    ax = axes[0]
    for cfg, name, col, m in cfgs:
        c, y = series(rs, cfg)
        _, x = series(rs, cfg, "output_token_throughput_per_user")
        ax.plot(x, y, marker=m, color=col, label=name)
        for ci, xi, yi in zip(c, x, y):
            if ci in (1, 256) or (ci == 64 and cfg == "dflash_k8"):
                ax.annotate(f"c={ci}", (xi, yi), textcoords="offset points", xytext=(5, 4), fontsize=8, color=INK2)
    ax.set(xlabel="tokens/s per user (= 1/ITL)", ylabel="tokens/s per GPU",
           title="Pareto: throughput vs interactivity")
    ax.legend(loc="upper right")
    ax = axes[1]
    _, base = series(rs, "baseline")
    for cfg, name, col, m in cfgs[1:]:
        c, y = series(rs, cfg)
        sp = np.array(y) / np.array(base)
        ax.plot(c, sp, marker=m, color=col, label=name)
    ax.legend(loc="upper right")
    ax.axhline(1, color=INK, lw=1, ls="--")
    ax.annotate("break-even", (1, 1), textcoords="offset points", xytext=(2, 4), fontsize=9, color=INK2)
    log2x(ax)
    ax.set(xlabel="concurrency", ylabel="throughput / no-speculation", title="Speculation stops paying off at c≈64")
    ax = axes[2]
    for cfg, name, col, m in cfgs:
        c, y = series(rs, cfg, "time_to_first_token")
        ax.plot(c, y, marker=m, color=col, label=name)
    log2x(ax)
    ax.set_yscale("log")
    ax.set(xlabel="concurrency", ylabel="TTFT (ms, log)", title="…and queues: k=8 TTFT 5.8 s at c=256")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "fig1_crossover.png", dpi=180)


def fig2_cudagraph(out):
    """R-006b: same machine, default 512-token CUDA-graph cap vs 256*(1+k)."""
    rs = rows("R-006b")
    _, base = series(rs, "baseline")
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for cfg, name, col, m in [("dflash_k8", "k=8, default graph cap (512 tok)", ORANGE, "s"),
                              ("dflash_k8_cg2304", "k=8, cap = 256×(1+k) = 2304", BLUE, "D")]:
        c, y = series(rs, cfg)
        sp = np.array(y) / np.array(base)
        ax.plot(c, sp, marker=m, color=col, label=name)
        for ci, s in zip(c, sp):
            if ci in (64, 128):
                ax.annotate(f"{s:.2f}×", (ci, s), textcoords="offset points", xytext=(6, 6 if col == BLUE else -14), fontsize=9, color=INK)
    ax.axhline(1, color=INK, lw=1, ls="--")
    ax.axvspan(56, 140, color=GRID, alpha=0.6, lw=0)
    ax.annotate("k=8 needs 9 tok/req:\n>56 reqs exceeds 512 →\nno CUDA graph (eager)", (60, 2.2), fontsize=9, color=INK2)
    log2x(ax)
    ax.set(xlabel="concurrency", ylabel="throughput / no-speculation",
           title="Raising the CUDA-graph cap: +37% at c=64, +34% at c=128")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "fig2_cudagraph_cap.png", dpi=180)


def fig3_adaptive(out):
    """R-009c: upstream AV vs request-aware fix, relative to fixed k=8; plus trim ratio."""
    rs = rows("R-009c")
    _, ref = series(rs, "dflash_k8_cg2304")
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
    ax = axes[0]
    for cfg, name, col, m in [("dflash_k8_av_cg2304", "upstream adaptive verification", ORANGE, "s"),
                              ("dflash_k8_avfix_cg2304", "+ request-aware cost model (ours)", BLUE, "D")]:
        c, y = series(rs, cfg)
        rel = 100 * (np.array(y) / np.array(ref) - 1)
        ax.plot(c, rel, marker=m, color=col, label=name)
        for ci, v in zip(c, rel):
            ax.annotate(f"{v:+.0f}%", (ci, v), textcoords="offset points", xytext=(5, 5 if col == BLUE else -12),
                        fontsize=9, color=INK)
    ax.axhline(0, color=INK, lw=1, ls="--")
    log2x(ax)
    ax.set(xlabel="concurrency", ylabel="throughput vs fixed k=8 (%)",
           title="Adaptive verification on DFlash + Qwen3.5 (same machine)")
    ax.legend(loc="upper left")
    ax = axes[1]
    trim = defaultdict(dict)
    for cfg in ("dflash_k8_av_cg2304", "dflash_k8_avfix_cg2304"):
        recs = [json.loads(l) for l in (R / "R-009c" / f"{cfg}.av_trace.jsonl").read_text().splitlines()]
        concs = sorted(c for (k, c) in rs if k == cfg)
        by = defaultdict(list)
        for r in recs:
            if r["type"] == "step" and r["num_reqs"] > 0:
                c = min(concs, key=lambda c: abs(np.log2(c) - np.log2(r["num_reqs"])))
                if r["num_reqs"] >= 0.75 * c:
                    by[c].append(1 - r["budget"] / r["sched_drafts"])
        trim[cfg] = {c: 100 * np.mean(v) for c, v in by.items()}
    concs = sorted(trim["dflash_k8_av_cg2304"])
    w = 0.38
    xs = np.arange(len(concs))
    for i, (cfg, name, col) in enumerate([("dflash_k8_av_cg2304", "upstream", ORANGE),
                                          ("dflash_k8_avfix_cg2304", "request-aware (ours)", BLUE)]):
        vals = [trim[cfg].get(c, 0) for c in concs]
        bars = ax.bar(xs + (i - 0.5) * w, vals, width=w - 0.04, color=col, label=name)
        ax.bar_label(bars, fmt="%.0f%%", fontsize=8, color=INK, padding=2)
    ax.set_xticks(xs, [str(c) for c in concs])
    ax.set(xlabel="concurrency", ylabel="drafts trimmed (%)",
           title="Upstream trims where verification is cheap, not where it is expensive")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "fig3_adaptive_verification.png", dpi=180)


def fig4_cost_shape(out):
    """R-009b: vLLM's own profile. <=256 tokens each token is a new request; above, tokens
    are added to the 256 existing requests -> the slope collapses."""
    recs = [json.loads(l) for l in (R / "R-009b" / "dflash_k8_avfix_cg2304.av_trace.jsonl").read_text().splitlines()]
    samples = [r["samples"] for r in recs if r["type"] == "request_aware_samples"][-1]  # the pass that is used
    by = defaultdict(list)
    for nreq, ntok, ms, _, full in samples:
        if full:
            by[(nreq, ntok)].append(ms)
    pts = sorted((t, np.median(v), n) for (n, t), v in by.items())
    a = [(t, m) for t, m, n in pts if n == t]
    b = [(t, m) for t, m, n in pts if n == 256 and t >= 256]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.plot(*zip(*a), marker="o", color=ORANGE, label="N requests × 1 token")
    ax.plot(*zip(*b), marker="D", color=BLUE, label="256 requests × N/256 tokens")
    sa = np.polyfit(*zip(*a), 1)[0]
    sb = np.polyfit(*zip(*b), 1)[0]
    ax.annotate(f"{sa*1000:.0f} µs per extra request", (a[len(a) // 2][0], a[len(a) // 2][1]),
                textcoords="offset points", xytext=(18, 0), fontsize=10, color=INK)
    ax.annotate(f"{sb*1000:.0f} µs per extra token\nin an existing request", (b[-4][0], b[-4][1]),
                textcoords="offset points", xytext=(-60, -45), fontsize=10, color=INK)
    ax.set(xlabel="target tokens in the step", ylabel="forward time (ms)",
           title=f"Hybrid model: an extra request costs ~{sa/sb:.0f}× an extra verified token")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "fig4_cost_shape.png", dpi=180)


def fig5_draft_length(out):
    """R-007: per-position survival P(first i drafts accepted), D=8 vs D=16, c=8."""
    import re
    rs = rows("R-007")
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for cfg, name, col, m in [("dflash_k8_cg2304", "draft length D=8", BLUE, "D"),
                              ("dflash_k16_cg4352", "draft length D=16", ORANGE, "s")]:
        d = rs[(cfg, 8)]["spec_delta"]
        drafts = sum(v for k, v in d.items() if k.startswith("vllm:spec_decode_num_drafts_total"))
        pp = {int(re.search(r'position="(\d+)"', k).group(1)): v for k, v in d.items()
              if "accepted_tokens_per_pos" in k}
        x = np.arange(1, max(pp) + 2)
        y = [pp.get(i, 0) / drafts for i in range(len(x))]
        ax.plot(x, y, marker=m, color=col, label=name)
        label_end(ax, list(x), y, name, INK2)
    ax.set(xlabel="draft position i", ylabel="P(first i drafts accepted)", ylim=(0, 1),
           title="Drafting longer does not improve the early positions")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "fig5_draft_length.png", dpi=180)


def fig8_memory(out):
    """D-010: per-request memory ~ (1+k) x 48 MiB GDN state + KV -> max running requests."""
    pool_gib = {"baseline": 58.8, "k=4": 56.45, "k=8": 56.45}  # R-004 logs ("Available KV cache memory")
    kv_mib = 21
    pred = {"baseline": min(256, pool_gib["baseline"] * 1024 / (48 + kv_mib)),
            "k=4": pool_gib["k=4"] * 1024 / (5 * 48 + kv_mib),
            "k=8": pool_gib["k=8"] * 1024 / (9 * 48 + kv_mib)}
    meas = {"baseline": 256, "k=4": 196, "k=8": 113}  # Running reqs at c=256 (R-004 server logs)
    names = list(pred)
    xs = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    b1 = ax.bar(xs - 0.2, [pred[n] for n in names], 0.36, color=BLUE, label="predicted from config")
    b2 = ax.bar(xs + 0.2, [meas[n] for n in names], 0.36, color=ORANGE, label="measured (R-004, c=256)")
    ax.bar_label(b1, fmt="%.0f", fontsize=9, color=INK, padding=2)
    ax.bar_label(b2, fmt="%.0f", fontsize=9, color=INK, padding=2)
    ax.set_xticks(xs, names)
    ax.set(ylabel="max concurrently running requests",
           title="GDN state per request ≈ (1+k) × 48 MiB explains the queueing")
    ax.set_ylim(0, 300)
    ax.annotate("baseline: capped by\nmax_num_seqs = 256", (0, 272), ha="center", fontsize=8, color=INK2)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "fig8_memory_model.png", dpi=180)


def _kernel_ms_per_step(sqlite_path, steps=100):
    import sqlite3
    import sys
    sys.path.insert(0, "analysis")
    from nsys_breakdown import classify
    c = sqlite3.connect(sqlite_path).cursor()
    ks = c.execute("SELECT k.end - k.start, s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k "
                   "JOIN StringIds s ON k.demangledName = s.id").fetchall()
    by = defaultdict(float)
    for dur, name in ks:
        by[classify(name)] += dur / 1e6 / steps
    return by


def fig6_nsys(out):
    """R-011 a/b: GPU kernel time per step by category, no-spec vs DFlash k=8 (graph cap raised), c=64."""
    base = _kernel_ms_per_step(R / "R-011" / "baseline_c64" / "trace.sqlite")
    k8 = _kernel_ms_per_step(R / "R-011" / "dflash_k8_cg2304_c64" / "trace.sqlite")
    cats = sorted(set(base) | set(k8), key=lambda k: -k8.get(k, 0))
    ys = np.arange(len(cats))[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    b1 = ax.barh(ys + 0.2, [base.get(k, 0) for k in cats], 0.38, color=INK2, label="no speculation (1 tok/req/step)")
    b2 = ax.barh(ys - 0.2, [k8.get(k, 0) for k in cats], 0.38, color=BLUE, label="DFlash k=8 (9 tok/req/step)")
    ax.bar_label(b1, fmt="%.1f", fontsize=8, color=INK, padding=2)
    ax.bar_label(b2, fmt="%.1f", fontsize=8, color=INK, padding=2)
    xmax = max(k8.values()) * 1.25
    ax.set_xlim(0, xmax)
    ax.annotate("k=8 / no-spec", (xmax * 0.955, ys[0] + 0.62), fontsize=8, color=INK2, ha="center")
    for k, y in zip(cats, ys):
        if base.get(k):
            ax.annotate(f"×{k8.get(k, 0) / base[k]:.1f}", (xmax * 0.955, y), fontsize=9,
                        color=INK, va="center", ha="center")
    ax.set_yticks(ys, cats)
    ax.set(xlabel="GPU kernel time per engine step (ms), c=64",
           title="Verification cost on Qwen3.5 is dominated by GDN state I/O")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", bbox_to_anchor=(0.86, 0.0))
    fig.tight_layout()
    fig.savefig(out / "fig6_nsys_breakdown.png", dpi=180)


def fig7_quality(out):
    """R-010: GSM8K (200, greedy, no thinking). Output identity vs baseline@c32, compared with
    the baseline itself at a different batch size (numerical non-determinism floor)."""
    q = json.loads((R / "R-010" / "quality.json").read_text())["results"]
    rows_ = [("baseline@c8", "no-spec, c=8\n(batch-size only)", INK2),
             ("dflash_k8_cg2304@c32", "DFlash k=8", BLUE),
             ("dflash_k8_avfix_cg2304@c32", "DFlash k=8 +\nadaptive verif. (ours)", ORANGE)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for ax, key, title in [(axes[0], "identical_text_vs_ref", "Identical output text vs no-spec @c=32"),
                           (axes[1], "same_answer_vs_ref", "Same final answer vs no-spec @c=32")]:
        vals = [100 * q[t][key] for t, _, _ in rows_]
        bars = ax.bar(range(3), vals, color=[c for _, _, c in rows_], width=0.6)
        ax.bar_label(bars, fmt="%.1f%%", fontsize=9, color=INK, padding=2)
        ax.set_xticks(range(3), [n for _, n, _ in rows_], fontsize=9)
        ax.set(ylim=(0, 105), ylabel="% of 200 GSM8K problems", title=title)
        ax.grid(axis="x", visible=False)
    acc = "   ".join(f"{name} {100*q[t]['accuracy']:.1f}%" for t, name in
                     [("baseline@c32", "no-spec c=32:"), ("baseline@c8", "no-spec c=8:"),
                      ("dflash_k8_cg2304@c32", "DFlash k=8:"), ("dflash_k8_avfix_cg2304@c32", "DFlash k=8 + AV (ours):")])
    fig.text(0.5, 0.015, "GSM8K accuracy (200 problems, greedy)   " + acc, ha="center", fontsize=9.5, color=INK2)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out / "fig7_quality.png", dpi=180)


def fig9_single_slot(out, run="R-016c", suffix="_nopc", fname="fig9_single_slot.png",
                     title="Pareto (prefix caching off, same machine)"):
    """R-016c (C1, prefix caching off) / R-023 (C2, prefix caching on): one GDN state slot per
    request -> more running requests -> less queueing."""
    rs = rows(run)
    cfgs = [("baseline" + suffix, "no speculation", INK2, "o"),
            ("dflash_k8_cg2304" + suffix, "DFlash k8, upstream CUDA", BLUE, "s"),
            ("dflash_k8_tri_cg2304" + suffix, "DFlash k8, upstream Triton", YELLOW, "v"),
            ("dflash_k8_rc_cg2304" + suffix, "record/commit, 1+k slots", ORANGE, "^"),
            ("dflash_k8_rc1_cg2304" + suffix, "record/commit, 1 slot (ours)", AQUA, "D")]
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.8))
    for cfg, lab, col, mk in cfgs:
        pts = sorted((c, r) for (k, c), r in rs.items() if k == cfg)
        if not pts:
            continue
        cs = [c for c, _ in pts]
        axs[0].plot([r["output_token_throughput_per_user"] for _, r in pts],
                    [r["output_token_throughput"] for _, r in pts], marker=mk, color=col, label=lab)
        run = [(r.get("gauges", {}).get("num_requests_running") or {}).get("max") for _, r in pts]
        axs[1].plot(cs, run, marker=mk, color=col, label=lab)
        axs[2].plot(cs, [r["time_to_first_token"] / 1000 for _, r in pts], marker=mk, color=col, label=lab)
    axs[0].set(xlabel="tok/s/user", ylabel="tok/s/gpu", title=title)
    log2x(axs[1])
    axs[1].set(xlabel="client concurrency", ylabel="max running requests (server /metrics)",
               title="Capacity: requests the scheduler can hold")
    axs[1].plot([1, 256], [1, 256], color=GRID, lw=1, ls="--", zorder=0)
    log2x(axs[2])
    axs[2].set_yscale("log")
    axs[2].set(xlabel="client concurrency", ylabel="mean TTFT (s, log)", title="Queueing shows up as TTFT")
    axs[0].legend(loc="lower left", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / fname, dpi=180)


def fig10_single_slot_prefix(out):
    """R-023 (C2): same as fig9 with prefix caching ON (mamba align mode)."""
    fig9_single_slot(out, run="R-023", suffix="", fname="fig10_single_slot_prefix_caching.png",
                     title="Pareto (prefix caching ON, same machine)")


def fig12_cross_dataset(out):
    """R-026 (+ R-024 for GSM8K): same-machine ratios at c=128 and c=256 per dataset."""
    sets = [("GSM8K", None), ("MT-Bench", "R-026a"), ("HumanEval", "R-026b"), ("MATH500", "R-026c"),
            ("MBPP", "R-026d")]
    gsm = json.loads(Path("results/R-024_summary.json").read_text())["per_concurrency"]
    data = {}
    for name, run in sets:
        for c in (128, 256):
            if run is None:
                r = gsm[str(c)]["ratios"]
                data[(name, c)] = (r["ours_vs_upstream"][0], r["ours_vs_baseline"][0], r["upstream_vs_baseline"][0],
                                   gsm[str(c)]["accept_len"]["dflash_k8_rc1_cg2304"][0])
            else:
                rs = rows(run)
                b, u, o = (rs[(k, c)] for k in ("baseline", "dflash_k8_cg2304", "dflash_k8_rc1_cg2304"))
                t = lambda x: x["output_token_throughput"]
                data[(name, c)] = (t(o) / t(u), t(o) / t(b), t(u) / t(b), o["accept_len"])
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    xs = np.arange(len(sets))
    for ax, c in zip(axs, (128, 256)):
        for j, (idx, lab, col) in enumerate(((2, "upstream DFlash / no speculation", BLUE),
                                              (1, "ours / no speculation", ORANGE),
                                              (0, "ours / upstream DFlash", AQUA))):
            vals = [data[(n, c)][idx] for n, _ in sets]
            bars = ax.bar(xs + (j - 1) * 0.27, vals, 0.25, color=col, label=lab)
            ax.bar_label(bars, fmt="%.2f", fontsize=7.5, color=INK, padding=1)
        ax.axhline(1.0, color=INK2, lw=1, ls="--")
        ax.set_xticks(xs, [f"{n}\nAL {data[(n, c)][3]:.1f}" for n, _ in sets])
        ax.set(title=f"c = {c}", ylabel="throughput ratio (same machine)" if c == 128 else None)
        ax.set_ylim(0, 1.45)
    axs[0].legend(loc="upper left", fontsize=8.5)
    fig.suptitle("Across datasets: single slot always beats upstream DFlash at c=256; vs. no speculation it depends "
                 "on acceptance length (AL)", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(out / "fig12_cross_dataset.png", dpi=180)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="report/figures")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in (fig1_crossover, fig2_cudagraph, fig3_adaptive, fig4_cost_shape, fig5_draft_length, fig6_nsys,
              fig7_quality, fig8_memory, fig9_single_slot, fig10_single_slot_prefix,
              fig12_cross_dataset):
        f(out)
        print("wrote", f.__name__)
