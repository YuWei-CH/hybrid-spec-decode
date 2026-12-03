"""Slide figures for walls 1-4 (2026-12-03). No new runs: every number is copied from
docs/runlog.md / docs/changes.md, with the run id next to it.

Usage: .venv/bin/python analysis/slide_figures.py [--out report/figures]

Style follows analysis/figures.py (same palette, recessive grid, one y-axis per panel,
direct labels so identity is never color-only).
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID, AXIS, LIGHT = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#bdbdbd"

plt.rcParams.update({
    "font.size": 13, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.titlesize": 14, "axes.axisbelow": True, "hatch.color": "white", "hatch.linewidth": 1.5,
})


TALL = False  # set by --tall: stack the two panels for the slide's right column


def panels(ratio):
    if TALL:
        return plt.subplots(2, 1, figsize=(6.4, 7.6), gridspec_kw={"height_ratios": [1, 1]})
    return plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": ratio})


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(out / (name.replace(".png", "_tall.png") if TALL else name), dpi=200)
    plt.close(fig)


def wall1_capacity(out):
    """R-016c (prefix caching off, same machine, GSM8K): max running requests and mean TTFT."""
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from figures import rows
    rs = rows("R-016c")
    cfgs = [("baseline_nopc", "no spec", INK2, "o"),
            ("dflash_k8_cg2304_nopc", "upstream DFlash k=8", BLUE, "s"),
            ("dflash_k8_rc1_cg2304_nopc", "ours: 1 state per request", AQUA, "D")]
    fig, (a, b) = panels([1, 1])
    for cfg, lab, col, mk in cfgs:
        pts = sorted((c, r) for (k, c), r in rs.items() if k == cfg)
        cs = [c for c, _ in pts]
        run = [(r.get("gauges", {}).get("num_requests_running") or {}).get("max") for _, r in pts]
        ttft = [r["time_to_first_token"] / 1000 for _, r in pts]
        a.plot(cs, run, marker=mk, color=col, lw=2.2, ms=8, label=lab)
        b.plot(cs, ttft, marker=mk, color=col, lw=2.2, ms=8, label=lab)
    for ax in (a, b):
        ax.set_xscale("log", base=2)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{int(v)}"))
        ax.set_xlabel("client concurrency")
    a.plot([1, 256], [1, 256], color=AXIS, lw=1, ls="--", zorder=0)
    a.set_ylabel("max running requests")
    a.set_title("Requests that fit in VRAM (R-016c)")
    a.legend(loc="upper left", fontsize=11)
    b.set_yscale("log")
    b.set_ylabel("mean TTFT (s, log)")
    b.set_title("The rest wait in the queue")
    save(fig, out, "fig9b_capacity.png")


def wall2_cpu(out):
    """Left: one spec step split into GPU busy / GPU idle (R-032, MT-Bench c=128, single slot).
    Right: allocate_slots per step (R-031s control samples, c=128, GSM8K; order of magnitude)."""
    fig, (a, b) = panels([1.35, 1])

    steps = [("pure decode", 41.8, 5.5), ("decode + prefill\n(53% of steps)", 47.1, 45.9)]
    for i, (name, busy, idle) in enumerate(steps):
        a.barh(i, busy, color=BLUE, height=0.55, edgecolor="white", linewidth=2)
        a.barh(i, idle, left=busy, color=LIGHT, height=0.55, hatch="//", edgecolor="white", linewidth=2)
        a.text(busy / 2, i, f"GPU busy\n{busy:.1f} ms", ha="center", va="center", color="white", fontsize=12)
        if idle > 15:
            a.text(busy + idle / 2, i, f"GPU idle\n{idle:.1f} ms", ha="center", va="center", color=INK, fontsize=12)
        else:
            a.text(busy + idle + 1.5, i, f"GPU idle {idle:.1f} ms", ha="left", va="center", color=INK, fontsize=12)
    a.set_yticks(range(len(steps)), [s[0] for s in steps])
    a.invert_yaxis()
    a.set_xlabel("time per engine step (ms)")
    a.set_title("GPU waits on the CPU (nsys, R-032)")
    a.grid(axis="y", visible=False)
    a.set_xlim(0, 100)

    cfg = [("no spec\n4 KV groups", 0.9, LIGHT), ("upstream k=8\n38 groups", 9.5, BLUE),
           ("ours, before fix\n38 groups", 6.9, AQUA)]
    xs = range(len(cfg))
    b.bar(xs, [c[1] for c in cfg], color=[c[2] for c in cfg], width=0.6, edgecolor="white", linewidth=2)
    for x, (_, v, _) in zip(xs, cfg):
        b.text(x, v + 0.25, f"≈{v:g} ms", ha="center", va="bottom", color=INK, fontsize=12)
    b.set_xticks(list(xs), [c[0] for c in cfg])
    b.set_ylabel("allocate_slots per step (ms)")
    b.set_title("KV bookkeeping per step (R-031s)")
    b.grid(axis="x", visible=False)
    b.set_ylim(0, 11.5)

    save(fig, out, "fig13_cpu_wall.png")


def wall3_padding(out):
    """Left: requests in the batch vs requests the replayed AV graph was recorded for
    (min(9c, max_num_seqs=256)). Right: never-trim / fixed k=8, MT-Bench (R-048)."""
    fig, (a, b) = panels([1.3, 1])

    cs = [32, 64, 128, 256]
    xs = range(len(cs))
    wd = 0.36
    a.bar([x - wd / 2 for x in xs], cs, width=wd, color=AQUA, edgecolor="white", linewidth=2,
          label="requests in the batch")
    a.bar([x + wd / 2 for x in xs], [256] * 4, width=wd, color=LIGHT, hatch="//", edgecolor="white",
          linewidth=2, label="requests the graph runs")
    for x, c in zip(xs, cs):
        a.text(x + wd / 2, 200, f"{256 // c}×", ha="center", va="center", color=INK, fontsize=15,
               fontweight="bold", bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none"))
    a.set_xticks(list(xs), [f"c={c}\n{9 * c} tokens" for c in cs])
    a.set_ylim(0, 345)
    a.set_yticks([0, 64, 128, 192, 256])
    a.set_ylabel("requests per step")
    a.set_title("With AV, graphs are recorded for 256 requests")
    a.legend(loc="upper left", fontsize=11, ncol=2)
    a.grid(axis="x", visible=False)

    pts = [("c=32", 0.877, 0.961), ("c=64", 0.949, 0.987)]
    xs2 = range(len(pts))
    b.bar([x - wd / 2 for x in xs2], [p[1] for p in pts], width=wd, color=LIGHT, hatch="//",
          edgecolor="white", linewidth=2, label="before fix")
    b.bar([x + wd / 2 for x in xs2], [p[2] for p in pts], width=wd, color=AQUA, edgecolor="white",
          linewidth=2, label="after fix")
    for x, (_, v0, v1) in zip(xs2, pts):
        b.text(x - wd / 2, v0 - 0.006, f"{v0:.3f}", ha="center", va="top", fontsize=12, color=INK,
               bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))
        b.text(x + wd / 2, v1 - 0.006, f"{v1:.3f}", ha="center", va="top", fontsize=12, color="white")
    b.axhline(1.0, color=INK2, linestyle="--", linewidth=1.2)
    b.text(-0.5, 1.003, "fixed k=8 = 1.0", ha="left", va="bottom", color=INK2, fontsize=11)
    b.set_xticks(list(xs2), [p[0] for p in pts])
    b.set_ylim(0.8, 1.06)
    b.set_ylabel("never-trim ÷ fixed k=8")
    b.set_title("AV on, never trims (MT-Bench, R-048)")
    b.legend(loc="upper right", fontsize=11, ncol=2)
    b.grid(axis="x", visible=False)

    save(fig, out, "fig14_av_padding.png")


def wall4_drafter(out):
    """Left: KV pages per request for one 576-token block (24 + 24T -> 24 + 16T, C-012).
    Right: KV capacity (R-043) and running requests at GSM8K c=512 (R-045)."""
    fig, (a, b) = panels([1.5, 1])

    parts_before = [("GDN state", 24, BLUE, None), ("target attn", 8, YELLOW, None),
                    ("drafter used", 6, AQUA, None), ("drafter padding", 10, LIGHT, "//")]
    parts_after = [("GDN state", 24, BLUE, None), ("target attn", 8, YELLOW, None),
                   ("drafter used", 6, AQUA, None), ("drafter padding", 2, LIGHT, "//")]
    for i, parts in enumerate([parts_before, parts_after]):
        left = 0
        for name, n, col, hatch in parts:
            a.barh(i, n, left=left, color=col, hatch=hatch, height=0.55, edgecolor="white", linewidth=2)
            txt_col = "white" if col in (BLUE, AQUA) else INK
            a.barh(i, n, left=left, color=col, hatch=hatch, height=0.55, edgecolor="white", linewidth=2,
                   label=name if i == 0 else None)
            a.text(left + n / 2, i, f"{n}", ha="center", va="center", color=txt_col, fontsize=13)
            left += n
        a.text(left + 0.8, i, f"{left} pages", va="center", color=INK, fontsize=12, fontweight="bold")
    a.set_yticks([0, 1], ["drafter in\n2 KV groups", "drafter in\n1 KV group"])
    a.set_xlim(0, 58)
    a.set_ylim(1.6, -0.9)
    a.legend(loc="upper center", ncol=4, fontsize=10.5, bbox_to_anchor=(0.45, 1.0), handlelength=1.2,
             columnspacing=1.0)
    a.set_xlabel("KV pages per request, per 576-token block (8 layers per group)")
    a.set_title("Drafter: 16 pages reserved, 6 used")
    a.grid(axis="y", visible=False)

    labels = ["KV capacity\n(tokens)", "running at\nc=512, GSM8K"]
    before, after = [312.644, 406], [386.454, 494]
    # two separate scales -> normalize to "before = 100%" so one axis is honest
    xs = range(2)
    wd = 0.36
    b.bar([x - wd / 2 for x in xs], [100, 100], width=wd, color=LIGHT, hatch="//", edgecolor="white",
          linewidth=2, label="2 KV groups")
    b.bar([x + wd / 2 for x in xs], [100 * a_ / b_ for a_, b_ in zip(after, before)], width=wd,
          color=AQUA, edgecolor="white", linewidth=2, label="1 KV group")
    raw = [("312,644", "386,454"), ("406", "494")]
    for x, (r0, r1), b0, a1 in zip(xs, raw, before, after):
        b.text(x - wd / 2, 101.5, r0, ha="center", va="bottom", fontsize=11, color=INK)
        b.text(x + wd / 2, 100 * a1 / b0 + 1.5, f"{r1}\n(+{100 * (a1 / b0 - 1):.1f}%)", ha="center",
               va="bottom", fontsize=11, color=INK)
    b.set_xticks(list(xs), labels)
    b.set_ylim(0, 175)
    b.set_ylabel("% of before")
    b.set_title("R-043 / R-045")
    b.legend(loc="upper center", fontsize=11, ncol=2)
    b.grid(axis="x", visible=False)

    save(fig, out, "fig15_drafter_kv.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="report/figures")
    ap.add_argument("--tall", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    TALL = args.tall
    wall1_capacity(out)
    wall2_cpu(out)
    wall3_padding(out)
    wall4_drafter(out)
    print("ok")
