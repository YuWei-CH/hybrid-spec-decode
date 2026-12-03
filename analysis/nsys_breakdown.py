"""Summarize an nsys trace exported to SQLite (from infra/modal_app.py::profile).

Prints: capture window, GPU busy/idle, kernel time by category, whether kernels
came from CUDA graphs, and per-step (NVTX `execute_context_*`) timing.

Usage:
  .venv/bin/python analysis/nsys_breakdown.py results/R-005/dflash_k8_c64/trace.sqlite [more.sqlite ...]
"""

import bisect
import sqlite3
import sys

CATEGORIES = [
    ("GDN record (ours, C-004/5)", ("record_kernel",)),
    ("GDN commit (ours, C-004/5/8)", ("commit_kernel", "commit_multi_kernel")),
    ("GDN (linear attn)", ("gdn", "delta_rule", "DeltaRule", "causal_conv1d")),
    ("attention (FA)", ("FlashAttn", "flash_fwd", "flash::")),
    ("GEMM", ("nvjet", "gemm", "Gemm", "cutlass")),
    ("norm", ("rmsnorm", "RMSNorm", "norm_kernel")),
    ("activation", ("silu", "act_and_mul", "gelu")),
    ("sampling / rejection", ("reject", "sample", "argmax", "gumbel", "topk", "softmax")),
]


def classify(name: str) -> str:
    for cat, keys in CATEGORIES:
        if any(k in name for k in keys):
            return cat
    return "other (elementwise/copy/...)"


def union_busy(intervals):
    busy, cur_s, cur_e = 0, None, None
    for s, e in intervals:
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                busy += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    return busy + ((cur_e - cur_s) if cur_e is not None else 0)


def analyze(path: str) -> None:
    c = sqlite3.connect(path).cursor()
    kernels = c.execute(
        "SELECT k.start, k.end, s.value, k.graphNodeId FROM CUPTI_ACTIVITY_KIND_KERNEL k "  # demangled name: shortName drops template args (e.g. FlashAttn)
        "JOIN StringIds s ON k.demangledName = s.id ORDER BY k.start").fetchall()
    if not kernels:
        print(f"{path}: no kernels captured")
        return
    t0, t1 = kernels[0][0], max(k[1] for k in kernels)
    window = t1 - t0
    busy = union_busy([(s, e) for s, e, _, _ in kernels])
    in_graph = sum(1 for k in kernels if k[3])
    print(f"== {path}")
    print(f"window {window/1e6:.1f} ms | GPU busy {100*busy/window:.1f}% | "
          f"kernels {len(kernels)} ({100*in_graph/len(kernels):.1f}% from CUDA graphs)")

    by_cat = {}
    for s, e, n, _ in kernels:
        by_cat[classify(n)] = by_cat.get(classify(n), 0) + (e - s)
    total = sum(by_cat.values())
    for cat, t in sorted(by_cat.items(), key=lambda x: -x[1]):
        print(f"  {cat:<30}{t/1e6:9.1f} ms {100*t/total:5.1f}%")

    steps = c.execute("SELECT start, end, text FROM NVTX_EVENTS "
                      "WHERE text LIKE '%execute_context%' AND end IS NOT NULL ORDER BY start").fetchall()
    if steps:
        decode = [x for x in steps if x[2].startswith("execute_context_0(0)")]
        dur = sorted((e - s) / 1e6 for s, e, _ in decode) or [0]
        starts = [k[0] for k in kernels]
        in_range = sum(
            sum(min(kernels[i][1], e) - max(kernels[i][0], s)
                for i in range(bisect.bisect_left(starts, s), bisect.bisect_left(starts, e)))
            for s, e, _ in decode)
        print(f"  steps: {len(steps)} total, {len(decode)} pure-decode; decode step ms "
              f"median {dur[len(dur)//2]:.1f} p90 {dur[9*len(dur)//10]:.1f}; "
              f"kernel time inside decode ranges {100*in_range/max(1, sum(e - s for s, e, _ in decode)):.1f}%")
        print(f"  example step label: {decode[0][2] if decode else steps[0][2]}")
    launches = c.execute(
        "SELECT s.value, COUNT(*) FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON r.nameId = s.id "
        "WHERE s.value LIKE '%Launch%' GROUP BY s.value ORDER BY 2 DESC").fetchall()
    print("  launch APIs:", ", ".join(f"{n}={cnt}" for n, cnt in launches[:5]))


if __name__ == "__main__":
    for p in sys.argv[1:]:
        analyze(p)
