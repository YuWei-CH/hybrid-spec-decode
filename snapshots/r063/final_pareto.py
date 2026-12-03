"""Final multi-machine Pareto curves (R-063): x = tok/s/user, y = tok/s/gpu, mean +/- std over the kept rows.

Usage (the post-C-018 final curves; offline, reads results/):
  .venv/bin/python analysis/final_pareto.py --dataset MT-Bench --runs R-063a1,R-063a2 --high R-063h1,R-063h2 -o report/fig_final_v2_pareto_mtbench.png
  .venv/bin/python analysis/final_pareto.py --dataset GSM8K    --runs R-063b1,R-063b2 --high R-063h3,R-063h4 -o report/fig_final_v2_pareto_gsm8k.png
  (pre-fix R-060: same with R-060a1,R-060a2 / R-060h1,R-060h2 and R-060b1,R-060b2 / R-060h3,R-060h4)

Rules (see docs/runlog.md R-046, R-055, R-056):
  * no-spec = rows of `baseline` and `baseline_noat` pooled per concurrency. Rows in vLLM's slow
    per-process state (tok/s/user < 0.8 x the fastest pooled row) are dropped, and the series reports the
    mean of the remaining rows. Taking the fast state is conservative for every "spec vs no-spec" claim.
  * Every row is also checked for the aiperf long-tail artefact: tok/s/gpu below 0.7 x (tok/s/user x
    concurrency) is flagged (printed, not dropped). Normal rows sit at 0.75-0.9 because tok/s/user
    excludes TTFT and the ramp.
  * The high-concurrency points (max_num_seqs 512) are separate series: they are a different server
    config, not a continuation of the 256 sweep.
Writes the figure plus a JSON/Markdown table (same basename) with mean, std, n per point.
"""
import argparse
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SERIES = [  # (label, configs pooled into the series, colour)
    ("no speculation (vLLM)", ("baseline", "baseline_noat"), "#666666"),
    ("upstream DFlash k=8", ("dflash_k8_cg2304",), "#f47230"),
    ("ours: single-slot GDN + CPU/KV fixes", ("dflash_k8_rc1_pb4g8sw_cg2304",), "#257de0"),
    ("ours + adaptive verification (C-015, gate 16)", ("dflash_k8_rc1_pb4g8sw_avdg16_cg2304",), "#00b894"),
    ("no speculation, max_num_seqs 512", ("baseline_s512", "baseline_noat_s512"), "#9c9c9c"),
    ("ours, high-concurrency config (table C, max_num_seqs 512)", ("dflash_k8_rc1_pb4g8sw_stC_s512cg2560",), "#6a4ce2"),
]
NOSPEC = {"no speculation (vLLM)", "no speculation, max_num_seqs 512"}


def _artifact(run, r, name):
    """The aiperf artifact of one row (review finding 10/11 backfill for runs before the fix)."""
    f = Path("results") / run / r["config"] / f"c{r['concurrency']}" / name  # top level = whole profiling run
    return json.loads(f.read_text()) if f.exists() else None


def _stat(d, name, stat):
    if isinstance(d, dict):
        if name in d and isinstance(d[name], dict):
            return d[name].get(stat)
        for v in d.values():
            x = _stat(v, name, stat)
            if x is not None:
                return x
    return None


def rows(run, dataset, problems):
    """Load one run with the review-finding-12 checks: H100 only, the expected dataset, rc == 0,
    one row per (config, concurrency). Violations are collected in `problems` and the row skipped."""
    out, seen = [], set()
    for line in (Path("results") / run / "sweep.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if "aiperf exports in" in str(r.get("error", "")):
            # R-063: the sweep's uniqueness check counted aiperf's per-phase copies and blanked every
            # row. The artifact dir is wiped before each aiperf run, so its TOP-LEVEL export is this
            # row's measurement: recover the metrics from it and mark the row.
            exp = _artifact(run, r, "profile_export_aiperf.json")
            if exp:
                for k in ("output_token_throughput", "output_token_throughput_per_user", "time_to_first_token",
                          "inter_token_latency", "request_latency", "output_sequence_length", "request_count"):
                    v = exp.get(k)
                    r[k] = v.get("avg") if isinstance(v, dict) else v
                r["recovered_from_artifact"] = True
                del r["error"]
        if "error" in r or not (r.get("output_token_throughput") and r.get("output_token_throughput_per_user")):
            problems.append(f"{run}: skipped failed row {r.get('config')} c={r.get('concurrency')}")
            continue
        cmd = r.get("aiperf_cmd") or []
        ds = cmd[cmd.index("--public-dataset") + 1] if "--public-dataset" in cmd else None
        why = []
        if "H100" not in (r.get("gpu") or ""):
            why.append(f"gpu={r.get('gpu')!r}")
        if ds != f"spec_al_{dataset}":
            why.append(f"dataset={ds}")
        if r.get("returncode") not in (0, None):
            why.append(f"rc={r.get('returncode')}")
        key = (r["config"], r["concurrency"])
        if key in seen:
            why.append("duplicate (config, concurrency)")
        if why:
            problems.append(f"{run}: rejected {key}: {', '.join(why)}")
            continue
        seen.add(key)
        if r.get("request_latency_p99") is None:  # runs before the sweep fix: read the export
            exp = _artifact(run, r, "profile_export_aiperf.json")
            for k in ("time_to_first_token", "request_latency"):
                r[f"{k}_p99"] = _stat(exp, k, "p99") if exp else None
        if r.get("accept_len_profiling") is None and r.get("accept_len"):
            sm = _artifact(run, r, "server_metrics_export.json")
            if sm and sm.get("metrics_phase") == "profiling":
                tot = lambda k: sum(x["stats"]["total"] for x in sm["metrics"].get(k, {}).get("series", []))
                if tot("vllm:spec_decode_num_drafts"):
                    r["accept_len_profiling"] = 1 + tot("vllm:spec_decode_num_accepted_tokens") / tot("vllm:spec_decode_num_drafts")
        r["_run"] = run
        out.append(r)
    return out


def ms(xs):
    return (st.mean(xs), st.stdev(xs) if len(xs) > 1 else 0.0, len(xs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--high", default="")
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args()
    ds = a.dataset.lower().replace("-", "")
    problems = []
    allrows = [r for run in a.runs.split(",") for r in rows(run, ds, problems)]
    allrows += [r for run in a.high.split(",") if run for r in rows(run, ds, problems)]

    flags = []
    for r in allrows:
        est = r["output_token_throughput_per_user"] * r["concurrency"]
        # tok/s/user excludes TTFT and ramp, so tok/s/gpu is normally 75-90% of tok/s/user x c;
        # a real long tail (R-046a2: 9110 vs 17.5k) drops it to ~0.5.
        if r["output_token_throughput"] / est < 0.7 and r["concurrency"] > 1:
            flags.append(f"long-tail? {r['_run']} {r['config']} c={r['concurrency']}: "
                         f"tok/s/gpu={r['output_token_throughput']:.0f} vs tok/s/user*c={est:.0f}")

    table = {}
    dropped = []
    for label, cfgs, _ in SERIES:
        by_c = defaultdict(list)
        for r in allrows:
            if r["config"] in cfgs:
                by_c[r["concurrency"]].append(r)
        pts = {}
        for c, rs in sorted(by_c.items()):
            if label in NOSPEC and len(rs) > 1:
                med = max(x["output_token_throughput_per_user"] for x in rs)  # the fast state is the reference
                keep = [x for x in rs if x["output_token_throughput_per_user"] >= 0.8 * med]
                dropped += [f"slow state dropped: {x['_run']} {x['config']} c={c} "
                            f"tok/s/user={x['output_token_throughput_per_user']:.1f} (fastest {med:.1f})"
                            for x in rs if x not in keep]
                rs = keep
            g, gs, n = ms([x["output_token_throughput"] for x in rs])
            u, us, _ = ms([x["output_token_throughput_per_user"] for x in rs])
            t, _, _ = ms([x["time_to_first_token"] or 0 for x in rs])
            al = [x.get("accept_len_profiling") or x["accept_len"] for x in rs if x.get("accept_len")]
            p99 = lambda k: (st.mean(v) if (v := [x[k] for x in rs if x.get(k) is not None]) else None)
            pts[c] = {"tok_s_gpu": g, "tok_s_gpu_std": gs, "tok_s_user": u, "tok_s_user_std": us,
                      "ttft_ms": t, "ttft_p99_ms": p99("time_to_first_token_p99"),
                      "e2e_p99_ms": p99("request_latency_p99"),
                      "accept_len": st.mean(al) if al else None, "n": n,
                      "gpus": sorted({x.get("gpu", "") for x in rs}), "runs": sorted({x["_run"] for x in rs})}
        if pts:
            table[label] = pts

    fig, ax = plt.subplots(figsize=(8.5, 6), dpi=150)
    for label, _, colour in SERIES:
        if label not in table:
            continue
        pts = table[label]
        cs = sorted(pts)
        xs = [pts[c]["tok_s_user"] for c in cs]
        ys = [pts[c]["tok_s_gpu"] for c in cs]
        ax.errorbar(xs, ys, xerr=[pts[c]["tok_s_user_std"] for c in cs], yerr=[pts[c]["tok_s_gpu_std"] for c in cs],
                    color=colour, marker="o", markersize=4, linewidth=2 if "ours" in label else 1.5,
                    linestyle="--" if label in NOSPEC else "-", capsize=2, elinewidth=0.8, label=label)
        if label == "no speculation (vLLM)" or "adaptive" in label:
            marks = (1, 32, 256)
        elif "high-concurrency" in label:
            marks = (512,)
        else:
            continue  # concurrency labels on a few series only, so they do not collide
        for c, x, y in zip(cs, xs, ys):
            if c in marks:
                ax.annotate(f"c={c}", (x, y), textcoords="offset points", xytext=(4, 4), fontsize=7, color="#191919")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("tok/s per user (log)")
    ax.set_ylabel("tok/s per GPU (log)")
    # n differs per point (no-spec pools two configs; slow-state rows are dropped), so the title must
    # not claim a fixed machine count (self-review AC-04); the per-point n is in the .md/.json table.
    ax.set_title(f"Qwen3.5-4B on 1x H100, {a.dataset}: mean ± std over kept rows (n per point in table)")
    ax.grid(True, which="both", color="#e5e5e5", linewidth=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=7.5, frameon=False, loc="lower left")
    fig.tight_layout()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)

    out.with_suffix(".json").write_text(json.dumps({"dataset": a.dataset, "runs": a.runs, "high": a.high,
                                                    "table": table, "flags": flags, "dropped": dropped,
                                                    "problems": problems}, indent=1))
    concs = sorted({c for pts in table.values() for c in pts})
    md = ["| series | " + " | ".join(f"c={c}" for c in concs) + " |", "|---|" + "---|" * len(concs)]
    for label, pts in table.items():
        md.append(f"| {label} | " + " | ".join(
            f"{pts[c]['tok_s_gpu']:.0f}±{pts[c]['tok_s_gpu_std']:.0f}" if c in pts else "" for c in concs) + " |")
    lat = ["| series | " + " | ".join(f"c={c}" for c in concs) + " |", "|---|" + "---|" * len(concs)]
    for label, pts in table.items():
        f = lambda p: (f"{p['ttft_p99_ms']:.0f} / {p['e2e_p99_ms'] / 1000:.1f}s"
                       if p.get("ttft_p99_ms") is not None and p.get("e2e_p99_ms") is not None else "n/a")
        lat.append(f"| {label} | " + " | ".join(f(pts[c]) if c in pts else "" for c in concs) + " |")
    cnt = ["| series | " + " | ".join(f"c={c}" for c in concs) + " |", "|---|" + "---|" * len(concs)]
    for label, pts in table.items():
        cnt.append(f"| {label} | " + " | ".join(f"{pts[c]['n']} / {len(pts[c]['runs'])}" if c in pts else ""
                                                for c in concs) + " |")
    acc = ["| series | " + " | ".join(f"c={c}" for c in concs) + " |", "|---|" + "---|" * len(concs)]
    for label, pts in table.items():
        if label in NOSPEC:
            continue
        acc.append(f"| {label} | " + " | ".join(
            f"{pts[c]['accept_len']:.2f}" if c in pts and pts[c].get("accept_len") else "" for c in concs) + " |")
    notes = ["Rules: no-spec rows with tok/s/user < 0.8 x the fastest pooled row at the same concurrency are "
             "dropped (vLLM slow per-process/per-machine state); rows with tok/s/gpu < 0.7 x (tok/s/user x c) are "
             "flagged as a possible aiperf long tail (kept). Cells with n = 1 rest on a single row."]
    notes += [f"- {x}" for x in problems + dropped + flags] or ["- no rows dropped or flagged"]
    out.with_suffix(".md").write_text(
        "tok/s/gpu (mean ± std over kept rows)\n\n" + "\n".join(md) +
        "\n\nrows kept / machines per point (no-spec pools `baseline` and `baseline_noat`, so rows can exceed "
        "machines)\n\n" + "\n".join(cnt) +
        "\n\nacceptance length (profiling phase, mean over kept rows)\n\n" + "\n".join(acc) +
        "\n\nTTFT p99 (ms) / end-to-end p99 (s), mean over kept rows\n\n" + "\n".join(lat) +
        "\n\n" + "\n".join(notes) + "\n")
    print("\n".join(md))
    print("\n".join(lat))
    print("\n".join(problems + dropped + flags) or "no rows dropped or flagged")


if __name__ == "__main__":
    main()
