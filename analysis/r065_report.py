#!/usr/bin/env python3
"""R-065 analysis (D-027; its rules were registered before any R-065 result): the Pareto figures, the speedup
table, the R-063 -> R-065 delta table, the C-022/C-019 A/B decision table and the quality verdict.

Offline. It reads results/ and report/ and writes only the outputs it is given; it refuses report/fig_final_*,
report/ERRATA.md and anything under results/ or snapshots/. Row validation (attempt binding, profiling
completeness, manifest coverage, dataset, GPU, ...) is final_pareto v3's, imported, not re-implemented.

After R-065 finishes, from the project root (.venv has matplotlib; -I keeps PYTHONPATH and the user site out):
  .venv/bin/python -I -B analysis/r065_report.py pareto
  .venv/bin/python -I -B analysis/r065_report.py speedup -o report/r065_speedup.md
  .venv/bin/python -I -B analysis/r065_report.py delta   -o report/r065_delta.md
  .venv/bin/python -I -B analysis/r065_report.py ab      -o report/r065_ab.md
  .venv/bin/python -I -B analysis/r065_report.py quality -o report/r065_quality.md
  python3 -B tools/verify_r063.py && python3 -B tools/verify_r063.py --self-test   # R-063 outputs unchanged
Exit status: 0 done; 1 missing or invalid input, nothing written (--allow-missing evaluates partial data and
lists every gap); 2 (quality only) a config FAILs D-027's criteria.

pareto   final_pareto v3 on the R-065 runs, into new names, so report/fig_final_v2/v3_* stay as verify_r063 needs:
           .venv/bin/python -I -B analysis/final_pareto.py --dataset MT-Bench --runs R-065a1,R-065a2
               --high R-065h1,R-065h2 -o report/fig_r065_pareto_mtbench.png --caption-extra '<caption>'
           .venv/bin/python -I -B analysis/final_pareto.py --dataset GSM8K --runs R-065b1,R-065b2
               --high R-065h3,R-065h4 -o report/fig_r065_pareto_gsm8k.png --caption-extra '<caption>'
         -> .png/.json/.md and _points.csv each. The caption names the runs, the harness hash from their
         manifests and gmu (from serve_argv); every run's harness and patch hashes must equal
         results/R-065-code/hashes.txt (--code-hashes none skips that). --dry-run prints the commands only.
speedup  D-027's speedups from v3's per-machine paired table (final_pareto build()/paired() on the same runs, so
         the same rows, states, † and ‡): per machine and c, tok/s/gpu ÷ the faster no-spec row, quoted unless
         it carries †, with the e2e p99 and the TTFT p99 ratios (÷ the default no-spec config, as v3's e2e p99
         column; v3 has no TTFT p99 ratio) and every speedup below 1.0 listed. Refuses what final_pareto refuses.
delta    R-063 -> R-065 per (dataset, series, concurrency): tok/s/gpu, tok/s/user, AL, e2e p99 and TTFT p99,
         pooled exactly as the figures pool them (final_pareto build(): mean over the kept rows, no-spec fast
         per-user state filter), both sides and the relative change; then the no-spec configs unfiltered.
         R-063 = the validated (status ok) rows of report/fig_final_v3_pareto_{mtbench,gsm8k}_points.csv,
         R-065 = R-065a*/b* + h* through final_pareto's loader. Refused (unless --allow-missing): what
         final_pareto refuses, a (series, c) on one side only, a different request count, and run pairs
         (R-063a1 <-> R-065a1, ...) whose manifest args differ (config order, concurrencies, dataset, ...).
ab       D-027's A/B: R-065x1,x2 (MT-Bench) and R-065x3,x4 (GSM8K), c = 16..256; ratios within each machine
         (one run = one container = one H100):
           gate = base / ui4   cadence = ui4 / none   c022_total = base / none   mask = base / nofix
         for tok/s/gpu, TTFT p99, e2e p99 and AL. Rule (gate, cadence, c022_total; c = 32..256): "no effect"
         iff on both machines every cell has |tok/s/gpu ratio - 1| <= 2% and TTFT p99 ratio <= 1.10;
         "effect" if any cell violates (direction and cells reported); "undetermined" if none violates but a
         cell is missing. The limits are inclusive (1e-9 tolerance for float ratios). The TTFT limit is
         one-sided as registered; a TTFT p99 ratio below 1/1.10 is noted, not counted. D-027 registers no
         rule for the mask: its AL and tok/s/gpu ratios are reported. Any missing or rejected arm row, or a
         run problem, refuses (unless --allow-missing). A NaN/inf value is n/a (a missing cell), never within.
quality  results/R-065q/quality.json against D-027: |accuracy - ref| <= 1.5 points (3 of 200 questions); the
         verbatim-identical and same-answer rates vs the ref >= those of the ref config's own batch-shape
         repeat (baseline c=8 vs the c=32 ref) minus 5 points. PASS/FAIL per config with the numbers.
         Completeness: quality.json's "problems", n, ref = baseline@c32 and repeat = baseline@c8 (D-027's
         design), non-finite values, the configs in manifest.json, and (when outputs.json is beside it) every
         tag's output count and the identity rates recomputed from the outputs.
NaN/inf: final_pareto v3 keeps a row with a non-finite metric; speedup/delta/ab reject it (a gap, so they refuse
unless --allow-missing, which evaluates without it) and pareto refuses it even with --allow-missing.
"""
import argparse
import json
import math
import os
import re
import shlex
import statistics as st
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(HERE))  # python -I leaves the script's directory off sys.path
import final_pareto as fp  # noqa: E402  (v3: validation, aggregation, paired table)

DATASETS = {  # final_pareto --dataset, its loader key, the D-027 runs, the R-063 points table (PROJECT-relative)
    "mt": {"name": "MT-Bench", "ds": "mtbench", "runs": "R-065a1,R-065a2", "high": "R-065h1,R-065h2",
           "ab": "R-065x1,R-065x2", "r063_points": "report/fig_final_v3_pareto_mtbench_points.csv"},
    "gsm": {"name": "GSM8K", "ds": "gsm8k", "runs": "R-065b1,R-065b2", "high": "R-065h3,R-065h4",
            "ab": "R-065x3,R-065x4", "r063_points": "report/fig_final_v3_pareto_gsm8k_points.csv"},
}
CODE_HASHES = "results/R-065-code/hashes.txt"  # relative to --root: the provenance copy of R-065's code
EPS = 1e-9  # the registered limits are inclusive: 10200/10000 must count as 2%, not as 2.0000000000000018%
METRICS = (  # (key as in final_pareto build(), label, markdown format, display scale); e2e p99 is ms in JSON
    ("tok_s_gpu", "tok/s/gpu", "{:.0f}", 1), ("tok_s_user", "tok/s/user", "{:.1f}", 1),
    ("accept_len", "AL", "{:.3f}", 1), ("e2e_p99_ms", "e2e p99 (s)", "{:.2f}", 1e-3),
    ("ttft_p99_ms", "TTFT p99 (ms)", "{:.0f}", 1))
ROW_FIELD = {"tok_s_gpu": "output_token_throughput", "tok_s_user": "output_token_throughput_per_user",
             "e2e_p99_ms": "request_latency_p99", "ttft_p99_ms": "time_to_first_token_p99"}


# --------------------------------------------------------------------------------------------- common

def die(msg):
    sys.exit(f"r065_report: {msg}")


def warn(msg):
    print(f"r065_report: WARNING {msg}", file=sys.stderr)


def refuse(what, gaps):
    """Exit 1 listing every gap; nothing has been written."""
    die(f"refusing to write {what}: {len(gaps)} gap(s) (--allow-missing evaluates anyway and lists them)\n"
        + "\n".join(f"  {g}" for g in gaps))


def run_list(s):
    return [x for x in (s or "").split(",") if x]


def shown(p):  # for display: abspath, not resolve, so .venv/bin/python stays itself, not its symlink target
    p = Path(os.path.abspath(p))
    return str(p.relative_to(PROJECT)) if p.is_relative_to(PROJECT) else str(p)


def guard(path):
    """The path, resolved, unless it is a delivered R-063 file or measured data."""
    p = Path(path).resolve()
    for sub in ("results", "snapshots"):
        if p.is_relative_to(PROJECT / sub):
            die(f"refusing to write {p}: {sub}/ holds measured data or the frozen R-063 copy")
    if p.parent == PROJECT / "report" and (p.name.startswith("fig_final_") or p.name == "ERRATA.md"):
        die(f"refusing to write {p}: report/fig_final_* and report/ERRATA.md are the delivered R-063 files")
    return p


def write_outputs(out, md, data):
    md_path, js_path = guard(Path(out).with_suffix(".md")), guard(Path(out).with_suffix(".json"))
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(md)
    js_path.write_text(json.dumps(data, indent=1) + "\n")
    print(f"wrote {md_path} and {js_path.name}")


def load(runs, ds, root):
    """Points-table records of runs through final_pareto v3's loader, typed exactly as final_pareto main draws
    them (to_csv -> from_csv), plus a "problem" record for a run without sweep.jsonl."""
    recs, here = [], os.getcwd()
    os.chdir(root)  # final_pareto reads ./results
    try:
        for run in runs:
            if (Path("results") / run / "sweep.jsonl").is_file():
                recs += fp.load_run(run, ds)
            else:
                recs.append({"run": run, "status": "problem",
                             "reason": f"no results/{run}/sweep.jsonl under {root} (not run or not downloaded)"})
    finally:
        os.chdir(here)
    return reject_nonfinite(fp.from_csv(fp.to_csv(recs)))


def excluded(recs):
    """Rows final_pareto's validation excluded, and coordinates a manifest lists without a row."""
    return [f"{x['run']} {x['config']} c={x['concurrency']} ({x['status']}): {x['reason']}"
            for x in recs if x["status"] in ("rejected", "missing")]


def finite(v):
    """v if it is a finite number, else None. A NaN must count as missing, never as within a limit: every
    comparison with NaN is False, so abs(nan - 1) > 0.02 would let it pass."""
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None


NUMERIC = [k for k, t in fp.FIELDS.items() if t is float]
NONFINITE = "non-finite metric"


def reject_nonfinite(recs):
    """final_pareto v3 keeps a row with a NaN/inf metric (NaN is truthy; the harness's json.dumps writes one,
    e.g. np.mean([])): build() then averages it into a point, and a NaN tok/s/user in a no-spec row makes its
    0.8 x fastest filter keep nothing (max() of an empty list). Such a row is rejected here, before build()."""
    for x in recs:
        bad = [f"{k} = {x[k]!r}" for k in NUMERIC if isinstance(x.get(k), float) and not math.isfinite(x[k])]
        if x["status"] == "ok" and bad:
            x.update(status="rejected", reason=f"{NONFINITE}: {', '.join(bad)}")
    return recs


def nonfinite(recs, keep=lambda x: True):
    """The rows reject_nonfinite() rejected, as gaps (keep: which rows count)."""
    return [f"{x['run']} {x['config']} c={x['concurrency']}: {x['reason']}" for x in recs
            if x["status"] == "rejected" and str(x.get("reason")).startswith(NONFINITE) and keep(x)]


def row_value(x, key):
    """One row's metric as final_pareto build() averages it (AL: the profiling phase's where recorded)."""
    if key == "accept_len":
        return (x.get("accept_len_profiling") or x["accept_len"]) if x.get("accept_len") else None
    return x.get(ROW_FIELD[key])


def fmt(v, spec="{:.3f}", scale=1):
    return "n/a" if v is None else spec.format(v * scale)


def pct(r):
    return "n/a" if r is None else f"{r:+.1%}"


# --------------------------------------------------------------------------------------------- pareto

def manifest_code(run, root):
    """Code version of one run as its manifest records it: harness and patch hashes; gmu from serve_argv."""
    m = fp._json(Path(root) / "results" / run / "manifest.json")
    if not isinstance(m, dict):
        return {"run": run, "problem": str(m or "no manifest.json")}
    if "serve_argv" not in m:
        gmu = {"not recorded (no serve_argv in the manifest)"}
    else:
        gmu = set()
        for cfg, argv in (m["serve_argv"] or {}).items():
            if not argv:
                gmu.add(f"unknown ({cfg}: no argv)")
                continue
            vals = [argv[i + 1] for i, x in enumerate(argv[:-1]) if x == "--gpu-memory-utilization"]
            vals += [x.split("=", 1)[1] for x in argv if x.startswith("--gpu-memory-utilization=")]
            gmu.update(vals or ["default"])
    return {"run": run, "harness": (m.get("harness_sha256") or {}).get("modal_app.py"),
            "patches": m.get("patches_sha256") or {}, "gmu": sorted(gmu or {"unknown"}), "time": m.get("time")}


def read_hashes(path):
    """results/R-065-code/hashes.txt: a 'modal_app <sha256[:16]>' line and one '<patch>.py <sha256[:16]>' each."""
    out = {}
    for i, line in enumerate(Path(path).read_text().splitlines(), 1):
        if line.strip():
            parts = line.split()
            if len(parts) != 2:
                die(f"{path} line {i}: expected '<file> <sha256[:16]>', got {line!r}")
            out[parts[0]] = parts[1]
    harness = out.pop("modal_app", None) or out.pop("modal_app.py", None)
    if harness is None:
        die(f"{path} has no modal_app line")
    return harness, out


def code_mismatch(info, harness, patches):
    probs = [f"modal_app.py {info['harness']} != {harness}"] if info["harness"] != harness else []
    return probs + [f"{f} {info['patches'].get(f)} != {patches.get(f)}"
                    for f in sorted(set(info["patches"]) | set(patches)) if info["patches"].get(f) != patches.get(f)]


def caption(runs, high, infos, code_note):
    got = [infos[r] for r in runs + high if r in infos and "problem" not in infos[r]]
    if not got:
        return None
    hs = " / ".join(sorted({i["harness"] or "not recorded" for i in got}))
    gm = sorted({g for i in got for g in i["gmu"]})
    gtxt = "vLLM default (no flag in serve_argv)" if gm == ["default"] else " / ".join(gm) or "unknown"
    return (f"runs {','.join(runs)} + {','.join(high)} (max_num_seqs 512); harness modal_app.py {hs}{code_note}; "
            f"gpu_memory_utilization: {gtxt}")


def cmd_pareto(a):
    root, gaps, jobs, absent = Path(a.root), [], [], set()
    for key in a.datasets:
        d = DATASETS[key]
        runs, high = run_list(getattr(a, f"{key}_runs")), run_list(getattr(a, f"{key}_high"))
        gone = [r for r in runs + high if not (root / "results" / r / "sweep.jsonl").is_file()]
        gaps += [f"{d['name']}: no results/{r}/sweep.jsonl under {root}" for r in gone]
        absent.update(gone)
        if not a.dry_run:  # a dry run prints the commands as given, also before the runs exist
            runs, high = [r for r in runs if r not in absent], [r for r in high if r not in absent]
        out = Path(a.out_dir or PROJECT / "report") / f"{a.stem}_{d['ds']}.png"
        for p in (out, out.with_suffix(".json"), out.with_suffix(".md"), out.with_name(out.stem + "_points.csv")):
            guard(p)  # every output of every dataset, before anything runs
        jobs.append((d, runs, high, out))
    infos = {r: manifest_code(r, root) for _, runs, high, _ in jobs for r in runs + high if r not in absent}
    gaps += [f"{r}: {i['problem']}" for r, i in infos.items() if "problem" in i]
    # final_pareto v3 keeps a NaN/inf row (see reject_nonfinite) and would draw it, or crash in its filter: not
    # a gap --allow-missing could draw past, so this refuses in any case
    bad = [f"{d['name']}: {g}" for d, runs, high, _ in jobs
           for g in nonfinite(load([r for r in runs + high if r not in absent], d["ds"], root))]
    if bad and not a.dry_run:
        die("refusing to draw: final_pareto v3 keeps these rows and would average or filter with a NaN/inf "
            "(even with --allow-missing):\n" + "\n".join(f"  {g}" for g in bad))
    gaps += bad
    code_note, mixed = "", []
    if a.code_hashes != "none":
        hpath = Path(a.code_hashes) if a.code_hashes else root / CODE_HASHES
        if not hpath.is_file():
            die(f"no {hpath} to check the runs' code against (--code-hashes none skips the check)")
        harness, patches = read_hashes(hpath)
        mixed = [f"{r}: {p}" for r, i in infos.items() if "problem" not in i for p in code_mismatch(i, harness, patches)]
        code_note = (f", patches = {shown(hpath)}" if not mixed else f" (NOT all equal to {shown(hpath)})")
    for r, i in infos.items():
        if "problem" not in i:
            print(f"{r}: harness {i['harness']}, {len(i['patches'])} patch hashes, gmu {', '.join(i['gmu'])}, "
                  f"manifest time {i['time']}")
    if a.dry_run:
        for g in gaps + mixed:
            warn(g)
    else:
        if mixed and not a.allow_code_mismatch:
            die(f"the runs' code differs from {shown(hpath)} (--allow-code-mismatch draws anyway):\n"
                + "\n".join(f"  {m}" for m in mixed))
        if gaps and not a.allow_missing:
            refuse("the Pareto figures", gaps)
        for g in gaps:
            warn(g)
    rc = 0
    for d, runs, high, out in jobs:
        if not runs + high:
            warn(f"{d['name']}: no run left to draw")
            rc = 1
            continue
        cap = None if a.no_caption else caption(runs, high, infos, code_note)
        if cap is None and not a.no_caption:
            if not a.dry_run:
                die(f"{d['name']}: no readable manifest among {runs + high}, so no caption (--no-caption draws "
                    "without one)")
            print(f"({d['name']}: --caption-extra is computed from the runs' manifests once they exist)")
        cmd = [sys.executable, "-I", "-B", str(HERE / "final_pareto.py"), "--dataset", d["name"],
               "--runs", ",".join(runs), "--high", ",".join(high), "-o", str(out.resolve())]
        cmd += (["--caption-extra", cap] if cap else []) + (["--allow-missing"] if a.allow_missing else [])
        print(("" if root.resolve() == PROJECT else f"(cwd {root.resolve()}) ") + "$ "
              + shlex.join(shown(x) if x.startswith("/") else x for x in cmd), flush=True)
        if a.dry_run:
            continue
        p = subprocess.run(cmd, cwd=root, text=True, capture_output=True)
        sys.stdout.write(p.stdout)
        sys.stderr.write(p.stderr)
        rc = max(rc, p.returncode)
    return rc


# --------------------------------------------------------------------------------------------- speedup

def mark(p, which):  # final_pareto markdown(): † = this denominator's slow state inflates the ratio, ‡ = conservative
    return "" if p[f"{which}_state"] != "slow" else "†" if p[f"{which}_inflates"] else "‡"


def speedup_dataset(key, runs, root):
    """D-027's speedups: final_pareto v3's per-machine paired table, recomputed by its own build()/paired() on the
    rows the figure draws (same validation, states, † and ‡), plus the TTFT p99 ratio v3 does not tabulate."""
    d = DATASETS[key]
    recs = load(runs, d["ds"], root)
    res = fp.build(recs)
    by = {(x["run"], x["config"], x["concurrency"]): x for x in recs if x["status"] == "ok"}
    gaps = list(res["problems"]) + [f"no valid row for {m['series']!r} c={m['concurrency']}" for m in res["missing"]]
    gaps += nonfinite(recs)
    cells = []
    for p in res["paired"]:
        run, c = p["run"], p["concurrency"]

        def lat(cfg, k):
            return finite(by[(run, cfg, c)].get(k)) if cfg and (run, cfg, c) in by else None
        for label, s in p["spec"].items():
            fm = mark(p, "faster")
            quoted = None if fm == "†" else finite(s["x_faster"])
            xf = finite(s["x_faster"])
            cell = {"run": run, "concurrency": c, "series": label, "config": s["config"],
                    "nospec_series": p["nospec_series"], "default": p["default"], "default_state": p["default_state"],
                    "faster": p["faster"], "faster_state": p["faster_state"],
                    "x_default": s["x_default"], "x_default_mark": mark(p, "default"),
                    "x_faster": s["x_faster"], "x_faster_mark": fm, "quoted": quoted,
                    # a † ratio overstates the speedup (its slow denominator has too little tok/s/gpu), so one
                    # below 1.0 is below no-spec all the more
                    "below_nospec": (quoted is not None and quoted < 1.0) or (fm == "†" and xf is not None and xf < 1.0)}
            for k, name in (("request_latency_p99", "e2e_p99"), ("time_to_first_token_p99", "ttft_p99")):
                for which in ("default", "faster"):
                    cell[f"{name}_x_{which}"] = finite(fp._ratio(lat(s["config"], k), lat(p[which], k)))
            cells.append(cell)
    return {"dataset": d["name"], "runs": runs, "cells": cells, "excluded": excluded(recs), "gaps": gaps,
            "below_nospec": [x for x in cells if x["below_nospec"]],
            "not_quotable": [x for x in cells if x["quoted"] is None]}


def md_speedup(res):
    out = ["# Speedups (D-027): v3 per-machine paired table + TTFT p99", "",
           "Machine = run; every ratio is within one machine at one concurrency. speedup = tok/s/gpu ÷ the faster "
           "of the machine's no-spec rows (the smaller of v3's two ratios), quoted unless that denominator carries "
           "† (slow per-user state that inflates the ratio; ‡ = slow but conservative). e2e p99 × and TTFT p99 × = "
           "the speculative row's p99 ÷ the default no-spec config's, as v3's e2e p99 column (> 1 = slower). "
           "Below 1.0 is written as such (D-027: 在 X 低于不投机).", ""]
    for r in res["datasets"].values():
        out += [f"## {r['dataset']}: {', '.join(r['runs'])}", ""]
        groups = list(dict.fromkeys((x["nospec_series"], x["series"]) for x in r["cells"]))
        for base, label in groups:
            xs = [x for x in r["cells"] if (x["nospec_series"], x["series"]) == (base, label)]
            runs = list(dict.fromkeys(x["run"] for x in xs))
            out += [f"### {label} vs {base}", "",
                    "| c | " + " | ".join(f"{run} speedup | e2e p99 × | TTFT p99 ×" for run in runs) + " |",
                    "|---|" + "---|" * (3 * len(runs))]
            for c in sorted({x["concurrency"] for x in xs}):
                row = []
                for run in runs:
                    x = next((y for y in xs if y["run"] == run and y["concurrency"] == c), None)
                    if x is None:
                        row += ["", "", ""]
                        continue
                    if x["quoted"] is not None:
                        sp = f"{x['quoted']:.3f}{x['x_faster_mark']}" + (
                            f" (÷ `{x['faster']}`)" if x["faster"] != x["default"] else "")
                    else:
                        sp = f"n/a ({fmt(x['x_faster'])}{x['x_faster_mark']})"
                    if x["below_nospec"]:
                        sp = f"**{sp} below no-spec**"
                    row += [sp, fmt(x["e2e_p99_x_default"], "{:.2f}"), fmt(x["ttft_p99_x_default"], "{:.2f}")]
                out.append(f"| {c} | " + " | ".join(row) + " |")
            out.append("")
        out += ["### below no-spec, not quotable, excluded rows, gaps", ""]
        out += [f"- below no-spec: {x['run']} c={x['concurrency']} {x['series']}: "
                + (f"{x['quoted']:.3f}" if x["quoted"] is not None else f"{fmt(x['x_faster'])}† (an upper bound)")
                for x in r["below_nospec"]] or ["- below no-spec: none"]
        out += [f"- not quotable: {x['run']} c={x['concurrency']} {x['series']}: ÷ faster {fmt(x['x_faster'])}"
                f"{x['x_faster_mark']} (state {x['faster_state']})" for x in r["not_quotable"]]
        out += [f"- excluded: {x}" for x in r["excluded"]] or ["- excluded: none"]
        out += [f"- GAP (written with --allow-missing): {g}" for g in r["gaps"]] or ["- gaps: none"]
        out.append("")
    return "\n".join(out)


def cmd_speedup(a):
    res, gaps = {}, []
    for key in a.datasets:
        d = DATASETS[key]
        res[key] = speedup_dataset(key, run_list(getattr(a, f"{key}_runs")) + run_list(getattr(a, f"{key}_high")),
                                   Path(a.root))
        gaps += [f"{d['name']}: {g}" for g in res[key]["gaps"]]
    if gaps and not a.allow_missing:
        refuse(f"{a.out}", gaps)
    for g in gaps:
        warn(g)
    for r in res.values():
        for x in r["below_nospec"]:
            print(f"{r['dataset']}: below no-spec at {x['run']} c={x['concurrency']} {x['series']}: "
                  f"{fmt(x['quoted'] if x['quoted'] is not None else x['x_faster'])}{x['x_faster_mark']}")
    out = {"tool": "analysis/r065_report.py speedup",
           "rule": "D-027: quote tok/s/gpu ÷ the faster no-spec row of the same machine and concurrency unless it "
                   "carries †; report the e2e p99 and TTFT p99 ratios (÷ the default no-spec config, as v3); a "
                   "speedup below 1.0 is reported as below no-spec", "datasets": res}
    write_outputs(a.out, md_speedup(out), out)
    return 0


# --------------------------------------------------------------------------------------------- delta

def load_points(path, ds):
    path = Path(path)
    if not path.is_file():
        die(f"no points table {path}")
    recs = reject_nonfinite(fp.from_csv(path.read_text()))  # from_csv exits on wrong columns
    if other := sorted({x["dataset"] for x in recs if x["status"] == "ok"} - {f"spec_al_{ds}"}):
        die(f"{path} holds {other} rows, not spec_al_{ds}")
    return recs


def point(pt):
    return None if pt is None else {**{k: pt.get(k) for k, *_ in METRICS},
                                    "tok_s_gpu_std": pt["tok_s_gpu_std"], "n": pt["n"], "runs": pt["runs"]}


def rel(new, old, key):
    return (finite(new[key] / old[key] - 1) if new and old and finite(new.get(key)) is not None
            and finite(old.get(key)) else None)


def nospec_configs(recs, res):
    """Each no-spec config unfiltered: means over all its validated rows; slow = rows the drawn series drops."""
    slow = Counter((x["config"], x["concurrency"]) for x in res["nospec_filter"]["dropped"])
    by = defaultdict(list)
    for x in recs:
        if x["status"] == "ok" and fp.SERIES_OF.get(x["config"]) in fp.NOSPEC:
            by[(x["config"], x["concurrency"])].append(x)
    return {k: {**{m: (st.mean(v) if (v := [row_value(x, m) for x in rs if row_value(x, m) is not None]) else None)
                   for m, *_ in METRICS}, "n": len(rs), "slow": slow[k], "runs": sorted({x["run"] for x in rs})}
            for k, rs in by.items()}


def manifest_args(path):
    m = fp._json(path)
    return m.get("args") if isinstance(m, dict) else None


def run_pairs(old_recs, new_runs, root):
    """R-063 runs (in the points table's order) paired position-wise with the R-065 runs, manifest args compared."""
    old_runs = list(dict.fromkeys(x["run"] for x in old_recs if x.get("run")))
    if len(old_runs) != len(new_runs):
        return [], [f"cannot pair the runs position-wise: R-063 {old_runs} vs R-065 {new_runs}"]
    pairs, gaps = [], []
    for o, n in zip(old_runs, new_runs):
        ao = manifest_args(PROJECT / "results" / o / "manifest.json")
        an = manifest_args(Path(root) / "results" / n / "manifest.json")
        if ao is None or an is None:
            pairs.append({"old": o, "new": n, "same_args": None,
                          "note": "manifest args not compared: " + ", ".join(r for r, x in ((o, ao), (n, an)) if x is None)
                          + " has none"})
            continue
        diff = {k: [ao.get(k), an.get(k)] for k in sorted(set(ao) | set(an)) if ao.get(k) != an.get(k)}
        pairs.append({"old": o, "new": n, "same_args": not diff, "differences": diff})
        gaps += [f"{o} vs {n}: manifest args differ in {k}: {v[0]!r} vs {v[1]!r}" for k, v in diff.items()]
    return pairs, gaps


def delta_dataset(key, old_path, new_runs, root):
    d = DATASETS[key]
    old, new = load_points(old_path, d["ds"]), load(new_runs, d["ds"], root)
    ro, rn = fp.build(old), fp.build(new)
    gaps = [f"R-065 side: {p}" for p in rn["problems"]]
    gaps += [f"{side} side: {g}" for side, recs in (("R-063", old), ("R-065", new)) for g in nonfinite(recs)]
    missing = {(m["series"], m["concurrency"]) for m in rn["missing"]}
    gaps += [f"R-065 side: no valid row for {s!r} c={c}" for s, c in sorted(missing)]
    series = []
    for label, *_ in fp.SERIES:
        po, pn = ro["table"].get(label, {}), rn["table"].get(label, {})
        for c in sorted(set(po) | set(pn)):
            a, b = point(po.get(c)), point(pn.get(c))
            if (a is None or b is None) and (label, c) not in missing:
                gaps.append(f"{label!r} c={c} only on the {'R-063' if b is None else 'R-065'} side")
            series.append({"series": label, "concurrency": c, "old": a, "new": b,
                           "rel": {k: rel(b, a, k) for k, *_ in METRICS}})
    co, cn = nospec_configs(old, ro), nospec_configs(new, rn)
    configs = [{"config": cfg, "concurrency": c, "old": co.get((cfg, c)), "new": cn.get((cfg, c)),
                "rel": {k: rel(cn.get((cfg, c)), co.get((cfg, c)), k) for k, *_ in METRICS}}
               for cfg, c in sorted(set(co) | set(cn), key=lambda k: ([c for _, cs, _, _ in fp.SERIES for c in cs]
                                                                       .index(k[0]), k[1]))]
    req = [defaultdict(set), defaultdict(set)]
    for side, recs in zip(req, (old, new)):
        for x in recs:
            if x["status"] == "ok":
                side[(x["config"], x["concurrency"])].add(x["requests"])
    mismatch = [f"{cfg} c={c}: requests R-063 {sorted(req[0][k])} vs R-065 {sorted(req[1][k])}"
                for k in sorted(set(req[0]) & set(req[1])) if req[0][k] != req[1][k] for cfg, c in [k]]
    pairs, pair_gaps = run_pairs(old, new_runs, root)
    code = {r: {k: v for k, v in manifest_code(r, root).items() if k != "patches"} for r in new_runs}
    return {"dataset": d["name"], "r063_points": shown(old_path), "r065_runs": new_runs, "r065_code": code,
            "series": series,
            "nospec_configs": configs, "run_pairs": pairs, "requests_mismatch": mismatch,
            "excluded": {"R-063": excluded(old), "R-065": excluded(new)},
            "flags": {"R-063": ro["flags"], "R-065": rn["flags"]},
            "gaps": gaps + mismatch + pair_gaps}


def delta_cells(x):
    a, b = x["old"] or {}, x["new"] or {}
    return [f"{fmt(a.get(k), f, s)} → {fmt(b.get(k), f, s)} ({pct(x['rel'][k])})"
            if a.get(k) is not None or b.get(k) is not None else "n/a" for k, _, f, s in METRICS]


def md_delta(res):
    head = ("| {0} | c | n R-063 → R-065 | " + " | ".join(lab for _, lab, *_ in METRICS) + " |\n|---|---|---|"
            + "---|" * len(METRICS))
    out = ["# R-063 → R-065 (D-027)", "",
           "Each cell: R-063 → R-065 (relative change). Means over the rows final_pareto v3 keeps, pooled over "
           "machines exactly as the Pareto figures pool them (no-spec series: " + fp.FILTER_NOTE + "). AL is "
           "the profiling phase's. A cell with n = 1 rests on one machine. R-063 ran the frozen copy with "
           "gmu 0.90 (report/ERRATA.md); the R-065 side's code and gmu are listed as its manifests record them.",
           ""]
    for key, r in res["datasets"].items():
        code = "; ".join(f"{run} " + (f"harness {i['harness']}, gmu {', '.join(i['gmu'])}" if "problem" not in i
                                      else i["problem"]) for run, i in r["r065_code"].items())
        out += [f"## {r['dataset']}", "", f"R-063: validated rows of `{r['r063_points']}`. R-065: "
                f"{', '.join(r['r065_runs'])} ({code}).", "", "### series, as drawn", "", head.format("series")]
        for x in r["series"]:
            a, b = x["old"] or {}, x["new"] or {}
            out.append(f"| {x['series']} | {x['concurrency']} | {a.get('n', 0)} → {b.get('n', 0)} | "
                       + " | ".join(delta_cells(x)) + " |")
        out += ["", "### no-spec configs, unfiltered (all validated rows; slow = rows the drawn series drops)", "",
                head.format("config").replace("n R-063 → R-065", "n (slow) R-063 → R-065")]
        for x in r["nospec_configs"]:
            a, b = x["old"] or {}, x["new"] or {}
            cells = delta_cells(x)
            out.append(f"| `{x['config']}` | {x['concurrency']} | {a.get('n', 0)} ({a.get('slow', 0)}) → "
                       f"{b.get('n', 0)} ({b.get('slow', 0)}) | " + " | ".join(cells) + " |")
        out += ["", "### run pairs (manifest args: config order, concurrencies, dataset, osl, min_requests)", ""]
        out += [f"- {p['old']} ↔ {p['new']}: " + ("same args" if p["same_args"] else p.get("note") or
                "**differ**: " + "; ".join(f"{k} {v[0]!r} vs {v[1]!r}" for k, v in p["differences"].items()))
                for p in r["run_pairs"]] or ["- (not paired)"]
        out += ["", "### rows excluded by validation, flags, gaps", ""]
        for side in ("R-063", "R-065"):
            out += [f"- {side} excluded: {x}" for x in r["excluded"][side]] or [f"- {side} excluded: none"]
            out += [f"- {side} {x}" for x in r["flags"][side]]
        out += [f"- GAP (written with --allow-missing): {g}" for g in r["gaps"]] or ["- gaps: none"]
        out.append("")
    return "\n".join(out)


def cmd_delta(a):
    res, gaps = {}, []
    for key in a.datasets:
        old = Path(getattr(a, f"{key}_old_points") or PROJECT / DATASETS[key]["r063_points"])
        new = run_list(getattr(a, f"{key}_new") or f"{DATASETS[key]['runs']},{DATASETS[key]['high']}")
        res[key] = delta_dataset(key, old, new, Path(a.root))
        gaps += [f"{res[key]['dataset']}: {g}" for g in res[key]["gaps"]]
        for x in res[key]["excluded"]["R-065"]:
            warn(f"{res[key]['dataset']} R-065 excluded: {x}")
    if gaps and not a.allow_missing:
        refuse(f"{a.out}", gaps)
    for g in gaps:
        warn(g)
    out = {"tool": "analysis/r065_report.py delta", "rule": "relative change = R-065 / R-063 - 1 of the pooled "
           "means final_pareto v3 build() draws", "datasets": res}
    write_outputs(a.out, md_delta(out), out)
    return 0


# --------------------------------------------------------------------------------------------- ab

ARMS = (  # (arm, config, what differs); infra/modal_app.py _check_tables asserts the one-variable relations
    ("base", "dflash_k8_rc1_pb4g8sw_cg2304", "prefill interval 4 + running-request gate M=32 (C-022)"),
    ("ui4", "dflash_k8_rc1_ui4g8sw_cg2304", "upstream --prefill-schedule-interval 4 only"),
    ("none", "dflash_k8_rc1_g8sw_cg2304", "no prefill cadence"),
    ("nofix", "dflash_k8_rc1_pb4g8sw_nofix_cg2304", "base with the C-019 mask off (DFLASH_CAUSAL_FIX=0)"))
COMPARISONS = (  # (name, numerator arm, denominator arm, D-027's rule applies, what the ratio isolates)
    ("gate", "base", "ui4", True, "C-022's running-request gate"),
    ("cadence", "ui4", "none", True, "upstream's prefill interval 4"),
    ("c022_total", "base", "none", True, "C-022 in total (interval + gate)"),
    ("mask", "base", "nofix", False, "the C-019 causal mask at c > 1 (D-027: report AL and tok/s/gpu; no rule)"))
AB_CONCS, RULE_CONCS = (16, 32, 64, 128, 256), (32, 64, 128, 256)
TPS_TOL, TTFT_MAX = 0.02, 1.10
AB_METRICS = (("tok_s_gpu", "tok/s/gpu"), ("ttft_p99_ms", "TTFT p99"), ("e2e_p99_ms", "e2e p99"), ("accept_len", "AL"))
CFG_ARM = {cfg: arm for arm, cfg, _ in ARMS}


def decide(name, cells, runs):
    """D-027 on one comparison: violations, missing cells, notes, verdict."""
    viol, missing, notes = [], [], []
    if len(runs) < 2:
        missing.append(f"D-027 needs both machines, {len(runs)} run given")
    for cell in cells:
        c = cell["concurrency"]
        if c not in RULE_CONCS:
            continue
        g, t = cell["ratios"][name]["tok_s_gpu"], cell["ratios"][name]["ttft_p99_ms"]
        at = {"run": cell["run"], "concurrency": c}
        if g is not None and abs(g - 1) > TPS_TOL + EPS:
            viol.append({**at, "metric": "tok/s/gpu", "direction": "higher" if g > 1 else "lower", "ratio": g})
        if t is not None and t > TTFT_MAX + EPS:
            viol.append({**at, "metric": "TTFT p99", "direction": "higher", "ratio": t})
        elif t is not None and t < 1 / TTFT_MAX - EPS:
            notes.append(f"{cell['run']} c={c}: TTFT p99 ratio {t:.3f} < 1/{TTFT_MAX}: lower TTFT, which the "
                         "one-sided registered limit does not count")
        if g is None or t is None:
            missing.append(f"{cell['run']} c={c} (" + ", ".join(k for k, v in (("tok/s/gpu", g), ("TTFT p99", t))
                                                              if v is None) + " ratio n/a)")
    verdict = "effect" if viol else "undetermined" if missing else "no effect"
    direction = {}
    for metric in ("tok/s/gpu", "TTFT p99"):
        dirs = sorted({v["direction"] for v in viol if v["metric"] == metric})
        direction[metric] = None if not dirs else dirs[0] if len(dirs) == 1 else "mixed"
    machines = sorted({v["run"] for v in viol})
    return {"verdict": verdict + (" (incomplete)" if viol and missing else ""), "direction": direction,
            "machines_with_violations": machines, "violations": viol, "missing": missing, "notes": notes,
            "summary": summarize(viol, missing, runs)}


def show_ratio(v):  # enough digits that a violation never reads as the limit (+2.01%, not +2.0%)
    return f"{v['ratio'] - 1:+.2%}" if v["metric"] == "tok/s/gpu" else f"×{v['ratio']:.4f}"


def summarize(viol, missing, runs):
    parts = []
    for metric in ("tok/s/gpu", "TTFT p99"):
        vs = [v for v in viol if v["metric"] == metric]
        if not vs:
            continue
        machines = sorted({v["run"] for v in vs})
        on = ("both machines" if len(machines) >= 2 and len(machines) == len(runs)
              else f"{len(machines)} of {len(runs)} machines ({', '.join(machines)})")
        by_dir = {d: ", ".join(f"{v['run']} c={v['concurrency']} {show_ratio(v)}" for v in vs if v["direction"] == d)
                  for d in sorted({v["direction"] for v in vs})}
        if len(by_dir) == 1:
            parts.append(f"{metric} {next(iter(by_dir))} on {on}: {next(iter(by_dir.values()))}")
        else:
            parts.append(f"{metric} mixed on {on}: " + "; ".join(f"{d} in {cells}" for d, cells in by_dir.items()))
    if missing:
        parts.append(f"missing: {', '.join(missing)}")
    return "; ".join(parts) or "every cell within the limits"


def describe(name, cells, runs):
    """For a comparison without a registered rule: per machine, the range of each ratio over c = 32..256."""
    out = {}
    for run in runs:
        rs = [cell["ratios"][name] for cell in cells if cell["run"] == run and cell["concurrency"] in RULE_CONCS]
        out[run] = {k: ([min(v), max(v)] if (v := [r[k] for r in rs if r[k] is not None]) else None)
                    for k, _ in AB_METRICS}
    return out


def ab_dataset(key, runs, root):
    d = DATASETS[key]
    recs = load(runs, d["ds"], root)
    ok = {(x["run"], x["config"], x["concurrency"]): x for x in recs if x["status"] == "ok"}
    why = defaultdict(list)
    for x in recs:
        if x["status"] in ("rejected", "missing", "problem"):
            why[(x["run"], x["config"], x["concurrency"])].append(f"{x['status']}: {x['reason']}")
    cells, gaps = [], [f"{x['run']}: {x['reason']}" for x in recs if x["status"] == "problem"]
    for run in runs:
        for c in AB_CONCS:
            arms = {}
            for arm, cfg, _ in ARMS:
                if (x := ok.get((run, cfg, c))) is not None:  # a NaN/inf value is n/a: missing, not "within"
                    arms[arm] = {"status": "ok", "config": cfg, **{k: finite(row_value(x, k)) for k, _ in AB_METRICS}}
                    continue
                # the coordinate's own rows, then a whole-config failure (c None), then a run problem
                why_ = why[(run, cfg, c)] + why[(run, cfg, None)] + why[(run, None, None)]
                arms[arm] = {"status": "; ".join(why_) or "neither in the run's manifest nor in its sweep.jsonl",
                             "config": cfg}
                gaps.append(f"{run} {arm} ({cfg}) c={c}: {arms[arm]['status']}")
            cells.append({"run": run, "concurrency": c, "arms": arms,
                          "ratios": {name: {k: finite(fp._ratio(arms[num].get(k), arms[den].get(k)))
                                            for k, _ in AB_METRICS}
                                     for name, num, den, _, _ in COMPARISONS}})
    if len(runs) < 2:
        gaps.append(f"D-027 compares 2 machines per dataset, {len(runs)} run given")
    # (a design row with a NaN/inf metric was rejected by load(), so its arm is missing above, with the reason)
    extra = sorted({f"{x['run']} {x['config']} c={x['concurrency']}" for x in recs if x.get("config")
                    and (x["config"] not in CFG_ARM or x["concurrency"] not in AB_CONCS + (None,))})
    comps = {name: {"numerator": num, "denominator": den, "isolates": what,
                    **(decide(name, cells, runs) if rule else {"verdict": "reported (no registered rule)",
                                                               "ranges_c32_256": describe(name, cells, runs)})}
             for name, num, den, rule, what in COMPARISONS}
    return {"dataset": d["name"], "runs": runs, "cells": cells, "comparisons": comps,
            "excluded": excluded(recs), "not_in_design": extra, "flags": fp.build(recs)["flags"], "gaps": gaps}


def md_ab(res):
    out = ["# C-022 / C-019 A/B (D-027)", "",
           "Machine = run (one container, one H100); every ratio is computed within one machine. Arms:", ""]
    out += [f"- {arm} = `{cfg}`: {what}" for arm, cfg, what in ARMS]
    out += ["", f"Rule (registered in D-027 before the results; gate, cadence, c022_total; c = "
            f"{RULE_CONCS[0]}..{RULE_CONCS[-1]}): **no effect** iff on both machines every cell has |tok/s/gpu "
            f"ratio − 1| ≤ {TPS_TOL:.0%} and TTFT p99 ratio ≤ {TTFT_MAX:.2f}; **effect** if any cell violates; "
            "**undetermined** if none violates but a cell is missing. The TTFT limit is one-sided as registered. "
            "mask: no registered rule, AL and tok/s/gpu reported. c=16 is shown, outside the rule.", ""]
    for key, r in res["datasets"].items():
        out += [f"## {r['dataset']}: {', '.join(r['runs'])}", "", "| comparison | ratio | isolates | verdict | detail |",
                "|---|---|---|---|---|"]
        for name, cmp_ in r["comparisons"].items():
            detail = cmp_.get("summary") or "; ".join(
                f"{run}: " + ", ".join(f"{lab} {fmt(v[0])}–{fmt(v[1])}" for k, lab in AB_METRICS
                                       if k in ("tok_s_gpu", "accept_len") and (v := rg[k]))
                for run, rg in cmp_["ranges_c32_256"].items())
            out.append(f"| {name} | {cmp_['numerator']} ÷ {cmp_['denominator']} | {cmp_['isolates']} | "
                       f"**{cmp_['verdict']}** | {detail or 'n/a'} |")
        notes = [n for cmp_ in r["comparisons"].values() for n in cmp_.get("notes", [])]
        out += [""] + [f"- note: {n}" for n in notes] + ([""] if notes else [])
        for name, num, den, rule, _ in COMPARISONS:
            bad = {(v["run"], v["concurrency"], v["metric"]) for v in r["comparisons"][name].get("violations", [])}
            out += [f"### {name}: {num} ÷ {den}", "",
                    "| c | " + " | ".join(f"{run} {lab}" for run in r["runs"] for _, lab in AB_METRICS) + " |",
                    "|---|" + "---|" * (len(r["runs"]) * len(AB_METRICS))]
            for c in AB_CONCS:
                cells = []
                for run in r["runs"]:
                    ratios = next(x["ratios"][name] for x in r["cells"] if x["run"] == run and x["concurrency"] == c)
                    for k, lab in AB_METRICS:
                        v = fmt(ratios[k], "{:.4f}")  # 1.0201 must not print as the 1.020 limit
                        cells.append(f"**{v}**" if (run, c, lab) in bad else v)
                out.append(f"| {c}{'' if c in RULE_CONCS or not rule else ' (not in rule)'} | " + " | ".join(cells) + " |")
            out.append("")
        out += ["### raw values per arm: tok/s/gpu · TTFT p99 (ms) · e2e p99 (s) · AL", "",
                "| run | c | " + " | ".join(arm for arm, *_ in ARMS) + " |", "|---|---|" + "---|" * len(ARMS)]
        for x in r["cells"]:
            out.append(f"| {x['run']} | {x['concurrency']} | " + " | ".join(
                (f"{fmt(v['tok_s_gpu'], '{:.0f}')} · {fmt(v['ttft_p99_ms'], '{:.0f}')} · "
                 f"{fmt(v['e2e_p99_ms'], '{:.2f}', 1e-3)} · {fmt(v['accept_len'])}") if v["status"] == "ok"
                else "n/a" for v in x["arms"].values()) + " |")
        out += ["", "### rows excluded by validation, flags, gaps", ""]
        out += [f"- excluded: {x}" for x in r["excluded"]] or ["- excluded: none"]
        out += [f"- {x}" for x in r["flags"]] + [f"- not part of the A/B design (ignored): {x}" for x in r["not_in_design"]]
        out += [f"- GAP (written with --allow-missing): {g}" for g in r["gaps"]] or ["- gaps: none"]
        out.append("")
    return "\n".join(out)


def cmd_ab(a):
    res, gaps = {}, []
    for key in a.datasets:
        res[key] = ab_dataset(key, run_list(getattr(a, f"{key}_runs") or DATASETS[key]["ab"]), Path(a.root))
        gaps += [f"{res[key]['dataset']}: {g}" for g in res[key]["gaps"]]
    if gaps and not a.allow_missing:
        refuse(f"{a.out}", gaps)
    for g in gaps:
        warn(g)
    for r in res.values():
        for name, cmp_ in r["comparisons"].items():
            print(f"{r['dataset']} {name} ({cmp_['numerator']} / {cmp_['denominator']}): {cmp_['verdict']}"
                  + (f": {cmp_['summary']}" if cmp_.get("summary") else ""))
    out = {"tool": "analysis/r065_report.py ab",
           "rule": {"concurrencies": list(RULE_CONCS), "tok_s_gpu_abs_change_max": TPS_TOL, "ttft_p99_ratio_max":
                    TTFT_MAX, "machines": "all (D-027: both)", "inclusive_tolerance": EPS,
                    "no_effect_iff": "every cell of every machine within both limits",
                    "applies_to": [n for n, *_, rule, _ in COMPARISONS if rule]},
           "arms": {arm: cfg for arm, cfg, _ in ARMS}, "datasets": res}
    write_outputs(a.out, md_ab(out), out)
    return 0


# --------------------------------------------------------------------------------------------- quality

ACC_TOL, IDENT_MARGIN = 1.5, 5.0  # percentage points (D-027; 1.5 points = 3 of 200 questions)
IDENT = (("identical_text_vs_ref", "verbatim identical"), ("same_answer_vs_ref", "same answer"))
D027_REF, D027_REPEAT = "baseline@c32", "baseline@c8"  # D-027: baseline's own batch-shape change, c=8 vs c=32


def split_tag(tag):  # "baseline@c32" -> ("baseline", 32)
    cfg, sep, c = tag.rpartition("@c")
    return (cfg, int(c)) if sep and c.isdigit() else (tag, None)


def extract_answer(text):  # infra/modal_app.py _extract_answer, verbatim
    tail = text.split("####")[-1] if "####" in text else text
    nums = re.findall(r"-?\d[\d,]*\.?\d*", tail)
    return nums[-1].replace(",", "").rstrip(".") if nums else None


def pct_pts(v):
    return None if v is None else v * 100


def judge(e, ref, rep, n):
    crit = {}
    acc, racc = e.get("accuracy"), ref.get("accuracy")  # None: not a finite number in quality.json (a gap)
    d = None if acc is None or racc is None else (acc - racc) * 100
    crit["accuracy"] = {"value_pct": pct_pts(acc), "ref_pct": pct_pts(racc), "delta_pts": d,
                        "delta_questions": round(d * n / 100) if n and d is not None else None,
                        "limit": f"|delta| <= {ACC_TOL} pts", "pass": None if d is None else abs(d) <= ACC_TOL + EPS}
    for k, _ in IDENT:
        v, r = e.get(k), (rep or {}).get(k)
        thr = None if r is None else r * 100 - IDENT_MARGIN
        crit[k] = {"value_pct": None if v is None else v * 100, "repeat_pct": None if r is None else r * 100,
                   "threshold_pct": thr, "pass": None if v is None or thr is None else v * 100 >= thr - EPS}
    ps = [x["pass"] for x in crit.values()]
    return {"criteria": crit, "verdict": "FAIL" if False in ps else "PASS" if all(ps) else "INCOMPLETE"}


def cmd_quality(a):
    path = Path(a.file) if a.file else Path(a.root) / "results" / a.run / "quality.json"
    q = fp._json(path)
    if q is None or isinstance(q, fp.Unreadable):
        die(f"{path}: {q or 'no such file'}")
    res = q.get("results")
    if not isinstance(res, dict) or not res or not all(isinstance(e, dict) and isinstance(e.get("accuracy"), (int, float))
                                                       for e in res.values()):
        die(f"{path}: 'results' is not a non-empty {{tag: {{accuracy, ...}}}} map")
    gaps, notes, n = [], [], q.get("n")
    clean = {}
    for t, e in res.items():  # NaN (the harness's np.mean of no samples) is missing: it must not pass nor crash
        bad = [k for k in ("accuracy",) + tuple(k for k, _ in IDENT) if e.get(k) is not None and finite(e[k]) is None]
        gaps += [f"{t}: {k} = {e[k]!r} in quality.json (not a finite number; counted as missing)" for k in bad]
        clean[t] = {**e, **{k: None for k in bad}}
    res = clean
    if a.expect_n and n != a.expect_n:
        gaps.append(f"n = {n}, expected {a.expect_n} (D-027: 200 GSM8K questions, so 1.5 points = 3 questions)")
    if "problems" in q:
        gaps += [f"quality.json problem: {p}" for p in q["problems"] or []]
    else:
        notes.append("no 'problems' list (written before REV-005 4b): completeness rests on the checks below")
    ref = q.get("ref")
    if ref is None:
        cands = [t for t, e in res.items() if not any(k in e for k, _ in IDENT)]
        if len(cands) != 1:
            die(f"{path}: no 'ref' key, and {len(cands)} entries without *_vs_ref fields ({cands})")
        ref = cands[0]
        notes.append(f"no 'ref' key: {ref} inferred (the only entry without *_vs_ref fields)")
    if ref not in res:
        die(f"{path}: ref {ref} has no entry in results")
    ref_cfg, ref_c = split_tag(ref)
    if ref != D027_REF:  # registered design: quality --ref baseline --concurrency 32 --baseline-repeat-concurrency 8
        gaps.append(f"ref is {ref}: D-027 compares against {D027_REF}")
    reps = [a.repeat] if a.repeat else [t for t in res if t != ref and split_tag(t)[0] == ref_cfg]
    if len(reps) > 1:
        die(f"{path}: several batch-shape repeats of {ref_cfg} ({reps}); pick one with --repeat")
    rep = reps[0] if reps and reps[0] in res else None
    if rep is None:
        gaps.append(f"no batch-shape repeat of {ref_cfg} (D-027: baseline c=8 vs the c=32 ref)"
                    + (f": --repeat {a.repeat} is not in results" if a.repeat else "")
                    + ", so the identity thresholds are unknown")
    elif rep != D027_REPEAT:
        gaps.append(f"batch-shape repeat is {rep}: D-027 registers {D027_REPEAT} against {D027_REF} (c=8 vs c=32)")
    if a.configs:
        judged = [t if "@c" in t else f"{t}@c{ref_c}" for t in run_list(a.configs)]
    else:
        judged = [t for t in res if t not in (ref, rep)]
    gaps += [f"{t}: not in results" for t in judged if t not in res]
    man = fp._json(path.parent / "manifest.json")
    if isinstance(man, dict) and (args := man.get("args") or {}).get("fn") == "quality":
        planned = {f"{c}@c{args.get('concurrency')}" for c in run_list(str(args.get("configs") or ""))}
        gaps += [f"{t}: listed in manifest.json, no entry in quality.json" for t in sorted(planned - set(res))]
    elif isinstance(man, fp.Unreadable):
        gaps.append(str(man))
    outs = fp._json(path.parent / "outputs.json")
    if isinstance(outs, fp.Unreadable):
        gaps.append(str(outs))
    elif outs is not None:
        for t in res:
            if not isinstance(outs.get(t), list):
                gaps.append(f"{t}: no outputs in outputs.json")
            elif n is not None and len(outs[t]) != n:
                gaps.append(f"{t}: {len(outs[t])} of {n} outputs in outputs.json")
        if isinstance(outs.get(ref), list):
            for t, e in res.items():
                if t == ref or not isinstance(outs.get(t), list) or len(outs[t]) != len(outs[ref]) or not outs[t]:
                    continue  # no outputs: nothing to recompute (the count gap above already names it)
                pairs = list(zip(outs[t], outs[ref]))
                again = {"identical_text_vs_ref": sum(x == y for x, y in pairs) / len(pairs),
                         "same_answer_vs_ref": sum(extract_answer(x) == extract_answer(y) for x, y in pairs) / len(pairs)}
                gaps += [f"{t}: {k} {e.get(k)} in quality.json, {v} recomputed from outputs.json"
                         for k, v in again.items() if e.get(k) is None or abs(e[k] - v) > EPS]
        notes.append("outputs.json: output counts and identity rates checked against quality.json")
    if gaps and not a.allow_missing:
        refuse("a quality verdict", gaps)
    verdicts = {t: judge(res[t], res[ref], res.get(rep), n) for t in judged if t in res}
    overall = ("FAIL" if any(v["verdict"] == "FAIL" for v in verdicts.values())
               else "PASS" if verdicts and all(v["verdict"] == "PASS" for v in verdicts.values()) and not gaps
               else "INCOMPLETE")
    out = {"tool": "analysis/r065_report.py quality", "file": shown(path), "n": n, "ref": ref, "repeat": rep,
           "rule": {"accuracy_abs_delta_max_pts": ACC_TOL, "identity_margin_below_repeat_pts": IDENT_MARGIN,
                    "inclusive_tolerance": EPS},
           "repeat_vs_ref": None if rep is None else {
               "accuracy_delta_pts": (None if res[rep]["accuracy"] is None or res[ref]["accuracy"] is None
                                      else (res[rep]["accuracy"] - res[ref]["accuracy"]) * 100),
               **{k: res[rep].get(k) for k, _ in IDENT}},
           "configs": verdicts, "overall": overall, "gaps": gaps, "notes": notes}
    md = md_quality(out)
    print(md)
    for g in gaps:
        warn(g)
    if a.out:
        write_outputs(a.out, md, out)
    return 2 if overall == "FAIL" else 0


def md_quality(r):
    def p(v):
        return "n/a" if v is None else f"{v:.1f}%"
    out = [f"# Quality (D-027): {r['file']}", "",
           f"n = {r['n']}; ref = `{r['ref']}`; batch-shape repeat = `{r['repeat']}`. PASS needs |accuracy − ref| ≤ "
           f"{ACC_TOL} points, and verbatim-identical and same-answer rates vs the ref ≥ the repeat's minus "
           f"{IDENT_MARGIN:.0f} points.", "",
           "| config | accuracy (Δ vs ref) | verbatim identical vs ref | same answer vs ref | verdict |",
           "|---|---|---|---|---|"]
    word = {True: "PASS", False: "FAIL", None: "n/a"}
    if (rv := r["repeat_vs_ref"]) is not None:
        dv = rv["accuracy_delta_pts"]
        out.append(f"| `{r['repeat']}` (repeat: sets the thresholds) | Δ {'n/a' if dv is None else f'{dv:+.1f}'} pts | "
                   f"{p(pct_pts(rv['identical_text_vs_ref']))} | {p(pct_pts(rv['same_answer_vs_ref']))} | reference |")
    for t, v in r["configs"].items():
        acc = v["criteria"]["accuracy"]
        dv = acc["delta_pts"]
        cells = [f"{p(acc['value_pct'])} (" + ("Δ n/a" if dv is None else f"{dv:+.1f} pts")
                 + (f", {acc['delta_questions']:+d} q" if acc["delta_questions"] is not None else "")
                 + f") {word[acc['pass']]}"]
        for k, _ in IDENT:
            c = v["criteria"][k]
            cells.append(f"{p(c['value_pct'])} (needs ≥ {p(c['threshold_pct'])}) " + word[c["pass"]])
        out.append(f"| `{t}` | " + " | ".join(cells) + f" | **{v['verdict']}** |")
    out += ["", f"Overall: **{r['overall']}**", ""]
    out += [f"- GAP (evaluated with --allow-missing): {g}" for g in r["gaps"]] + [f"- note: {n}" for n in r["notes"]]
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------------------------- main

def main(argv=None):
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--root", default=str(PROJECT),
                        help="directory holding results/ (default: the project root); report/ inputs stay the project's")
    common.add_argument("--allow-missing", action="store_true",
                        help="evaluate partial data: write despite missing/rejected rows or run problems, listing them")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def datasets(p):
        p.add_argument("--datasets", default="mt,gsm", type=lambda s: [x for x in run_list(s)],
                       help="comma list of mt, gsm (default both)")

    p = sub.add_parser("pareto", parents=[common], help="final_pareto v3 on the R-065 runs, new file names")
    datasets(p)
    for key, d in DATASETS.items():
        p.add_argument(f"--{key}-runs", default=d["runs"], help=f"{d['name']} c<=256 runs (default {d['runs']})")
        p.add_argument(f"--{key}-high", default=d["high"], help=f"{d['name']} max_num_seqs 512 runs (default {d['high']})")
    p.add_argument("--out-dir", help="default: the project's report/")
    p.add_argument("--stem", default="fig_r065_pareto", help="outputs <out-dir>/<stem>_{mtbench,gsm8k}.png etc.")
    p.add_argument("--code-hashes", default="", help=f"hashes file the runs' manifests must match (default "
                   f"<root>/{CODE_HASHES}; 'none' skips)")
    p.add_argument("--allow-code-mismatch", action="store_true", help="draw although the runs' code hashes differ")
    p.add_argument("--no-caption", action="store_true", help="no --caption-extra (titles exactly as v3's)")
    p.add_argument("--dry-run", action="store_true", help="print the final_pareto commands, run nothing")

    p = sub.add_parser("speedup", parents=[common],
                       help="D-027 speedups: v3 per-machine paired table + TTFT p99 ratio (md + json)")
    datasets(p)
    p.add_argument("-o", "--out", required=True, help="<path>.md; <path>.json beside it")
    for key, d in DATASETS.items():
        p.add_argument(f"--{key}-runs", default=d["runs"], help=f"{d['name']} c<=256 runs (default {d['runs']})")
        p.add_argument(f"--{key}-high", default=d["high"], help=f"{d['name']} max_num_seqs 512 runs (default {d['high']})")

    p = sub.add_parser("delta", parents=[common], help="R-063 -> R-065 table (md + json)")
    datasets(p)
    p.add_argument("-o", "--out", required=True, help="<path>.md; <path>.json beside it")
    for key, d in DATASETS.items():
        p.add_argument(f"--{key}-new", help=f"R-065 side runs (default {d['runs']},{d['high']})")
        p.add_argument(f"--{key}-old-points", help=f"R-063 side points table (default {d['r063_points']})")

    p = sub.add_parser("ab", parents=[common], help="D-027 A/B decision table (md + json)")
    datasets(p)
    p.add_argument("-o", "--out", required=True, help="<path>.md; <path>.json beside it")
    for key, d in DATASETS.items():
        p.add_argument(f"--{key}-runs", help=f"{d['name']} A/B runs, one per machine (default {d['ab']})")

    p = sub.add_parser("quality", parents=[common], help="D-027 quality verdict")
    p.add_argument("--run", default="R-065q", help="reads <root>/results/<run>/quality.json (default R-065q)")
    p.add_argument("--file", help="a quality.json elsewhere (its directory's manifest/outputs.json are used)")
    p.add_argument("--repeat", help="the ref config's batch-shape repeat tag (default: inferred, e.g. baseline@c8)")
    p.add_argument("--configs", help="tags or configs to judge (default: every entry but the ref and the repeat)")
    p.add_argument("--expect-n", type=int, default=200, help="required n (default 200; 0 = any)")
    p.add_argument("-o", "--out", help="also write <path>.md and <path>.json")

    a = ap.parse_args(argv)
    if bad := [k for k in getattr(a, "datasets", []) if k not in DATASETS]:
        ap.error(f"unknown dataset(s) {bad}; use {', '.join(DATASETS)}")
    if not Path(a.root).is_dir():
        die(f"--root {a.root} is not a directory")
    return {"pareto": cmd_pareto, "speedup": cmd_speedup, "delta": cmd_delta, "ab": cmd_ab,
            "quality": cmd_quality}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
