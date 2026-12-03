"""Final multi-machine Pareto curves (R-063): x = tok/s/user, y = tok/s/gpu, mean +/- std over the kept rows.

Usage (v3; offline: reads results/, writes <out>.png/.json/.md and the validated points table <out stem>_points.csv):
  .venv/bin/python analysis/final_pareto.py --dataset MT-Bench --runs R-063a1,R-063a2 --high R-063h1,R-063h2 -o report/fig_final_v3_pareto_mtbench.png
  .venv/bin/python analysis/final_pareto.py --dataset GSM8K    --runs R-063b1,R-063b2 --high R-063h3,R-063h4 -o report/fig_final_v3_pareto_gsm8k.png
  Redraw the same png/json/md from a points table alone (a minimal bundle needs no results/):
  .venv/bin/python analysis/final_pareto.py --points report/fig_final_v3_pareto_mtbench_points.csv --dataset MT-Bench --runs R-063a1,R-063a2 --high R-063h1,R-063h2 -o <dir>/fig.png
  report/fig_final_v2_* came from the frozen snapshots/r063/final_pareto.py; tools/verify_r063.py (d) re-runs that copy.
  --caption-extra TEXT adds TEXT as a last title line and at the top of the .md/.json (R-065: runs, code version,
  gmu; analysis/r065_report.py pareto passes it). Without it the outputs are exactly v3's (verify_r063 (e)).
  (pre-fix R-060: same with R-060a1,R-060a2 / R-060h1,R-060h2 and R-060b1,R-060b2 / R-060h3,R-060h4, plus
  --allow-missing: those runs predate manifest.json, so what they should contain is unknown)

Row validation (REV-005 5a/5b). A failing row is excluded and listed under "dropped (validation)":
  * H100, the expected dataset, rc == 0, metrics present, and the coordinate is in the run's manifest args;
  * attempt binding: sweep() wipes the artifact dir before each attempt and appends a row, so after a run-ID
    reuse the dir can hold a later attempt's export. A row with "attempt_id" uses its dir only if
    <dir>/attempt.json carries the same id. Legacy rows (no id, e.g. R-063) cannot be bound: their coordinate
    must occur once in sweep.jsonl (else every row of it is dropped) and the export's request_count must equal
    the row's "requests" (and its tok/s/gpu the row's own, where the row carries metrics);
  * aiperf exits 0 when requests fail, so the profiling phase in phase_manifest.json (fallback: the top-level
    export) must show successful == total == requests, 0 errors, not cancelled;
  * a JSON file of the row's artifact dir that exists but does not parse (e.g. a truncated write) rejects the
    row; an unparsable sweep.jsonl line or manifest.json is a run problem (the run is not drawn).
Rules (see docs/runlog.md R-046, R-055, R-056):
  * no-spec = rows of `baseline` and `baseline_noat` pooled per concurrency, shown in the fast per-user state:
    rows with tok/s/user < 0.8 x the fastest pooled row (vLLM's slow per-process state) are dropped and the
    series reports the mean of the rest. This selects a state on the x axis, not the highest tok/s/gpu (GSM8K
    c=512: the dropped R-063h4 baseline_noat_s512 has more tok/s/gpu than the kept row), so the .md lists every
    dropped row with both metrics, and spec-vs-no-spec claims belong to the per-machine table.
  * per-machine table: each speculative series / the same run's no-spec rows at the same concurrency (the
    default config, and the faster of the two), the e2e p99 ratio, and each no-spec row's state (fast if its
    tok/s/user >= 0.8 x the fastest valid no-spec row at that concurrency over all runs drawn). A slow
    denominator is marked † if it inflates the ratio (less tok/s/gpu than the run's fast no-spec row, or no
    fast row at that concurrency), else ‡ (conservative ratio).
  * Every row is also checked for the aiperf long-tail artefact: tok/s/gpu below 0.7 x (tok/s/user x
    concurrency) is flagged (printed, not dropped). Normal rows sit at 0.75-0.9 because tok/s/user
    excludes TTFT and the ramp.
  * The high-concurrency points (max_num_seqs 512) are separate series: they are a different server
    config, not a continuation of the 256 sweep.
Exits 1 and writes nothing if a run lacks manifest args, or if a (series, concurrency) that a manifest or
sweep.jsonl lists has no valid row (so no series can end up empty); --allow-missing draws and lists the gaps.
"""
import argparse
import csv
import io
import json
import statistics as st
import sys
import textwrap
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SERIES = [  # (label, configs pooled into the series, colour, no-spec series it is paired with per machine)
    ("no speculation (vLLM)", ("baseline", "baseline_noat"), "#666666", None),
    ("upstream DFlash k=8", ("dflash_k8_cg2304",), "#f47230", "no speculation (vLLM)"),
    ("ours: single-slot GDN + CPU/KV fixes", ("dflash_k8_rc1_pb4g8sw_cg2304",), "#257de0", "no speculation (vLLM)"),
    ("ours + adaptive verification (C-015, gate 16)", ("dflash_k8_rc1_pb4g8sw_avdg16_cg2304",), "#00b894",
     "no speculation (vLLM)"),
    ("no speculation, max_num_seqs 512", ("baseline_s512", "baseline_noat_s512"), "#9c9c9c", None),
    # D-028: table C with cg4608 (R-065k) replaces cg2560 (R-063, R-065h), whose drafter ran eagerly at
    # c>=285 (2560 // 9). Never pass runs of both variants for the same series and dataset.
    ("ours, high-concurrency config (table C, max_num_seqs 512)",
     ("dflash_k8_rc1_pb4g8sw_stC_s512cg2560", "dflash_k8_rc1_pb4g8sw_stC_s512"),
     "#6a4ce2", "no speculation, max_num_seqs 512"),
]
NOSPEC = {label for label, _, _, pair in SERIES if pair is None}  # first config = vLLM's default server
SERIES_OF = {cfg: label for label, cfgs, _, _ in SERIES for cfg in cfgs}
SLOW = 0.8  # the filter and the per-machine state flag share this threshold
FILTER_NOTE = (f"no speculation: fast per-user state - rows below {SLOW:.0%} of the fastest tok/s/user at that "
               "concurrency are dropped")
RECOVER = ("output_token_throughput", "output_token_throughput_per_user", "time_to_first_token",
           "inter_token_latency", "request_latency", "output_sequence_length", "request_count")
# The points table: one record per (run, config, concurrency) that a manifest or sweep.jsonl names, holding
# everything the figure, tables and checks use, so --points redraws them without results/. "" is None.
FIELDS = {"run": str, "config": str, "concurrency": int, "status": str, "reason": str, "in_manifest": bool,
          "gpu": str, "dataset": str, "requests": int, "attempt_id": str, "counts_from": str,
          "profiling_successful": int, "profiling_total": int, "profiling_errors": int, "was_cancelled": bool,
          "recovered_from_artifact": bool, "output_token_throughput": float,
          "output_token_throughput_per_user": float, "time_to_first_token": float,
          "time_to_first_token_p99": float, "request_latency_p99": float, "accept_len": float,
          "accept_len_profiling": float}


class Unreadable(str):
    """What _json returns for a file that exists but is not a readable JSON object (e.g. a truncated
    write): the reason. Callers reject that row, or report that run, by name; an exception here would
    stop the whole aggregation with a traceback that names neither."""


def _json(path):
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError) as e:  # incl. JSONDecodeError, UnicodeDecodeError
        return Unreadable(f"unreadable {path.name} ({type(e).__name__}: {e})")
    return data if isinstance(data, dict) else Unreadable(f"unreadable {path.name} (not a JSON object)")


def _avg(d, name):
    v = (d or {}).get(name)
    return v.get("avg") if isinstance(v, dict) else v


def _stat(d, name, stat):
    if isinstance(d, dict):
        if name in d and isinstance(d[name], dict):
            return d[name].get(stat)
        for v in d.values():
            x = _stat(v, name, stat)
            if x is not None:
                return x
    return None


def _n(v):  # a request count in a message: 2046.0 -> "2046"
    return "?" if v is None else f"{v:.0f}" if isinstance(v, float) and v.is_integer() else str(v)


def profiling_counts(art):
    """Request counts of the profiling phase. phase_manifest.json is aiperf's per-phase record; the top-level
    export is the fallback (its request_count counts successful requests, and a zero error count is omitted).
    A file that cannot be read gives only counts_from (why), which leaves every count unknown."""
    pm = _json(art / "phase_manifest.json")
    exp = _json(art / "profile_export_aiperf.json") if pm is None else None
    if isinstance(pm, Unreadable) or isinstance(exp, Unreadable):
        return {"counts_from": pm if isinstance(pm, Unreadable) else exp}
    if pm is not None:
        ph = [p for p in pm.get("phases") or [] if p.get("phase_kind") == "profiling"]
        if len(ph) != 1:
            return {"counts_from": f"phase_manifest.json with {len(ph)} profiling phases"}
        p, src = ph[0], "phase_manifest.json"
        ok, total, err, cancelled = (p.get("successful_request_count"), p.get("total_request_count"),
                                     p.get("error_request_count"), p.get("was_cancelled"))
    elif (p := exp) is not None:
        src, ok, err = "profile_export_aiperf.json", _avg(p, "request_count"), _avg(p, "error_request_count") or 0
        total, cancelled = (None if ok is None else ok + err), p.get("was_cancelled", False)
    else:
        return {}
    causes = sorted({str((e.get("error_details") or {}).get("message")) for e in p.get("error_summary") or []})
    return {"counts_from": src, "profiling_successful": ok, "profiling_total": total, "profiling_errors": err,
            "was_cancelled": cancelled, "causes": ", ".join(causes)}


def check_row(run, r, dataset, times, planned):
    """The points-table record of one sweep.jsonl row: status "ok", or "rejected" with every reason found."""
    cfg, c = r.get("config"), r.get("concurrency")
    cmd = r.get("aiperf_cmd") or []
    rec = {"run": run, "config": cfg, "concurrency": c, "gpu": r.get("gpu"), "requests": r.get("requests"),
           "attempt_id": r.get("attempt_id"), "in_manifest": None if planned is None else (cfg, c) in planned,
           "dataset": cmd[cmd.index("--public-dataset") + 1] if "--public-dataset" in cmd else None}

    def reject(why):
        return {**rec, "status": "rejected", "reason": "; ".join(why)}
    if c is None:  # sweep() writes {"config", "error"} when a whole config failed
        return reject([f"config failed: {r.get('error')}"])
    art = Path("results") / run / cfg / f"c{c}"
    # Binding first: nothing in <art> may be read for a row the directory does not belong to.
    if r.get("attempt_id"):
        att = _json(art / "attempt.json")
        if isinstance(att, Unreadable):
            return reject([att])
        got = att.get("attempt_id") if att is not None else None
        if got != r["attempt_id"]:
            return reject([f"stale export: attempt.json has attempt_id {got!r}, the row {r['attempt_id']!r}"])
    elif times[(cfg, c)] > 1:
        return reject([f"the coordinate occurs {times[(cfg, c)]} times in sweep.jsonl and legacy rows carry no "
                       "attempt_id, so none of them can be bound to the export"])
    exp = _json(art / "profile_export_aiperf.json")
    if isinstance(exp, Unreadable):
        return reject([exp])
    why = []
    if "aiperf exports in" in str(r.get("error", "")):
        # R-063: the sweep's uniqueness check counted aiperf's per-phase copies and blanked every row. The
        # bound TOP-LEVEL export is this row's measurement: recover the metrics from it.
        if exp:
            for k in RECOVER:
                v = exp.get(k)
                r[k] = v.get("avg") if isinstance(v, dict) else v
            r["recovered_from_artifact"] = True
            del r["error"]
        else:
            why.append("metrics lost to the R-063 summary bug and no profile_export_aiperf.json to recover them from")
    if "error" in r:
        if not why:
            why.append(f"sweep error: {r['error']}")
    elif not (r.get("output_token_throughput") and r.get("output_token_throughput_per_user")):
        why.append("no throughput metrics")
    if "H100" not in (r.get("gpu") or ""):
        why.append(f"gpu={r.get('gpu')!r}")
    if rec["dataset"] != f"spec_al_{dataset}":
        why.append(f"dataset={rec['dataset']}")
    if r.get("returncode") not in (0, None):
        why.append(f"rc={r.get('returncode')}")
    if rec["in_manifest"] is False:
        why.append("not in manifest.json args (a row of another sweep invocation?)")
    # aiperf exits 0 although requests failed (R-063h1 baseline_noat_s512 c=512: 2046/2048 succeeded)
    pc = profiling_counts(art)
    rec.update({k: v for k, v in pc.items() if k in FIELDS})
    req = r.get("requests")
    if not pc:
        why.append("no phase_manifest.json or profile_export_aiperf.json, so the request counts are unknown")
    elif not (req is not None and pc.get("profiling_successful") == pc.get("profiling_total") == req
              and pc.get("profiling_errors") == 0 and pc.get("was_cancelled") is False):
        why.append(f"profiling phase ({pc['counts_from']}): {_n(pc.get('profiling_successful'))} of {_n(req)} "
                   f"requests succeeded, total {_n(pc.get('profiling_total'))}, "
                   f"errors {_n(pc.get('profiling_errors'))}" + (f" ({pc['causes']})" if pc.get("causes") else "")
                   + f", cancelled={pc.get('was_cancelled')}")
    if not r.get("attempt_id"):  # legacy binding: the export in <art> must be this row's measurement
        if exp is None:
            why.append("legacy row: no profile_export_aiperf.json to bind it to")
        elif _avg(exp, "request_count") != req:
            why.append(f"legacy row: the export's request_count {_n(_avg(exp, 'request_count'))} != requests {_n(req)}")
        elif not r.get("recovered_from_artifact") and _avg(exp, "output_token_throughput") != r.get(
                "output_token_throughput"):
            why.append("legacy row: its tok/s/gpu differs from the export's, so the export is another attempt's")
    if why:
        return reject(why)
    if r.get("request_latency_p99") is None:  # runs before the sweep fix: read the export
        for k in ("time_to_first_token", "request_latency"):
            r[f"{k}_p99"] = _stat(exp, k, "p99")
    if r.get("accept_len_profiling") is None and r.get("accept_len"):
        sm = _json(art / "server_metrics_export.json")
        if isinstance(sm, Unreadable):
            return reject([sm])
        if sm and sm.get("metrics_phase") == "profiling":
            tot = lambda k: sum(x["stats"]["total"] for x in sm["metrics"].get(k, {}).get("series", []))  # noqa: E731
            if tot("vllm:spec_decode_num_drafts"):
                r["accept_len_profiling"] = 1 + tot("vllm:spec_decode_num_accepted_tokens") / tot("vllm:spec_decode_num_drafts")
    return {**rec, **{k: r.get(k) for k in FIELDS if k not in rec}, "status": "ok", "reason": None}


def load_run(run, dataset):
    """Points-table records of one run: one per sweep.jsonl row ("ok" or "rejected"), one per coordinate the
    manifest lists without a row ("missing"), and a "problem" record when the run's plan is unknown."""
    root = Path("results") / run
    lines, recs = [], []
    for i, x in enumerate((root / "sweep.jsonl").read_text().splitlines(), 1):
        if not x.strip():
            continue
        try:
            rec = json.loads(x)
        except ValueError as e:  # e.g. a write cut short: neither the row nor its coordinate is known
            rec = f"{type(e).__name__}: {e}"
        if isinstance(rec, dict):
            lines.append(rec)
        else:
            recs.append({"run": run, "status": "problem",
                         "reason": f"sweep.jsonl line {i} is not a JSON object ({str(rec)[:120]})"})
    man = _json(root / "manifest.json")
    args = (man.get("args") if isinstance(man, dict) else None) or {}
    plan = [(cfg, int(c)) for cfg in str(args.get("configs") or "").split(",") if cfg
            for c in str(args.get("concurrencies") or "").split(",") if c]
    if not plan:
        why = ("no manifest.json" if man is None else man if isinstance(man, Unreadable)
               else "manifest.json lists no configs x concurrencies")
        recs.append({"run": run, "status": "problem",
                     "reason": f"{why}, so the coordinates the run should contain are unknown"})
    times = Counter((r.get("config"), r.get("concurrency")) for r in lines)
    recs += [check_row(run, r, dataset, times, set(plan) if plan else None) for r in lines]
    recs += [{"run": run, "config": cfg, "concurrency": c, "status": "missing", "in_manifest": True,
              "reason": "listed in manifest.json, no row in sweep.jsonl"} for cfg, c in plan if (cfg, c) not in times]
    # One coordinate is one attempt: two rows bound to the same export mean a reused attempt_id.
    n_ok = Counter((x["config"], x["concurrency"]) for x in recs if x["status"] == "ok")
    for x in recs:
        if x["status"] == "ok" and n_ok[(x["config"], x["concurrency"])] > 1:
            x.update(status="rejected", reason="several rows of this coordinate are bound to its export")
    return recs


def to_csv(recs):
    def cell(v, t):
        if v is None:
            return ""
        if t is bool:
            return "1" if v else "0"
        return repr(float(v)) if t is float else str(int(v)) if t is int else str(v)  # repr round-trips
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(FIELDS)
    w.writerows([cell(r.get(k), t) for k, t in FIELDS.items()] for r in recs)
    return buf.getvalue()


def from_csv(text):
    rd = csv.DictReader(io.StringIO(text))
    if rd.fieldnames != list(FIELDS):
        sys.exit(f"final_pareto: points table columns {rd.fieldnames} != {list(FIELDS)}")
    return [{k: None if row[k] == "" else row[k] == "1" if t is bool else t(row[k]) for k, t in FIELDS.items()}
            for row in rd]


def ms(xs):
    return (st.mean(xs), st.stdev(xs) if len(xs) > 1 else 0.0, len(xs))


def _ratio(a, b):
    return a / b if a is not None and b else None


def paired(ok):
    """Per run (one H100, one server process per config) and concurrency: each speculative series / that run's
    own no-spec rows, so the pooled filter's choice of state cannot leak into a ratio unseen."""
    by = {(x["run"], x["config"], x["concurrency"]): x for x in ok}
    fastest = defaultdict(float)  # (no-spec series, c) -> fastest valid tok/s/user over all runs drawn
    for x in ok:
        if (s := SERIES_OF.get(x["config"])) in NOSPEC:
            fastest[(s, x["concurrency"])] = max(fastest[(s, x["concurrency"])], x["output_token_throughput_per_user"])
    out = []
    for run in dict.fromkeys(x["run"] for x in ok):
        for c in sorted({x["concurrency"] for x in ok if x["run"] == run}):
            for base, bcfgs, _, _ in (s for s in SERIES if s[0] in NOSPEC):
                spec = {label: by[(run, cfg, c)] for label, cfgs, _, pair in SERIES if pair == base
                        for cfg in cfgs if (run, cfg, c) in by}  # speculative series are single-config
                if not spec:
                    continue
                ns = {cfg: by[(run, cfg, c)] for cfg in bcfgs if (run, cfg, c) in by}
                state = {cfg: "fast" if x["output_token_throughput_per_user"] >= SLOW * fastest[(base, c)] else "slow"
                         for cfg, x in ns.items()}
                # REV-005 round 2: the slow state inflates a ratio only through a lower tok/s/gpu. A slow
                # row inflates unless it has at least the tok/s/gpu of this run's best fast row (GSM8K
                # c=512, R-063h4: slow baseline_noat_s512 12495.5 > fast baseline_s512 12411.0, so ÷ it
                # is the conservative ratio); with no fast row on this machine, it does.
                fast_top = max((x["output_token_throughput"] for cfg, x in ns.items() if state[cfg] == "fast"),
                               default=None)
                inflates = {cfg: state[cfg] == "slow" and (fast_top is None or x["output_token_throughput"] < fast_top)
                            for cfg, x in ns.items()}
                d = bcfgs[0] if bcfgs[0] in ns else None
                f = max(ns, key=lambda k: ns[k]["output_token_throughput"]) if ns else None
                rec = {"run": run, "concurrency": c, "nospec_series": base, "default": d, "faster": f,
                       "default_state": state.get(d), "faster_state": state.get(f),
                       "default_inflates": inflates.get(d), "faster_inflates": inflates.get(f),
                       "nospec": {cfg: {"tok_s_gpu": x["output_token_throughput"],
                                        "tok_s_user": x["output_token_throughput_per_user"],
                                        "e2e_p99_ms": x["request_latency_p99"], "state": state[cfg]}
                                  for cfg, x in ns.items()}, "spec": {}}
                for label, x in spec.items():
                    g, p = x["output_token_throughput"], x["request_latency_p99"]
                    rec["spec"][label] = {
                        "config": x["config"], "tok_s_gpu": g, "e2e_p99_ms": p,
                        "x_default": _ratio(g, d and ns[d]["output_token_throughput"]),
                        "x_faster": _ratio(g, f and ns[f]["output_token_throughput"]),
                        "e2e_p99_x_default": _ratio(p, d and ns[d]["request_latency_p99"])}
                out.append(rec)
    return out


def build(recs):
    ok = [x for x in recs if x["status"] == "ok"]
    flags = []
    for r in ok:
        est = r["output_token_throughput_per_user"] * r["concurrency"]
        # tok/s/user excludes TTFT and ramp, so tok/s/gpu is normally 75-90% of tok/s/user x c;
        # a real long tail (R-046a2: 9110 vs 17.5k) drops it to ~0.5.
        if r["output_token_throughput"] / est < 0.7 and r["concurrency"] > 1:
            flags.append(f"long-tail? {r['run']} {r['config']} c={r['concurrency']}: "
                         f"tok/s/gpu={r['output_token_throughput']:.0f} vs tok/s/user*c={est:.0f}")

    table, dropped, filt = {}, [], []
    for label, cfgs, _, _ in SERIES:
        by_c = defaultdict(list)
        for r in ok:
            if r["config"] in cfgs:
                by_c[r["concurrency"]].append(r)
        pts = {}
        for c, rs in sorted(by_c.items()):
            if label in NOSPEC and len(rs) > 1:
                fast = max(x["output_token_throughput_per_user"] for x in rs)  # the fast state is the reference
                keep = [x for x in rs if x["output_token_throughput_per_user"] >= SLOW * fast]
                gone = [x for x in rs if x["output_token_throughput_per_user"] < SLOW * fast]
                top = max(x["output_token_throughput"] for x in keep)
                dropped += [f"slow state dropped: {x['run']} {x['config']} c={c} "
                            f"tok/s/user={x['output_token_throughput_per_user']:.1f} (fastest {fast:.1f})" for x in gone]
                filt += [{"series": label, "run": x["run"], "config": x["config"], "concurrency": c,
                          "tok_s_gpu": x["output_token_throughput"], "tok_s_user": x["output_token_throughput_per_user"],
                          "fastest_tok_s_user": fast, "max_kept_tok_s_gpu": top,
                          "more_tok_s_gpu_than_every_kept_row": x["output_token_throughput"] > top} for x in gone]
                rs = keep
            g, gs, n = ms([x["output_token_throughput"] for x in rs])
            u, us, _ = ms([x["output_token_throughput_per_user"] for x in rs])
            t, _, _ = ms([x["time_to_first_token"] or 0 for x in rs])
            al = [x.get("accept_len_profiling") or x["accept_len"] for x in rs if x.get("accept_len")]
            p99 = lambda k: (st.mean(v) if (v := [x[k] for x in rs if x.get(k) is not None]) else None)  # noqa: E731
            pts[c] = {"tok_s_gpu": g, "tok_s_gpu_std": gs, "tok_s_user": u, "tok_s_user_std": us,
                      "ttft_ms": t, "ttft_p99_ms": p99("time_to_first_token_p99"),
                      "e2e_p99_ms": p99("request_latency_p99"),
                      "accept_len": st.mean(al) if al else None, "n": n,
                      "gpus": sorted({x.get("gpu", "") for x in rs}), "runs": sorted({x["run"] for x in rs})}
        if pts:
            table[label] = pts

    # Coverage: every (series, concurrency) that a manifest or a sweep row names must keep a valid row.
    rank = {label: i for i, (label, *_) in enumerate(SERIES)}
    want = {(SERIES_OF[x["config"]], x["concurrency"]) for x in recs
            if x.get("config") in SERIES_OF and x.get("concurrency") is not None}
    have = {(SERIES_OF[x["config"]], x["concurrency"]) for x in ok if x["config"] in SERIES_OF}
    return {"table": table, "flags": flags, "dropped": dropped,
            "problems": [f"{x['run']}: {x['reason']}" for x in recs if x["status"] == "problem"],
            "nospec_filter": {"rule": FILTER_NOTE, "dropped": filt},
            "dropped_validation": [{k: x[k] for k in ("run", "config", "concurrency", "status", "reason")}
                                   for x in recs if x["status"] in ("rejected", "missing")],
            "paired": paired(ok),
            "missing": [{"series": s, "concurrency": c} for s, c in sorted(want - have, key=lambda p: (rank[p[0]], p[1]))]}


def figure(table, dataset, out, caption_extra=None):
    fig, ax = plt.subplots(figsize=(8.5, 6), dpi=150)
    for label, _, colour, _ in SERIES:
        if label not in table:
            continue
        pts = table[label]
        cs = sorted(pts)
        xs = [pts[c]["tok_s_user"] for c in cs]
        ys = [pts[c]["tok_s_gpu"] for c in cs]
        ax.errorbar(xs, ys, xerr=[pts[c]["tok_s_user_std"] for c in cs], yerr=[pts[c]["tok_s_gpu_std"] for c in cs],
                    color=colour, marker="o", markersize=4, linewidth=2 if "ours" in label else 1.5,
                    linestyle="--" if label in NOSPEC else "-", capsize=2, elinewidth=0.8,
                    label=f"{label}, fast per-user state*" if label in NOSPEC else label)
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
    # The no-spec filter is a display choice that changes the reference curve, so the figure names it.
    ax.set_title(f"Qwen3.5-4B on 1x H100, {dataset}: mean ± std over kept rows (n per point in table)\n"
                 + textwrap.fill(f"* {FILTER_NOTE} (listed in the .md)", 100)
                 + (f"\n{textwrap.fill(caption_extra, 100, break_on_hyphens=False)}" if caption_extra else ""),
                 fontsize=9)
    ax.grid(True, which="both", color="#e5e5e5", linewidth=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if table:  # empty only under --allow-missing
        ax.legend(fontsize=7.5, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(out)


def _r(v, nd=3):
    return "n/a" if v is None else f"{v:.{nd}f}"


def markdown(res):
    table = res["table"]
    concs = sorted({c for pts in table.values() for c in pts})
    head = ["| series | " + " | ".join(f"c={c}" for c in concs) + " |", "|---|" + "---|" * len(concs)]
    md = head + [f"| {label} | " + " | ".join(
        f"{pts[c]['tok_s_gpu']:.0f}±{pts[c]['tok_s_gpu_std']:.0f}" if c in pts else "" for c in concs) + " |"
        for label, pts in table.items()]
    f = lambda p: (f"{p['ttft_p99_ms']:.0f} / {p['e2e_p99_ms'] / 1000:.1f}s"  # noqa: E731
                   if p.get("ttft_p99_ms") is not None and p.get("e2e_p99_ms") is not None else "n/a")
    lat = head + [f"| {label} | " + " | ".join(f(pts[c]) if c in pts else "" for c in concs) + " |"
                  for label, pts in table.items()]
    cnt = head + [f"| {label} | " + " | ".join(f"{pts[c]['n']} / {len(pts[c]['runs'])}" if c in pts else ""
                                               for c in concs) + " |" for label, pts in table.items()]
    acc = head + [f"| {label} | " + " | ".join(
        f"{pts[c]['accept_len']:.2f}" if c in pts and pts[c].get("accept_len") else "" for c in concs) + " |"
        for label, pts in table.items() if label not in NOSPEC]
    filt = ["| series | run | config | c | tok/s/gpu | tok/s/user | fastest tok/s/user at c | tok/s/gpu vs the kept rows |",
            "|---|---|---|---|---|---|---|---|"]
    for d in res["nospec_filter"]["dropped"]:
        cmp = (f"**higher** than every kept row (max kept {d['max_kept_tok_s_gpu']:.1f})"
               if d["more_tok_s_gpu_than_every_kept_row"] else f"<= max kept {d['max_kept_tok_s_gpu']:.1f}")
        filt.append(f"| {d['series']} | {d['run']} | {d['config']} | {d['concurrency']} | {d['tok_s_gpu']:.1f} | "
                    f"{d['tok_s_user']:.2f} | {d['fastest_tok_s_user']:.2f} | {cmp} |")
    if not res["nospec_filter"]["dropped"]:
        filt.append("| (none) |  |  |  |  |  |  |  |")
    val = [f"- {x['run']} {x['config']} c={x['concurrency']} ({x['status']}): {x['reason']}"
           for x in res["dropped_validation"]] or ["- none"]
    invalid = {(x["run"], x["config"], x["concurrency"]) for x in res["dropped_validation"]}
    pair = []
    for base, bcfgs, _, _ in (s for s in SERIES if s[0] in NOSPEC):
        recs = [p for p in res["paired"] if p["nospec_series"] == base]
        specs = [label for label, _, _, b in SERIES if b == base]
        if not recs:
            continue
        pair += ["", f"vs {base}:", "",
                 "| run | c | " + " | ".join(f"`{cfg}` tok/s/gpu, state" for cfg in bcfgs) + " | " + " | ".join(specs) + " |",
                 "|---|---|" + "---|" * (len(bcfgs) + len(specs))]
        for p in recs:
            cells = []
            for cfg in bcfgs:
                n = p["nospec"].get(cfg)
                cells.append(f"{n['tok_s_gpu']:.0f} " + ("fast" if n["state"] == "fast" else "**slow**") if n else
                             "dropped (validation)" if (p["run"], cfg, p["concurrency"]) in invalid else "")
            for label in specs:
                s = p["spec"].get(label)
                dag = lambda which: ("" if p[f"{which}_state"] != "slow" else  # noqa: E731
                                     "†" if p[f"{which}_inflates"] else "‡")
                cells.append(f"{_r(s['x_default'])}{dag('default')} / {_r(s['x_faster'])}{dag('faster')}; "
                             f"p99 {_r(s['e2e_p99_x_default'], 2)}" if s else "")
            pair.append(f"| {p['run']} | {p['concurrency']} | " + " | ".join(cells) + " |")
    notes = [f"Rules: no-spec rows with tok/s/user < {SLOW} x the fastest pooled row at the same concurrency are "
             "dropped (vLLM slow per-process/per-machine state); rows with tok/s/gpu < 0.7 x (tok/s/user x c) are "
             "flagged as a possible aiperf long tail (kept). Cells with n = 1 rest on a single row."]
    notes += [f"- {x}" for x in res["flags"] + res["problems"]] + [
        f"- MISSING (drawn with --allow-missing): no valid row for {m['series']!r} c={m['concurrency']}"
        for m in res["missing"]]
    return ("Filter: " + FILTER_NOTE + ". It selects a state on the x axis, not the highest tok/s/gpu; the "
            "dropped rows, the rows that failed validation and per-machine paired ratios follow the tables.\n\n"
            "tok/s/gpu (mean ± std over kept rows)\n\n" + "\n".join(md) +
            "\n\nrows kept / machines per point (no-spec pools `baseline` and `baseline_noat`, so rows can exceed "
            "machines)\n\n" + "\n".join(cnt) +
            "\n\nacceptance length (profiling phase, mean over kept rows)\n\n" + "\n".join(acc) +
            "\n\nTTFT p99 (ms) / end-to-end p99 (s), mean over kept rows\n\n" + "\n".join(lat) +
            "\n\nno-spec rows dropped by the filter (" + FILTER_NOTE + "), with tok/s/gpu because the filter does "
            "not look at it\n\n" + "\n".join(filt) +
            "\n\ndropped (validation): rows excluded before any aggregation, and coordinates a manifest lists "
            "without a row\n\n" + "\n".join(val) +
            "\n\nper-machine paired ratios (same run = same H100, same concurrency). Each cell: tok/s/gpu ÷ this "
            "machine's default no-spec config / ÷ its faster no-spec row (higher tok/s/gpu of the two); p99 = "
            "end-to-end p99 ÷ the default's (> 1 = slower tail). State: a no-spec row is fast if its tok/s/user is "
            f"at least {SLOW:.0%} of the fastest valid no-spec row at that concurrency on any machine drawn here, else "
            "**slow**. † = that denominator is slow and has less tok/s/gpu than this machine's fast no-spec row (or "
            "the machine has none at this c): the slow state inflates the ratio, a real measurement of vLLM's bistable "
            "no-spec baseline, not a speedup to quote. ‡ = slow per-user state, but at least the tok/s/gpu of this "
            "machine's fast row: a conservative ratio. Quote ÷ the faster row (the lower of the two ratios) unless it "
            "carries †.\n" + "\n".join(pair) +
            "\n\n" + "\n".join(notes) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--high", default="")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--points", help="redraw from this points table (<out stem>_points.csv) instead of results/")
    ap.add_argument("--allow-missing", action="store_true",
                    help="exploratory use: draw despite run problems or uncovered (series, concurrency) pairs")
    ap.add_argument("--caption-extra", default=None,
                    help="one more title line, also put at the top of the .md and in the .json (e.g. the runs, code "
                         "version and gmu); absent or empty: the outputs are exactly those of v3")
    a = ap.parse_args()
    ds = a.dataset.lower().replace("-", "")
    runs = [x for x in a.runs.split(",") + a.high.split(",") if x]
    points = None
    if a.points:
        recs = from_csv(Path(a.points).read_text())
        if absent := [r for r in runs if not any(x["run"] == r for x in recs)]:
            sys.exit(f"final_pareto: {a.points} has no records of {', '.join(absent)}")
        recs = [x for r in runs for x in recs if x["run"] == r]
        if other := sorted({x["dataset"] for x in recs if x["status"] == "ok"} - {f"spec_al_{ds}"}):
            sys.exit(f"final_pareto: {a.points} holds {other} rows, not spec_al_{ds}")
    else:
        points = to_csv([x for run in runs for x in load_run(run, ds)])
        recs = from_csv(points)  # draw from the table itself, so --points on it redraws exactly this
    res = build(recs)

    if (res["problems"] or res["missing"] or not res["table"]) and not a.allow_missing:
        msg = [f"final_pareto: refusing to draw {a.dataset}: {len(res['problems'])} run problem(s), "
               f"{len(res['missing'])} (series, concurrency) pair(s) without a valid row (--allow-missing draws anyway)"]
        msg += [f"  {p}" for p in res["problems"]] + ([] if res["table"] else ["  no series has a valid row"])
        for m in res["missing"]:
            rows_ = [f"{x['run']} {x['config']} {x['status']}" for x in recs
                     if SERIES_OF.get(x["config"]) == m["series"] and x["concurrency"] == m["concurrency"]]
            msg.append(f"  no valid row for {m['series']!r} c={m['concurrency']} ({', '.join(rows_)})")
        why = Counter(w for x in recs if x["status"] in ("rejected", "missing") for w in x["reason"].split("; "))
        msg += ["rejected or missing rows by reason:"] * bool(why) + [f"  {k} x {w}" for w, k in why.most_common()]
        sys.exit("\n".join(msg))

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cap = a.caption_extra or None  # "" behaves as absent, so existing outputs stay byte-identical
    figure(res["table"], a.dataset, out, cap)
    out.with_suffix(".json").write_text(json.dumps({"dataset": a.dataset, "runs": a.runs, "high": a.high,
                                                    **({"caption_extra": cap} if cap else {}), **res}, indent=1))
    out.with_suffix(".md").write_text((f"{cap}\n\n" if cap else "") + markdown(res))
    if points is not None:
        out.with_name(out.stem + "_points.csv").write_text(points)
    print("\n".join(res["flags"] + res["problems"] + res["dropped"]) or "no rows dropped or flagged")
    print("\n".join(f"dropped (validation): {x['run']} {x['config']} c={x['concurrency']}: {x['reason']}"
                    for x in res["dropped_validation"]) or "dropped (validation): none")
    print(f"wrote {out} and its .json/.md" + (f" and {out.stem}_points.csv" if points is not None else ""))


if __name__ == "__main__":
    main()
