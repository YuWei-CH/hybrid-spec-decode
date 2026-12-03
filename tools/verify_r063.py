#!/usr/bin/env python3
"""Offline check that the frozen code in snapshots/r063/ produced R-063, and that the delivered
Pareto tables are reproducible from results/ (python3 stdlib only; no GPU, no network).

  python3 tools/verify_r063.py               checks (a)-(e), exit 1 if any fails
  python3 tools/verify_r063.py -v            ... plus one line per manifest and per server log
  python3 tools/verify_r063.py --self-test   controls: real data passes, perturbed copies FAIL

(a) the files in snapshots/r063/patches/ hash (sha256[:16]) exactly to "patches_sha256" in every
    results/R-063*/manifest.json (sweep() hashed /opt/patches/*.py inside the image it ran in);
(b) snapshots/r063/SHA256SUMS matches the snapshot's files;
(c) every results/R-063*/<config>.server.log shows exactly the patches that SERVE_ENV in
    snapshots/r063/modal_app.py requests for <config>: each requested patch printed its install
    line, echoing the env values, and a patch that was not requested printed nothing;
(d) the frozen aggregator snapshots/r063/final_pareto.py, re-run as in its Usage docstring into a
    temporary directory, reproduces report/fig_final_v2_pareto_{mtbench,gsm8k}.json and .md
    byte-for-byte. The PNG is compared as well but only reported: its rendering depends on
    matplotlib and freetype. analysis/final_pareto.py has moved on (v3 drops rows with failed
    requests, e.g. R-063h1 baseline_noat_s512 c=512), so it is not the default; --pareto-script
    can still point (d) at another script, which then tests that script, not R-063's.
(e) the delivered v3 tables: analysis/final_pareto.py, re-run the same way, reproduces
    report/fig_final_v3_pareto_{mtbench,gsm8k}.json, .md and _points.csv byte-for-byte, and
    redrawn from that points table alone (--points, the minimal-bundle path) the same .json and
    .md. As in (d) the PNG is only reported. Numbers quoted from v3 rest on (e), not on (a)-(d).
(d) and (e) run the analysis with .venv/bin/python (matplotlib). Nothing under results/, report/
or snapshots/ is written.
"""
import argparse
import ast
import copy
import csv
import functools
import hashlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SNAP = ROOT / "snapshots" / "r063"
RESULTS = ROOT / "results"
TAG = "[verify_r063]"
RUNS = ("R-063a1", "R-063a2", "R-063b1", "R-063b2", "R-063h1", "R-063h2", "R-063h3", "R-063h4")
# R-063a*/b*: 5 configs per run, 2 of them patched; R-063h*: 3 configs per run, 1 patched.
EXPECTED_LOGS = {"patched": 12, "unpatched": 20}
REDRAWS = (  # (tag, --dataset, --runs, --high) as in the Usage docstring of both aggregators
    ("mtbench", "MT-Bench", "R-063a1,R-063a2", "R-063h1,R-063h2"),
    ("gsm8k", "GSM8K", "R-063b1,R-063b2", "R-063h3,R-063h4"),
)
AGGREGATOR = "analysis/final_pareto.py"  # (e): the current aggregator, which drew report/fig_final_v3_*
V3 = "fig_final_v3_pareto"
# SHA256SUMS cannot list itself; README.md describes the snapshot and is not tested code.
UNLISTED_OK = {"SHA256SUMS", "README.md"}
# The delivered patched configs (the self-test perturbs their expectations).
BASE, AVDG16, STC = ("dflash_k8_rc1_pb4g8sw_cg2304", "dflash_k8_rc1_pb4g8sw_avdg16_cg2304",
                     "dflash_k8_rc1_pb4g8sw_stC_s512cg2560")


def _on(env, key):
    return env.get(key) == "1"


def _int(env, key):
    return int(env.get(key) or 0)


# (line prefix, does this env request the effect?, the record that shows it took effect). Values
# are parsed the way the FROZEN snapshots/r063/patches/ parse them (gdn_rc_boot.py, each patch's
# install()); infra/patches/ has moved on since (e.g. no async_conf), but these logs were written
# by the frozen code. A record is matched as a subset, so each listed field must echo the env.
# KV_SWA_AS_FULL=1 alone must show swa_promoted: the frozen kv_grouping.py silently ignores it
# without KV_GROUP_SIZE, and a request that did nothing is exactly what this check is for.
RULES = (
    ("[gdn_rc]", lambda e: _on(e, "GDN_RECORD_COMMIT"),
     lambda e: {"type": "gdn_rc_installed", "mode": "record_commit",
                "single_slot": _on(e, "GDN_RC_SINGLE_SLOT")}),
    ("[kv_grouping]", lambda e: _int(e, "KV_GROUP_SIZE") > 0,
     lambda e: {"type": "installed", "group_size": _int(e, "KV_GROUP_SIZE"),
                "swa_as_full": _on(e, "KV_SWA_AS_FULL")}),
    ("[kv_grouping]", lambda e: _on(e, "KV_SWA_AS_FULL"), lambda e: {"type": "swa_promoted"}),
    ("[prefill_batching]", lambda e: _int(e, "PREFILL_INTERVAL") > 1,
     lambda e: {"type": "installed", "N": _int(e, "PREFILL_INTERVAL")}),
    ("[av_ra]", lambda e: _on(e, "AV_REQUEST_AWARE"),
     lambda e: {"type": "request_aware_installed", "profile2d": _on(e, "AV_RA_PROFILE2D"),
                "min_reqs": _int(e, "AV_MIN_REQS"), "async_conf": _on(e, "AV_ASYNC_CONF"),
                "dual_graphs": _on(e, "AV_DUAL_GRAPHS"),
                "varlen_req_grid": _on(e, "AV_VARLEN_REQ_GRID")}),
)
# Every prefix the patches print on stderr; gdn_rc_boot prints only when importing a patch failed.
PREFIXES = ("[gdn_rc]", "[kv_grouping]", "[prefill_batching]", "[av_ra]", "[gdn_rc_boot]")


# --------------------------------------------------------------------------- SERVE_ENV, statically

def _literal(node, scope, resolve):
    """Value of an expression built only from constants, list/tuple/dict displays (with **
    spreads), dict(x), plain f-strings, one-generator dict comprehensions and names. Anything else
    raises, so no code from modal_app.py is ever executed."""
    def ev(n, s=scope):
        return _literal(n, s, resolve)
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return scope[node.id] if node.id in scope else resolve(node.id)
    if isinstance(node, (ast.List, ast.Tuple)) and not any(isinstance(e, ast.Starred) for e in node.elts):
        vals = [ev(e) for e in node.elts]
        return vals if isinstance(node, ast.List) else tuple(vals)
    if isinstance(node, ast.Dict):
        out = {}
        for k, v in zip(node.keys, node.values):
            if k is None:
                out.update(ev(v))  # {**x}
            else:
                out[ev(k)] = ev(v)
        return out
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "dict"
            and len(node.args) == 1 and not node.keywords):
        return dict(ev(node.args[0]))
    if isinstance(node, ast.JoinedStr) and all(
            isinstance(v, ast.Constant) or (v.conversion == -1 and v.format_spec is None) for v in node.values):
        return "".join(v.value if isinstance(v, ast.Constant) else format(ev(v.value)) for v in node.values)
    if isinstance(node, ast.DictComp) and len(node.generators) == 1:
        g = node.generators[0]
        if isinstance(g.target, ast.Name) and not g.ifs and not g.is_async:
            out = {}
            for x in ev(g.iter):
                inner = {**scope, g.target.id: x}
                out[ev(node.key, inner)] = ev(node.value, inner)
            return out
    raise ValueError(f"modal_app.py line {getattr(node, 'lineno', '?')}: {type(node).__name__} is "
                     "outside the literal subset this reader evaluates")


_MUTATORS = {"update", "setdefault", "pop", "popitem", "clear", "append", "extend", "insert",
             "remove", "sort", "reverse", "__setitem__", "__delitem__"}


def _writes(tree, name, definition):
    """Lines where `name` is rebound or its contents are changed (other than `definition`)."""
    def root(n):
        while isinstance(n, (ast.Subscript, ast.Attribute)):
            n = n.value
        return n.id if isinstance(n, ast.Name) else None
    lines = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and n.id == name and not isinstance(n.ctx, ast.Load) and n is not definition:
            lines.add(n.lineno)  # x = .., x |= .., for x in .., del x
        elif isinstance(n, (ast.Subscript, ast.Attribute)) and not isinstance(n.ctx, ast.Load) and root(n) == name:
            lines.add(n.lineno)  # x[k] = .., x[k][j] = .., del x[k]
        elif (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in _MUTATORS
              and root(n.func.value) == name):
            lines.add(n.lineno)  # x.update(..), x[k].pop(..)
    return sorted(lines)


def serve_env(src):
    """SERVE_ENV of modal_app.py without importing it (that needs modal and builds the image).
    Evaluates only the literal and the module-level names it references, and refuses if any of
    them is rebound or mutated anywhere in the file: the literal would then not be the env that
    sweep() gave the server (it passes dict(SERVE_ENV.get(name, {})))."""
    tree = ast.parse(src)
    defs = {}
    for node in tree.body:  # first module-level `NAME = value` per name
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            defs.setdefault(node.targets[0].id, node)
    used = set()

    def resolve(name, active):
        if name not in defs or name in active:
            raise ValueError(f"modal_app.py: {name} is not a module-level literal")
        used.add(name)
        return _literal(defs[name].value, {}, lambda n: resolve(n, active | {name}))

    env = resolve("SERVE_ENV", frozenset())
    for name in sorted(used):
        if lines := _writes(tree, name, defs[name].targets[0]):
            raise ValueError(f"modal_app.py: {name} is modified at line(s) {lines}, so its literal "
                             "is not what the server got")
    return env


# --------------------------------------------------------------------------- loading

def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def runs_on_disk():
    return tuple(sorted(p.name for p in RESULTS.glob("R-063*") if p.is_dir()))


def patch_hashes():
    return {p.name: _sha256(p)[:16] for p in sorted((SNAP / "patches").glob("*.py"))}


def snapshot_files():
    return {p.relative_to(SNAP).as_posix(): _sha256(p) for p in sorted(SNAP.rglob("*"))
            if p.is_file() and "__pycache__" not in p.parts}


def load_manifests(runs):
    return {r: json.loads((RESULTS / r / "manifest.json").read_text()) for r in runs}


def manifest_configs(manifests):
    return {r: m["args"]["configs"].split(",") for r, m in manifests.items()}


def read_markers(path):
    """The patch lines of one server log as (prefix, record) pairs; record is None unless the rest
    of the line is a JSON object. The prefix may sit anywhere in the line, so a line interleaved
    with other output still counts."""
    out = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            for p in PREFIXES:
                i = line.find(p)
                if i >= 0:
                    try:
                        rec = json.loads(line[i + len(p):])
                    except ValueError:
                        rec = None
                    out.append((p, rec if isinstance(rec, dict) else None))
                    break
    return out


def load_logs(runs):
    return {(r, p.name[:-len(".server.log")]): read_markers(p)
            for r in runs for p in sorted((RESULTS / r).glob("*.server.log"))}


# --------------------------------------------------------------------------- checks
# Each check returns (problems, summary, detail lines); no problems = OK.

def check_manifests(hashes, manifests, runs):
    """(a) hashes: {file: sha256[:16]} of snapshots/r063/patches/*.py; manifests: {run: dict}."""
    probs = [] if tuple(runs) == RUNS else [f"R-063 run dirs on disk {list(runs)} != expected {list(RUNS)}"]
    if not hashes:
        probs.append("snapshots/r063/patches/ has no .py files")
    details = []
    for run in runs:
        man = manifests[run]
        got = man.get("patches_sha256") or {}
        diff = [f"{run} {f}: manifest {got.get(f)} != snapshot {hashes.get(f)}"
                for f in sorted(set(got) | set(hashes)) if got.get(f) != hashes.get(f)]
        probs += diff
        details.append(f"{run}: {len(got)} patch hashes, {len(diff)} differ "
                       f"(manifest time {man.get('time')}, dataset {man.get('args', {}).get('dataset')})")
    return probs, (f"the {len(hashes)} files in snapshots/r063/patches/ hash (sha256[:16]) exactly to "
                   f"patches_sha256 in all {len(runs)} manifests ({' '.join(runs)})"), details


def check_sums(sums_text, files):
    """(b) files: {path relative to snapshots/r063/: sha256} of every snapshot file."""
    listed = {}
    for line in sums_text.splitlines():
        if line.strip():
            digest, name = line.split(None, 1)
            listed[name.lstrip("*").removeprefix("./")] = digest
    probs = [f"{n}: {'missing' if n not in files else 'sha256 differs from SHA256SUMS'}"
             for n, d in sorted(listed.items()) if files.get(n) != d]
    probs += [f"{n}: not listed in SHA256SUMS" for n in sorted(set(files) - set(listed) - UNLISTED_OK)]
    if not listed:
        probs.append("SHA256SUMS lists no files")
    return probs, (f"all {len(listed)} SHA256SUMS entries match; no unlisted files besides "
                   f"{', '.join(sorted(UNLISTED_OK))}"), []


def check_logs(env_by_config, logs, configs_by_run):
    """(c) logs: {(run, config): markers}; configs_by_run: {run: configs its manifest lists}."""
    probs, details, n = [], [], {"patched": 0, "unpatched": 0}
    for run, cfgs in sorted(configs_by_run.items()):  # every config that ran has a log, and only those
        have = {c for r, c in logs if r == run}
        probs += [f"{run}: no server log for manifest config {c}" for c in cfgs if c not in have]
        probs += [f"{run}: {c}.server.log is not a config in its manifest" for c in sorted(have - set(cfgs))]
    for (run, cfg), marks in sorted(logs.items()):
        env = env_by_config.get(cfg, {})  # sweep(): env = dict(SERVE_ENV.get(name, {}))
        wanted = {p for p, want, _ in RULES if want(env)}
        bad = []
        for p in PREFIXES:  # a patch nobody asked for must print nothing at all
            k = sum(q == p for q, _ in marks)
            if k and p not in wanted:
                bad.append(f"{k} unexpected {p} lines")
        for p, want, expect in RULES:
            exp = expect(env)
            same = [r for q, r in marks if q == p and r and r.get("type") == exp["type"]]
            if want(env) and not any(all(r.get(k) == v for k, v in exp.items()) for r in same):
                bad.append(f"no {p} line with {json.dumps(exp)}" + (f" (found {json.dumps(same[0])})" if same else ""))
            elif not want(env) and same and p in wanted:  # e.g. swa_promoted without KV_SWA_AS_FULL
                bad.append(f"{len(same)} unexpected {p} {exp['type']} lines")
        kind = "patched" if wanted else "unpatched"
        if bad:
            probs.append(f"{run}/{cfg}.server.log: " + "; ".join(bad))
        else:
            n[kind] += 1
        counts = ", ".join(f"{p} x{c}" for p in PREFIXES if (c := sum(q == p for q, _ in marks)))
        details.append(f"{run}/{cfg}: {kind}, env {' '.join(f'{k}={v}' for k, v in sorted(env.items())) or '{}'}"
                       f"; patch lines: {counts or 'none'}")
    if n != EXPECTED_LOGS:
        probs.append(f"consistent logs: {n['patched']} patched + {n['unpatched']} unpatched, expected "
                     f"{EXPECTED_LOGS['patched']} + {EXPECTED_LOGS['unpatched']}")
    return probs, (f"{len(logs)} server logs in {len(configs_by_run)} runs match SERVE_ENV of "
                   f"snapshots/r063/modal_app.py: {n['patched']} patched (each requested patch's install "
                   f"line present and echoing the env), {n['unpatched']} unpatched (0 patch lines); every "
                   f"manifest config has exactly one log"), details


def first_difference(new, ref, text=True):
    """None if the bytes are equal, else where they first differ."""
    if new is None:
        return "not written by the redraw"
    if new == ref:
        return None
    if not text:
        return f"{len(new)} vs {len(ref)} bytes"
    a, b = ref.split(b"\n"), new.split(b"\n")
    i = next((k for k, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    show = lambda ls: ls[i][:100].decode(errors="replace") if i < len(ls) else "<end of file>"  # noqa: E731
    return f"first difference at line {i + 1}: report {show(a)!r} vs redraw {show(b)!r}"


def redraw(python, script, tag, dataset, runs, high, out_dir):
    """(d) for one dataset: run the analysis into out_dir, compare with report/."""
    out = out_dir / f"fig_final_v2_pareto_{tag}.png"
    cmd = [str(python), "-B", str(ROOT / script), "--dataset", dataset, "--runs", runs, "--high", high,
           "-o", str(out)]
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=600)  # it reads ./results
    if p.returncode:
        return [f"{script} exited {p.returncode}: {p.stderr.strip()[-400:]}"], "", []
    probs, png = [], ""
    for ext in (".json", ".md", ".png"):
        new, ref = out.with_suffix(ext), ROOT / "report" / out.with_suffix(ext).name
        d = first_difference(new.read_bytes() if new.exists() else None, ref.read_bytes(), ext != ".png")
        if ext == ".png":  # informational only
            png = "png identical" if d is None else f"png differs ({d}; reported, not a failure)"
        elif d:
            probs.append(f"{ref.relative_to(ROOT)}: {d}")
    return probs, (f"{script} --dataset {dataset} --runs {runs} --high {high} reproduces "
                   f"report/fig_final_v2_pareto_{tag}.json and .md byte-for-byte; {png}"), []


def redraw_v3(python, tag, dataset, runs, high, out_dir, points=None):
    """(e) for one dataset: AGGREGATOR from results/, or with `points` from that points table alone, into
    out_dir; compared with report/fig_final_v3_pareto_<tag>.* (_points.csv only when drawn from results/)."""
    out = out_dir / f"{V3}_{tag}.png"
    cmd = [str(python), "-B", str(ROOT / AGGREGATOR), "--dataset", dataset, "--runs", runs, "--high", high,
           "-o", str(out)] + (["--points", str(points)] if points is not None else [])
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=600)  # it reads ./results
    if p.returncode:
        return [f"{AGGREGATOR} exited {p.returncode}: {p.stderr.strip()[-400:]}"], "", []
    probs, png = [], ""
    for ext in (".json", ".md", ".png") + (() if points is not None else ("_points.csv",)):
        name = f"{V3}_{tag}{ext}"
        new = out_dir / name
        d = first_difference(new.read_bytes() if new.exists() else None, (ROOT / "report" / name).read_bytes(),
                             ext != ".png")
        if ext == ".png":  # informational only, as in (d)
            png = "png identical" if d is None else f"png differs ({d}; reported, not a failure)"
        elif d:
            probs.append(f"report/{name}: {d}")
    src = f"the points table {Path(points).name}" if points is not None else "results/"
    made = "{.json,.md}" if points is not None else "{.json,.md,_points.csv}"
    return probs, f"{AGGREGATOR} from {src} reproduces report/{V3}_{tag}{made} byte-for-byte; {png}", []


# --------------------------------------------------------------------------- entry points

def run(a):
    failed, total = [], 0

    def report(cid, fn):
        nonlocal total
        total += 1
        try:
            probs, summary, details = fn()
        except Exception as e:  # a check that cannot run is a failed check, not a crash
            probs, summary, details = [f"could not run: {type(e).__name__}: {e}"], "", []
        if probs:
            failed.append(cid)
            more = f" (+{len(probs) - 1} more below)" if len(probs) > 1 else ""
            print(f"{TAG} FAIL {cid}: {probs[0]}{more}", flush=True)
            details = [f"- {x}" for x in probs[1:]] + (details if a.verbose else [])
        else:
            print(f"{TAG} OK   {cid}: {summary}", flush=True)
            details = details if a.verbose else []
        for line in details:
            print(f"{TAG}      {line}", flush=True)

    runs = runs_on_disk()
    report("a.manifests", lambda: check_manifests(patch_hashes(), load_manifests(runs), runs))
    report("b.sha256sums", lambda: check_sums((SNAP / "SHA256SUMS").read_text(), snapshot_files()))
    report("c.server_logs", lambda: check_logs(serve_env((SNAP / "modal_app.py").read_text()),
                                               load_logs(runs), manifest_configs(load_manifests(runs))))
    script = ROOT / a.pareto_script
    same = script.is_file() and script.read_bytes() == (SNAP / "final_pareto.py").read_bytes()
    print(f"{TAG} INFO d: redrawing with {a.pareto_script}: " + (
        "the frozen R-063 aggregator (byte-identical to snapshots/r063/final_pareto.py, which (b) checks)"
        if same else "NOT byte-identical to the frozen snapshots/r063/final_pareto.py, so (d) tests that "
        "script, not the aggregator that drew R-063"), flush=True)
    tmp = Path(tempfile.mkdtemp(prefix="verify_r063_"))
    n_before = len(failed)
    for tag, ds, rr, hh in REDRAWS:
        report(f"d.redraw.{tag}", functools.partial(redraw, a.python, a.pareto_script, tag, ds, rr, hh, tmp))
    for tag, ds, rr, hh in REDRAWS:
        report(f"e.v3.{tag}", functools.partial(redraw_v3, a.python, tag, ds, rr, hh, tmp / "v3_results"))
        report(f"e.v3.{tag}.points", functools.partial(redraw_v3, a.python, tag, ds, rr, hh, tmp / "v3_points",
                                                       points=ROOT / "report" / f"{V3}_{tag}_points.csv"))
    if len(failed) > n_before and any(tmp.iterdir()):  # keep what differs, for diffing
        print(f"{TAG} INFO d/e: redraw outputs kept in {tmp}", flush=True)
    else:
        shutil.rmtree(tmp, ignore_errors=True)
    if failed:
        print(f"{TAG} RESULT FAIL: {len(failed)}/{total} checks failed ({', '.join(failed)})")
        return 1
    print(f"{TAG} RESULT PASS: {total}/{total} checks OK")
    return 0


def self_test(python):
    """Positive controls (the real data passes) and negative controls (an in-memory copy with one
    perturbed hash or marker expectation, or a redraw that must not match, must FAIL, naming the
    perturbed item). Writes nothing outside a temporary directory."""
    try:
        runs = runs_on_disk()
        hashes, mans = patch_hashes(), load_manifests(runs)
        sums, files = (SNAP / "SHA256SUMS").read_text(), snapshot_files()
        src = (SNAP / "modal_app.py").read_text()
        env, logs, cfgs = serve_env(src), load_logs(runs), manifest_configs(mans)
        ref = (ROOT / "report" / "fig_final_v2_pareto_mtbench.json").read_bytes()
        points = (ROOT / "report" / f"{V3}_mtbench_points.csv").read_text()
    except Exception as e:
        print(f"{TAG} SELF-TEST FAIL load: {type(e).__name__}: {e}")
        return 1
    tmp = Path(tempfile.mkdtemp(prefix="verify_r063_selftest_"))

    def redrawn(fn, *args, **kw):  # problems of a (d)/(e) redraw into its own temporary directory
        try:
            return fn(*args, Path(tempfile.mkdtemp(dir=tmp)), **kw)[0]
        except Exception as e:
            return [f"could not run: {type(e).__name__}: {e}"]

    # (e)'s points path must really read the table it is given: one ok row's tok/s/gpu x 1.5
    rows = list(csv.reader(io.StringIO(points)))
    i_tps, i_st = rows[0].index("output_token_throughput"), rows[0].index("status")
    k = next(n for n, r in enumerate(rows[1:], 1) if r[i_st] == "ok" and r[i_tps])
    rows[k][i_tps] = repr(float(rows[k][i_tps]) * 1.5)
    bad_points = tmp / f"{V3}_mtbench_points.csv"
    with open(bad_points, "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(rows)

    def flip(h):  # change the last hex digit
        return h[:-1] + ("1" if h[-1] == "0" else "0")

    def env_with(cfg, change):  # copy of SERVE_ENV with one config's env changed
        e = copy.deepcopy(env)
        e[cfg] = change(dict(e.get(cfg, {})))
        return e

    def raises(fn):
        try:
            fn()
        except ValueError as e:
            return [str(e)]
        return []

    def diff(new):
        return [d] if (d := first_difference(new, ref)) else []

    m_flip = copy.deepcopy(mans)
    m_flip["R-063a1"]["patches_sha256"]["kv_grouping.py"] = flip(mans["R-063a1"]["patches_sha256"]["kv_grouping.py"])
    mid = len(ref) // 2
    controls = (  # (label, problems the check reported, should it fail?, text a failure must contain)
        ("a on the real data", check_manifests(hashes, mans, runs)[0], False, ""),
        ("a with R-063a1's kv_grouping.py hash flipped", check_manifests(hashes, m_flip, runs)[0], True,
         "R-063a1 kv_grouping.py"),
        ("a with an extra file in snapshots/r063/patches/",
         check_manifests({**hashes, "extra.py": "0" * 16}, mans, runs)[0], True, "extra.py"),
        ("b on the real data", check_sums(sums, files)[0], False, ""),
        ("b with modal_app.py's SHA256SUMS digest flipped",
         check_sums(sums.replace(files["modal_app.py"], flip(files["modal_app.py"])), files)[0], True,
         "modal_app.py"),
        ("c on the real data", check_logs(env, logs, cfgs)[0], False, ""),
        (f"c expecting AV_REQUEST_AWARE=1 for {BASE}",
         check_logs(env_with(BASE, lambda e: {**e, "AV_REQUEST_AWARE": "1"}), logs, cfgs)[0], True,
         "no [av_ra] line"),
        (f"c treating {AVDG16} as unpatched", check_logs(env_with(AVDG16, lambda e: {}), logs, cfgs)[0], True,
         "unexpected [gdn_rc] lines"),
        (f"c expecting KV_GROUP_SIZE=4 for {STC}",
         check_logs(env_with(STC, lambda e: {**e, "KV_GROUP_SIZE": "4"}), logs, cfgs)[0], True,
         '"group_size": 4'),
        ("c reader on a modal_app.py that mutates SERVE_ENV after its literal",
         raises(lambda: serve_env(src + "\nSERVE_ENV['baseline'] = {'GDN_RECORD_COMMIT': '1'}\n")), True,
         "SERVE_ENV is modified"),
        ("d comparison of identical bytes", diff(ref), False, ""),
        ("d comparison with one byte changed", diff(ref[:mid] + bytes([ref[mid] ^ 1]) + ref[mid + 1:]), True,
         "first difference"),
        # redraw() itself (subprocess, output names, report/ mapping): v3 drops R-063h1 baseline_noat_s512
        # c=512 and changed the tables, so it must not reproduce the v2 report
        (f"d redraw() with {AGGREGATOR} against report/fig_final_v2_*",
         redrawn(redraw, python, AGGREGATOR, *REDRAWS[0]), True, "report/fig_final_v2_pareto_mtbench"),
        ("e redraw from the delivered MT-Bench points table",
         redrawn(redraw_v3, python, *REDRAWS[0], points=ROOT / "report" / f"{V3}_mtbench_points.csv"), False, ""),
        ("e redraw from a points table with one row's tok/s/gpu x 1.5",
         redrawn(redraw_v3, python, *REDRAWS[0], points=bad_points), True, f"report/{V3}_mtbench"),
    )
    shutil.rmtree(tmp, ignore_errors=True)
    n_ok = 0
    for label, probs, should_fail, mention in controls:
        ok = bool(probs) == should_fail and (not should_fail or any(mention in p for p in probs))
        n_ok += ok
        print(f"{TAG} SELF-TEST {'OK  ' if ok else 'FAIL'} {label}: check reported "
              f"{'FAIL' if probs else 'OK'} ({(probs[0] if probs else 'no problems')[:160]})")
    verdict = "PASS" if n_ok == len(controls) else "FAIL"
    print(f"{TAG} SELF-TEST RESULT {verdict}: {n_ok}/{len(controls)} controls behaved as expected")
    return 0 if verdict == "PASS" else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true", help="run the controls instead of the checks")
    ap.add_argument("-v", "--verbose", action="store_true", help="one line per manifest and per server log")
    ap.add_argument("--python", type=Path, default=ROOT / ".venv" / "bin" / "python",
                    help="interpreter with matplotlib for (d) (default: %(default)s)")
    ap.add_argument("--pareto-script", default="snapshots/r063/final_pareto.py",
                    help="redraw script for (d), relative to the project root (default: the frozen "
                         "R-063 aggregator, %(default)s)")
    a = ap.parse_args()
    sys.exit(self_test(a.python) if a.self_test else run(a))


if __name__ == "__main__":
    main()
