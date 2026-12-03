"""Modal app for the Inco take-home (Day 1 checkpoint).

Entry points:
  modal run infra/modal_app.py::download_models                    # CPU-only: pull weights into a Volume
  modal run infra/modal_app.py::smoke --run-id <new id>            # H100: baseline vs DFlash quick check
  modal run infra/modal_app.py::sweep --run-id <new id> --configs ...   # H100: aiperf sweep -> Pareto data
  modal run infra/modal_app.py::loader_check --env-json '{"KV_SWA_AS_FULL": "1"}' --expect fail   # CPU

Design notes:
- The vLLM server and the client run in the *same* container and talk over
  localhost, so network latency never pollutes tok/s numbers.
- Model weights live in a Volume (downloaded once on a cheap CPU container).
- Every run writes logs + metrics to the `inco-results` Volume under
  /results/<run_id>/; pull them locally with `modal volume get`. run_id has no default in any
  entry point (REV-005 round 2): the old defaults named historical runs (R-003, R-004, R-012,
  R-013a, ...), so a call without --run-id overwrote their manifest and outputs.
"""

import json
import os
import shutil
import subprocess
import time
import urllib.request
import uuid
from pathlib import Path

import modal

VLLM_VERSION = "0.34.0"
TARGET = "Qwen/Qwen3.5-4B"
DRAFT = "z-lab/Qwen3.5-4B-DFlash"
# D-026: the HF commits R-063 loaded (results/R-063*/manifest.json "hf_snapshots"), pinned so a rerun
# cannot pick up a newer upload. Model-free drafters (ngram/suffix) have no weights to pin.
TARGET_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
DRAFT_REVISION = "9a1996ccf887b79ab3af4fcbf8c1d1f4b5658bcf"

app = modal.App("inco-spec")

hf_cache = modal.Volume.from_name("inco-hf-cache", create_if_missing=True)
results = modal.Volume.from_name("inco-results", create_if_missing=True)
VOLUMES = {"/cache/hf": hf_cache, "/results": results}

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .apt_install("git", "curl")
    .uv_pip_install(f"vllm=={VLLM_VERSION}", "huggingface_hub[hf_transfer]")
    .env({"HF_HOME": "/cache/hf", "HF_XET_HIGH_PERFORMANCE": "1"})
    # aiperf lives in its own venv so its deps can never perturb vLLM's.
    .run_commands(
        "python -m venv /opt/aiperf",
        "/opt/aiperf/bin/pip install --no-cache-dir aiperf==0.13.0",
    )
    # Nsight Systems CLI from the CUDA apt repo already configured in the base image;
    # symlink whatever version lands so the path is stable.
    .apt_install("cuda-nsight-systems-12-8")
    .run_commands(
        "ln -sf $(find /opt/nvidia /usr/local/cuda* -name nsys -type f -path '*bin*' "
        "| head -1) /usr/local/bin/nsys && nsys --version"
    )
    # R-008: read-only instrumentation hook for adaptive verification. Inert unless the
    # server process has AV_TRACE_PATH set (see _Server(env=...)).
    .add_local_file("infra/patches/av_instrument.py", "/opt/patches/av_instrument.py", copy=True)
    # C-002: request-aware verify cost model (inert unless AV_REQUEST_AWARE=1).
    .add_local_file("infra/patches/av_request_aware.py", "/opt/patches/av_request_aware.py", copy=True)
    # C-004: GDN record/commit (inert unless GDN_RECORD_COMMIT=1 / GDN_FORCE_TRITON=1).
    # A .pth file in site-packages imports gdn_rc_boot at every interpreter start (incl. vLLM's
    # spawned engine core). Not sitecustomize: that shadowed Modal's own and broke startup (R-013a).
    .add_local_file("infra/patches/gdn_record_commit.py", "/opt/patches/gdn_record_commit.py", copy=True)
    .add_local_file("infra/patches/gdn_rc_boot.py", "/opt/patches/gdn_rc_boot.py", copy=True)
    .add_local_file("infra/patches/stack_sampler.py", "/opt/patches/stack_sampler.py", copy=True)
    .add_local_file("infra/patches/prefill_batching.py", "/opt/patches/prefill_batching.py", copy=True)
    .add_local_file("infra/patches/kv_grouping.py", "/opt/patches/kv_grouping.py", copy=True)
    .add_local_file("infra/patches/dflash_causal.py", "/opt/patches/dflash_causal.py", copy=True)
    # C-024: AV's profiling transient in the extensible KV cache's reserve (inert unless AV_PROFILE_RESERVE=1)
    .add_local_file("infra/patches/av_profile_reserve.py", "/opt/patches/av_profile_reserve.py", copy=True)
    .env({"PYTHONPATH": "/opt/patches"})
    .run_commands(
        "python /opt/patches/av_instrument.py --apply",
        "python -c \"import site; open(site.getsitepackages()[0] + '/gdn_rc_hook.pth', 'w')"
        ".write('import gdn_rc_boot\\n')\"",
    )
)
AIPERF = "/opt/aiperf/bin/aiperf"

hf_secret = modal.Secret.from_name("huggingface")

# Small fixed prompt set for the smoke test (GSM8K-style math word problems).
SMOKE_PROMPTS = [
    "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?",
    "Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of babysitting. How much did she earn?",
    "Betty is saving money for a new wallet which costs $100. Betty has only half of the money she needs. Her parents decided to give her $15 for that purpose, and her grandparents twice as much as her parents. How much more money does Betty need to buy the wallet?",
    "James writes a 3-page letter to 2 different friends twice a week. How many pages does he write a year?",
    "Write a Python function that returns the n-th Fibonacci number using iteration, and explain its time complexity.",
    "Explain in a few paragraphs why the sky is blue.",
    "A robe takes 2 bolts of blue fiber and half that much white fiber. How many bolts in total does it take?",
    "Write a Python function to check whether a string is a palindrome, ignoring case and non-alphanumeric characters.",
]


@app.function(image=image, volumes=VOLUMES, secrets=[hf_secret], timeout=3600)
def download_models():
    """CPU-only: download target + draft weights (pinned revisions) into the hf-cache Volume."""
    from huggingface_hub import snapshot_download

    for repo, rev in ((TARGET, TARGET_REVISION), (DRAFT, DRAFT_REVISION)):
        t0 = time.time()
        path = snapshot_download(repo, revision=rev)
        print(f"{repo} -> {path} ({time.time() - t0:.0f}s)")
    hf_cache.commit()


def _wait_healthy(proc, port, timeout_s=900):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"vLLM server exited early with code {proc.returncode}")
        try:
            urllib.request.urlopen(f"http://localhost:{port}/health", timeout=2)
            return time.time() - t0
        except Exception:
            time.sleep(2)
    raise TimeoutError("vLLM server did not become healthy")


def _spec_metrics(port):
    """Return the vllm:spec_decode_* (and num_preemptions) counters from the Prometheus endpoint."""
    text = urllib.request.urlopen(f"http://localhost:{port}/metrics").read().decode()
    out = {}
    for line in text.splitlines():
        if line.startswith(("vllm:spec_decode", "vllm:num_preemptions")) and not line.startswith("#"):
            name, _, value = line.rpartition(" ")
            out[name] = float(value)
    return out


class _GaugeSampler:
    """Background thread: poll /metrics every `every` s for scheduler gauges (R-015+, D-012 C).
    Summarises running / waiting requests and KV-cache usage over one aiperf run."""
    GAUGES = ("vllm:num_requests_running", "vllm:num_requests_waiting", "vllm:kv_cache_usage_perc")

    def __init__(self, port, every=1.0):
        import threading
        self.port, self.every, self.samples = port, every, []
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            try:
                text = urllib.request.urlopen(f"http://localhost:{self.port}/metrics", timeout=5).read().decode()
                vals = {}
                for line in text.splitlines():
                    for g in self.GAUGES:
                        if line.startswith(g + "{") or line.startswith(g + " "):
                            vals[g] = vals.get(g, 0.0) + float(line.rpartition(" ")[2])
                vals["_t_ns"] = time.time_ns()
                self.samples.append(vals)
            except Exception:
                pass
            self._stop.wait(self.every)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join(timeout=10)

    def summary(self, window_ns=None):
        """window_ns=(start, end): only samples inside aiperf's profiling phase (review finding 11)."""
        import statistics
        samples = [s for s in self.samples
                   if window_ns is None or window_ns[0] <= s.get("_t_ns", 0) <= window_ns[1]]
        out = {"n_samples": len(samples)}
        for g in self.GAUGES:
            xs = [s[g] for s in samples if g in s]
            if xs:
                key = g.split(":")[1]
                busy = [x for x in xs if x > 0] or xs
                out[key] = {"max": max(xs), "p50_busy": statistics.median(busy)}
        return out


def _chat(port, prompt, max_tokens):
    body = json.dumps({
        "model": TARGET,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }).encode()
    req = urllib.request.Request(
        f"http://localhost:{port}/v1/chat/completions",
        data=body, headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    resp = json.loads(urllib.request.urlopen(req, timeout=600).read())
    dt = time.time() - t0
    return resp["usage"]["completion_tokens"], dt, resp["choices"][0]["message"]


def _run_config(name, extra_args, run_dir, max_tokens, port=8000):
    """Start a vLLM server with extra_args, run prompts sequentially (concurrency 1)."""
    # REV-005 round 2: the sweep's argv (COMMON_SERVE_ARGS: default gmu, pinned revisions), not the
    # Day-1 copy with --gpu-memory-utilization 0.90 and no revision (R-003 ran that one).
    cmd = _serve_argv(extra_args, port)
    log_path = run_dir / f"{name}.server.log"
    print(f"[{name}] launching: {' '.join(cmd)}")
    with open(log_path, "w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            startup_s = _wait_healthy(proc, port)
            print(f"[{name}] healthy after {startup_s:.0f}s")
            _chat(port, "Hello", 16)  # warmup
            m0 = _spec_metrics(port)
            per_req = []
            for p in SMOKE_PROMPTS:
                ntok, dt, msg = _chat(port, p, max_tokens)
                per_req.append({"tokens": ntok, "seconds": dt, "tok_per_s": ntok / dt,
                                "output_head": str(msg.get("content") or msg.get("reasoning_content") or "")[:200]})
            m1 = _spec_metrics(port)
        finally:
            proc.terminate()
            proc.wait(timeout=60)

    delta = {k: m1.get(k, 0) - m0.get(k, 0) for k in m1}
    tot_tok = sum(r["tokens"] for r in per_req)
    tot_s = sum(r["seconds"] for r in per_req)
    summary = {
        "config": name, "cmd": cmd, "startup_s": startup_s,
        "total_tokens": tot_tok, "total_seconds": tot_s,
        "tok_per_s_user_c1": tot_tok / tot_s,
        "spec_metrics_delta": delta, "per_request": per_req,
    }
    drafts = next((v for k, v in delta.items() if "num_drafts" in k), 0)
    accepted = next((v for k, v in delta.items() if "num_accepted_tokens" in k and "per_pos" not in k), 0)
    if drafts:
        # +1: each verify step also emits one token from the target itself
        summary["mean_accept_length"] = 1 + accepted / drafts
    (run_dir / f"{name}.summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[{name}] {summary['tok_per_s_user_c1']:.1f} tok/s/user @c=1, "
          f"accept_len={summary.get('mean_accept_length', 'n/a')}")
    return summary


@app.function(image=image, gpu="H100!", volumes=VOLUMES, secrets=[hf_secret], timeout=2400)
def smoke(run_id: str, block_size: int = 8, max_tokens: int = 512):
    """Day 1 checkpoint: does DFlash run in stock vLLM, and is acceptance sane?"""
    run_dir = Path("/results") / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(f"nvidia-smi > {run_dir}/nvidia-smi.txt; pip list 2>/dev/null | "
                   f"grep -iE 'vllm|torch|flashinfer|triton' > {run_dir}/versions.txt",
                   shell=True)

    out = {
        "baseline": _run_config("baseline", [], run_dir, max_tokens),
        "dflash": _run_config(f"dflash_k{block_size}", _dflash(block_size), run_dir, max_tokens),
    }
    out["speedup_c1"] = out["dflash"]["tok_per_s_user_c1"] / out["baseline"]["tok_per_s_user_c1"]
    (run_dir / "smoke.json").write_text(json.dumps(out, indent=2))
    results.commit()
    print(f"speedup @c=1: {out['speedup_c1']:.2f}x")
    return {k: (v if not isinstance(v, dict) else {kk: v.get(kk) for kk in
            ("tok_per_s_user_c1", "mean_accept_length", "startup_s")}) for k, v in out.items()}


# ---------------------------------------------------------------------------
# R-004+: aiperf concurrency sweep -> Pareto data
# ---------------------------------------------------------------------------

# Flags shared by every config so that the ONLY difference between curves is
# the speculative config.
COMMON_SERVE_ARGS = [
    "--max-model-len", "8192",
    # D-026: no --gpu-memory-utilization, i.e. 0.34.0's default (1.0 with the extensible KV cache,
    # config/cache.py resolved_gpu_memory_utilization). R-003..R-063 used 0.90: that capped every
    # server at 71.27 GiB, which cost every KV-limited point (upstream DFlash at c>=128, and our
    # table C on MT at c=512: KV usage p50 98.5%, 42-47 waiting in R-063h1/h2), and its headroom
    # silently absorbed two allocations made after KV sizing: C-018's record buffers (C-020 now
    # allocates them inside the measured budget) and upstream's adaptive-verification re-profile
    # in extend_kv_cache (C-024 counts it, R-064v4..v8).
    "--language-model-only",
    "--max-num-seqs", "256",     # default is 128; must cover the top of the sweep
    "--async-scheduling",        # explicit: hard-fails if unsupported -> direct evidence
    "--revision", TARGET_REVISION, "--tokenizer-revision", TARGET_REVISION,
]


def _dflash(k, cg_cap=None, **spec_extra):
    """DFlash with k drafted tokens (drafter pinned to DRAFT_REVISION). cg_cap raises the CUDA-graph
    capture cap; spec_extra adds speculative-config keys (e.g. enable_adaptive_verification=True)."""
    args = ["--speculative-config",
            json.dumps({"method": "dflash", "model": DRAFT, "revision": DRAFT_REVISION,
                        "num_speculative_tokens": k, **spec_extra})]
    if cg_cap:
        args += ["--max-cudagraph-capture-size", str(cg_cap)]
    return args


def _spec(method, k, cg_cap, **extra):
    """Non-DFlash drafters (ngram_gpu / suffix): no draft model (no revision); cg_cap = 256 * (1 + k)."""
    return ["--speculative-config", json.dumps({"method": method, "num_speculative_tokens": k, **extra}),
            "--max-cudagraph-capture-size", str(cg_cap)]


def _pb(n):
    """C-010: admit prefill every n-th step with vLLM's own cadence; the PREFILL_MIN_RUNNING gate in
    SERVE_ENV is all that is left of our patch (D-026; v1 = PREFILL_INTERVAL, snapshots/r063)."""
    return ["--prefill-schedule-interval", str(n)]


# R-029 (D-020): vLLM's static batch-size -> k table. For DFlash the drafter still drafts all 8
# tokens in one pass; the table only truncates how many the target verifies (k=0 skips the
# draft query pass). Ranges are by RUNNING batch size (inclusive).
ST_TABLES = {
    "stA": [[1, 32, 8], [33, 96, 4], [97, 256, 0]],    # R-004's best k per concurrency
    "stB": [[1, 48, 8], [49, 128, 4], [129, 256, 2]],
    "stC": [[1, 64, 8], [65, 256, 4]],
}
_RC1_ENV = {"GDN_RECORD_COMMIT": "1", "GDN_RC_SINGLE_SLOT": "1", "GDN_RC_SINGLE_SLOT_ALIGN": "1"}

SERVE_CONFIGS = {
    "baseline": [],
    "dflash_k8": _dflash(8),
    "dflash_k4": _dflash(4),
    "dflash_k16": _dflash(16),
    # R-006: raise the CUDA-graph capture cap so (1+k) * num_reqs stays inside it
    # up to max_num_seqs=256 (default cap is 512 tokens on H100).
    "dflash_k8_cg2304": _dflash(8, cg_cap=2304),   # 256 * 9
    "dflash_k4_cg1280": _dflash(4, cg_cap=1280),   # 256 * 5
    "dflash_k16_cg4352": _dflash(16, cg_cap=4352),  # 256 * 17
    # W1: upstream adaptive verification (docs say DSpark-only; code path looks generic).
    # From R-006b on, spec configs use cg_cap = 256 * (1 + k) so "lost CUDA graphs" never
    # confounds comparisons (D-011).
    # Both are upstream AV with no patch (UNPATCHED_CONFIGS). Under D-026's default gmu they are
    # expected to OOM at engine start like R-064v4..v6: the room torch gets after KV sizing does not
    # depend on our patches (C-024 review; R-064v8 runs the k8 one). k16 profiles tails of 6528 and
    # 8192 tokens. dflash_k8_av_cg2304_avpr is the k8 one with C-024 alone.
    "dflash_k8_av_cg2304": _dflash(8, cg_cap=2304, enable_adaptive_verification=True),
    "dflash_k16_av_cg4352": _dflash(16, cg_cap=4352, enable_adaptive_verification=True),
    # C-024 alone on otherwise-unpatched upstream DFlash + AV: same server args as dflash_k8_av_cg2304,
    # SERVE_ENV adds AV_PROFILE_RESERVE=1 and nothing else (pair with R-064v8; _check_tables).
    # Also C-002's single-variable control (dflash_k8_avfix_cg2304 = this + AV_REQUEST_AWARE=1).
    "dflash_k8_av_cg2304_avpr": _dflash(8, cg_cap=2304, enable_adaptive_verification=True),
    # C-002: dflash_k8_av_cg2304_avpr + AV_REQUEST_AWARE=1 (same server args; _check_tables). Its
    # control in R-008/R-009/R-009c, before C-024, was the unpatched dflash_k8_av_cg2304.
    "dflash_k8_avfix_cg2304": _dflash(8, cg_cap=2304, enable_adaptive_verification=True),
    # C-004 (D-012 step B): same server args as dflash_k8_cg2304; GDN verify path via SERVE_ENV.
    "dflash_k8_tri_cg2304": _dflash(8, cg_cap=2304),   # upstream Triton GDN MTP kernel
    "dflash_k8_rc_cg2304": _dflash(8, cg_cap=2304),    # ours: record + commit
    # R-013e: prefix caching off -> mamba_cache_mode "none" (no block-boundary checkpoints)
    "dflash_k8_tri_cg2304_nopc": _dflash(8, cg_cap=2304) + ["--no-enable-prefix-caching"],
    "dflash_k8_rc_cg2304_nopc": _dflash(8, cg_cap=2304) + ["--no-enable-prefix-caching"],
    # R-016: none-mode controls (prefix caching off everywhere, so only the GDN path differs)
    "baseline_nopc": ["--no-enable-prefix-caching"],
    "dflash_k8_cg2304_nopc": _dflash(8, cg_cap=2304) + ["--no-enable-prefix-caching"],  # upstream CUDA
    # C-005 (D-012 step C1): record/commit + ONE GDN state slot per request (none mode only)
    "dflash_k8_rc1_cg2304_nopc": _dflash(8, cg_cap=2304) + ["--no-enable-prefix-caching"],
    "dflash_k8_rc1h_cg2304_nopc": _dflash(8, cg_cap=2304) + ["--no-enable-prefix-caching"],  # R-017 A/B
    "dflash_k8_rc1u_cg2304_nopc": _dflash(8, cg_cap=2304) + ["--no-enable-prefix-caching"],  # R-020: old tile
    "dflash_k8_rc1f_cg2304_nopc": _dflash(8, cg_cap=2304) + ["--no-enable-prefix-caching"],  # R-020: fast tile
    # R-021d (C2): retain periodic mamba prefix-cache checkpoints every 576 tokens, so blocks
    # finished during DECODE become reusable (default 0 keeps only prompt replay boundaries).
    "dflash_k8_tri_cg2304_ret": _dflash(8, cg_cap=2304) + ["--prefix-cache-retention-interval", "576"],
    "dflash_k8_rc_cg2304_ret": _dflash(8, cg_cap=2304) + ["--prefix-cache-retention-interval", "576"],
    # C-007 (D-012 step C2): one GDN slot per request with prefix caching ON (mamba align mode)
    "dflash_k8_rc1_cg2304": _dflash(8, cg_cap=2304),
    "dflash_k8_rc1_cg2304_ret": _dflash(8, cg_cap=2304) + ["--prefix-cache-retention-interval", "576"],
    # R-025: raise max_num_seqs to 512 (single slot left ~56% of the KV pool idle at c=256).
    # The later --max-num-seqs overrides COMMON_SERVE_ARGS; CUDA-graph cap = 512 * (1+k).
    "baseline_s512": ["--max-num-seqs", "512"],
    "dflash_k8_cg4608_s512": _dflash(8, cg_cap=4608) + ["--max-num-seqs", "512"],
    "dflash_k8_rc1_cg4608_s512": _dflash(8, cg_cap=4608) + ["--max-num-seqs", "512"],
    # R-022d diagnosis of the 1% c=1 divergence in align + single slot
    "dflash_k8_rc1nb_cg2304": _dflash(8, cg_cap=2304),                              # no boundary write
    "dflash_k8_rc1sync_cg2304": _dflash(8, cg_cap=2304) + ["--no-async-scheduling"],  # sync scheduler
    # R-027 (D-018 b): single slot (memory side) x request-aware adaptive verification (compute
    # side). 2x2 with dflash_k8_cg2304 / dflash_k8_avfix_cg2304 / dflash_k8_rc1_cg2304. Both AV
    # configs here run C-024, so rc1avfix = rc1av + AV_REQUEST_AWARE=1 (_check_tables).
    "dflash_k8_rc1avfix_cg2304": _dflash(8, cg_cap=2304, enable_adaptive_verification=True),
    "dflash_k8_rc1av_cg2304": _dflash(8, cg_cap=2304, enable_adaptive_verification=True),  # upstream AV cost model
    # R-028 (C-008): commit launch batching A/B. dflash_k8_rc1_cg2304 now uses ONE commit
    # launch for all 24 GDN layers (GDN_RC_COMMIT_BATCHED defaults to 1); "loop" = the old
    # per-layer launches (what R-016..R-027 measured).
    "dflash_k8_rc1loop_cg2304": _dflash(8, cg_cap=2304),
    # R-029: static table, single slot (rc1) and upstream multi-slot
    **{f"dflash_k8_rc1_{t}_cg2304": _dflash(8, cg_cap=2304, num_speculative_tokens_per_batch_size=tab)
       for t, tab in ST_TABLES.items()},
    **{f"dflash_k8_{t}_cg2304": _dflash(8, cg_cap=2304, num_speculative_tokens_per_batch_size=tab)
       for t, tab in ST_TABLES.items()},
    # R-030 (B2 step 1): model-free drafters. ngram_gpu = prompt lookup (match the last 2-4 tokens
    # against the prompt+output so far); suffix = GPU suffix tree over this request AND a
    # cross-request corpus of finished responses ("nc" = corpus off, matches only within the
    # request -> no leakage from repeated benchmark prompts).
    "ngram_k4": _spec("ngram_gpu", 4, 1280, prompt_lookup_max=4, prompt_lookup_min=2),
    "ngram_k4_rc1": _spec("ngram_gpu", 4, 1280, prompt_lookup_max=4, prompt_lookup_min=2),
    "suffix_k8": _spec("suffix", 8, 2304),
    "suffix_k8_nc": _spec("suffix", 8, 2304, suffix_decoding_max_cached_requests=0),
    "suffix_k8_rc1": _spec("suffix", 8, 2304),
    # R-033: GDN prefill on the Triton backend instead of FlashInfer's CuTe-DSL kernel. R-031s/R-032:
    # in mixed (prefill + spec-decode) steps the GDN layers run eagerly between breakable-CUDA-graph
    # pieces and the FlashInfer prefill Python path is ~20% of the EngineCore main thread.
    "baseline_tp": ["--gdn-prefill-backend", "triton"],
    "dflash_k8_rc1_tp_cg2304": _dflash(8, cg_cap=2304) + ["--gdn-prefill-backend", "triton"],
    # R-036 (C-010): batched prefill admission (pbN = --prefill-schedule-interval N + env PREFILL_MIN_RUNNING)
    "baseline_pb4": _pb(4),
    "dflash_k8_rc1_pb2_cg2304": _dflash(8, cg_cap=2304) + _pb(2),
    "dflash_k8_rc1_pb4_cg2304": _dflash(8, cg_cap=2304) + _pb(4),
    "dflash_k8_rc1_pb8_cg2304": _dflash(8, cg_cap=2304) + _pb(8),
    # R-037: request a layer-outermost KV cache layout (VLLM_KV_CACHE_LAYOUT=LBHNC). With DFlash the
    # draft layers add page sizes, the default block-outermost layout then takes the "packed" grouping
    # path -> 38 KV cache groups (no-spec: 4), and the scheduler's per-group Python bookkeeping
    # costs 7-18 ms/step (R-031s). LBHNC is block-compact but not block-outermost.
    "dflash_k8_lbhnc_cg2304": _dflash(8, cg_cap=2304),
    "dflash_k8_rc1_lbhnc_cg2304": _dflash(8, cg_cap=2304),
    # R-038 (C-011): KV cache group size override (KV_GROUP_SIZE=8: the target's natural 24 GDN / 8 attn)
    "dflash_k8_rc1_g8_cg2304": _dflash(8, cg_cap=2304),
    "dflash_k8_rc1_g8lb_cg2304": _dflash(8, cg_cap=2304),
    "dflash_k8_rc1_pb4g8_cg2304": _dflash(8, cg_cap=2304) + _pb(4),
    # R-039: C-011 / C-010 correctness (retention 576 for the multi-turn checkpoint-reuse test)
    "dflash_k8_rc1_g8_cg2304_ret": _dflash(8, cg_cap=2304) + ["--prefix-cache-retention-interval", "576"],
    "dflash_k8_rc1_pb4g8_cg2304_ret": _dflash(8, cg_cap=2304) + ["--prefix-cache-retention-interval", "576"] + _pb(4),
    # R-040: re-evaluate the compute-side knobs on top of the CPU fixes (C-010 N=4 + C-011 G=8)
    "dflash_k8_rc1_pb4g8_stA_cg2304": _dflash(8, cg_cap=2304, num_speculative_tokens_per_batch_size=ST_TABLES["stA"]) + _pb(4),
    "dflash_k8_rc1_pb4g8_stC_cg2304": _dflash(8, cg_cap=2304, num_speculative_tokens_per_batch_size=ST_TABLES["stC"]) + _pb(4),
    "dflash_k8_rc1_pb4g8_avfix_cg2304": _dflash(8, cg_cap=2304, enable_adaptive_verification=True) + _pb(4),
    "dflash_k8_rc1_pb8g8_cg2304": _dflash(8, cg_cap=2304) + _pb(8),
    # R-041: max_num_seqs 512 on top of the CPU fixes (C-011 also gave +30% KV capacity)
    "dflash_k8_rc1_pb4g8_s512": _dflash(8, cg_cap=4608) + ["--max-num-seqs", "512"] + _pb(4),
    "dflash_k8_rc1_pb4g8_stC_s512": _dflash(8, cg_cap=4608, num_speculative_tokens_per_batch_size=[[1, 64, 8], [65, 512, 4]])
        + ["--max-num-seqs", "512"] + _pb(4),
    # R-043 (AV v3 / gate): C-002 v3 = per-R verify slope from self-timed dummy runs;
    # avnt = AV loaded but never trims (gate 10^6): isolates AV's structural cost from trimming.
    "dflash_k8_rc1_pb4g8_av3_cg2304": _dflash(8, cg_cap=2304, enable_adaptive_verification=True) + _pb(4),
    "dflash_k8_rc1_pb4g8_avnt_cg2304": _dflash(8, cg_cap=2304, enable_adaptive_verification=True) + _pb(4),
    "dflash_k8_rc1_pb4g8_avg48_cg2304": _dflash(8, cg_cap=2304, enable_adaptive_verification=True) + _pb(4),
    "dflash_k8_rc1_pb4g8_av3g48_cg2304": _dflash(8, cg_cap=2304, enable_adaptive_verification=True) + _pb(4),
    # R-044 (C-012, fourth wall): drafter SWA layers promoted to full-attention allocation so the
    # drafter's 6 layers form one KV bucket (sw = KV_SWA_AS_FULL=1).
    "dflash_k8_rc1_pb4g8sw_cg2304": _dflash(8, cg_cap=2304) + _pb(4),
    # REV-005 #1, A/B arm only: the config above + DFLASH_CAUSAL_FIX=0, i.e. it reproduces the R-063
    # drafter mask bug on the new code, so the pair differs in the mask alone (_check_tables).
    "dflash_k8_rc1_pb4g8sw_nofix_cg2304": _dflash(8, cg_cap=2304) + _pb(4),
    # REV-005 #3 / D-027, C-010 three-arm A/B on the C-012 base (_check_tables: one variable each):
    # g8sw = no prefill cadence at all (vLLM's default scheduling); ui4g8sw = vLLM's own
    # --prefill-schedule-interval 4 without our PREFILL_MIN_RUNNING gate (prefill_batching not
    # loaded); the base pb4g8sw = interval 4 + the gate (C-022).
    "dflash_k8_rc1_g8sw_cg2304": _dflash(8, cg_cap=2304),
    "dflash_k8_rc1_ui4g8sw_cg2304": _dflash(8, cg_cap=2304) + _pb(4),
    # R-046 (C-014): AV on the C-012 base; avc = non-blocking confidence D2H; avntc = C-014 + never trim
    "dflash_k8_rc1_pb4g8sw_avfix_cg2304": _dflash(8, cg_cap=2304, enable_adaptive_verification=True) + _pb(4),
    # removed in C-021: needs snapshots/r063 (C-014 ablations; AV_ASYNC_CONF is gone, see REMOVED_CONFIGS)
    "dflash_k8_rc1_pb4g8sw_avc_cg2304": _dflash(8, cg_cap=2304, enable_adaptive_verification=True) + _pb(4),
    "dflash_k8_rc1_pb4g8sw_avntc_cg2304": _dflash(8, cg_cap=2304, enable_adaptive_verification=True) + _pb(4),
    # R-048 (C-015): + uniform decode graphs next to AV's varlen graphs (d = C-015; R-048..R-063 ran
    # d = C-014 + C-015, reproduce those from snapshots/r063)
    "dflash_k8_rc1_pb4g8sw_avd_cg2304": _dflash(8, cg_cap=2304, enable_adaptive_verification=True) + _pb(4),
    "dflash_k8_rc1_pb4g8sw_avntd_cg2304": _dflash(8, cg_cap=2304, enable_adaptive_verification=True) + _pb(4),
    "dflash_k8_rc1_pb4g8sw_avdg16_cg2304": _dflash(8, cg_cap=2304, enable_adaptive_verification=True) + _pb(4),
    "dflash_k8_rc1_pb4g8sw_avdg16v_cg2304": _dflash(8, cg_cap=2304, enable_adaptive_verification=True) + _pb(4),  # + C-016
    "dflash_k8_rc1_pb4g8sw_cg2304_ret": _dflash(8, cg_cap=2304) + ["--prefix-cache-retention-interval", "576"] + _pb(4),
    "dflash_k8_rc1_pb4g8sw_s512": _dflash(8, cg_cap=4608) + ["--max-num-seqs", "512"] + _pb(4),
    "dflash_k8_rc1_pb4g8sw_stC_s512": _dflash(8, cg_cap=4608, num_speculative_tokens_per_batch_size=[[1, 64, 8], [65, 512, 4]])
        + ["--max-num-seqs", "512"] + _pb(4),
    # table C caps k at 4 above 64 requests, so no step needs more than 512 x 5 = 2560 tokens: a
    # 4608-token capture cap only buys ~4 GiB of unused graph memory (R-045: ~2.1 MB per token).
    "dflash_k8_rc1_pb4g8sw_stC_s512cg2560": _dflash(8, cg_cap=2560, num_speculative_tokens_per_batch_size=[[1, 64, 8], [65, 512, 4]])
        + ["--max-num-seqs", "512"] + _pb(4),
    # C-013 (LOSSY, opt-in): GDN recurrent state stored in bf16 instead of the model's fp32
    # (Qwen3.5 config sets mamba_ssm_dtype=float32). Halves the 24 GDN pages per request and the
    # state read/write traffic per decode step. Must be judged together with GSM8K accuracy.
    "baseline_ssm16": ["--mamba-ssm-cache-dtype", "bfloat16"],
    # R-056: is no-spec's per-process bistability at c=256 (R-055) caused by FlashInfer's startup autotune?
    "baseline_noat": ["--disable-flashinfer-autotune"],
    "baseline_noat_s512": ["--disable-flashinfer-autotune", "--max-num-seqs", "512"],
    "dflash_k8_rc1_pb4g8sw_ssm16_cg2304": _dflash(8, cg_cap=2304) + ["--mamba-ssm-cache-dtype", "bfloat16"] + _pb(4),
    "ngram_k4_cpu_old": ["--speculative-config", json.dumps(
        {"method": "ngram", "num_speculative_tokens": 4, "prompt_lookup_max": 4, "prompt_lookup_min": 2})],
}


# Per-config environment for the server process (patch toggles). D-026 migration: PREFILL_INTERVAL=N
# became --prefill-schedule-interval N (SERVE_CONFIGS) + PREFILL_MIN_RUNNING=32 (v1's default gate);
# AV_ASYNC_CONF (C-014) is gone; GDN_RC_MAX_REQS is derived from vLLM's config now.
# C-024: every patched AV config sets AV_PROFILE_RESERVE=1 (R-064v4..v6:
# dflash_k8_rc1_pb4g8sw_avdg16_cg2304 OOMed at engine start under the default gmu, and the room torch
# gets after KV sizing does not depend on the other patches). That includes dflash_k8_rc1av_cg2304
# (upstream AV cost model: C-024 changes the KV reserve, not the cost model), so the R-027 and C-002
# pairs differ in AV_REQUEST_AWARE alone. Not the upstream AV configs in UNPATCHED_CONFIGS, nor the
# REMOVED_CONFIGS entries. _check_tables enforces all of this.
SERVE_ENV = {
    "dflash_k8_avfix_cg2304": {"AV_REQUEST_AWARE": "1", "AV_PROFILE_RESERVE": "1"},
    # C-024 alone on upstream DFlash + AV: shows the fix on otherwise-unpatched upstream (pair with
    # R-064v8's dflash_k8_av_cg2304; _check_tables keeps the pair identical but for this variable)
    "dflash_k8_av_cg2304_avpr": {"AV_PROFILE_RESERVE": "1"},
    "dflash_k8_tri_cg2304": {"GDN_FORCE_TRITON": "1"},
    "dflash_k8_rc_cg2304": {"GDN_RECORD_COMMIT": "1"},
    "dflash_k8_tri_cg2304_nopc": {"GDN_FORCE_TRITON": "1"},
    "dflash_k8_rc_cg2304_nopc": {"GDN_RECORD_COMMIT": "1"},
    "dflash_k8_rc1_cg2304_nopc": {"GDN_RECORD_COMMIT": "1", "GDN_RC_SINGLE_SLOT": "1"},
    "dflash_k8_rc1h_cg2304_nopc": {"GDN_RECORD_COMMIT": "1", "GDN_RC_SINGLE_SLOT": "1", "GDN_RC_ROWS_HOST": "1"},
    "dflash_k8_rc1u_cg2304_nopc": {"GDN_RECORD_COMMIT": "1", "GDN_RC_SINGLE_SLOT": "1", "GDN_RC_TILE": "upstream"},
    "dflash_k8_rc1f_cg2304_nopc": {"GDN_RECORD_COMMIT": "1", "GDN_RC_SINGLE_SLOT": "1", "GDN_RC_TILE": "fast"},
    "dflash_k8_tri_cg2304_ret": {"GDN_FORCE_TRITON": "1"},
    "dflash_k8_rc_cg2304_ret": {"GDN_RECORD_COMMIT": "1"},
    "dflash_k8_rc1_cg2304": {"GDN_RECORD_COMMIT": "1", "GDN_RC_SINGLE_SLOT": "1", "GDN_RC_SINGLE_SLOT_ALIGN": "1"},
    "dflash_k8_rc1_cg2304_ret": {"GDN_RECORD_COMMIT": "1", "GDN_RC_SINGLE_SLOT": "1",
                                 "GDN_RC_SINGLE_SLOT_ALIGN": "1"},
    "dflash_k8_rc1_cg4608_s512": {"GDN_RECORD_COMMIT": "1", "GDN_RC_SINGLE_SLOT": "1",
                                  "GDN_RC_SINGLE_SLOT_ALIGN": "1"},
    "dflash_k8_rc1nb_cg2304": {"GDN_RECORD_COMMIT": "1", "GDN_RC_SINGLE_SLOT": "1",
                               "GDN_RC_SINGLE_SLOT_ALIGN": "1", "GDN_RC_NO_BOUNDARY": "1"},
    "dflash_k8_rc1sync_cg2304": {"GDN_RECORD_COMMIT": "1", "GDN_RC_SINGLE_SLOT": "1",
                                 "GDN_RC_SINGLE_SLOT_ALIGN": "1"},
    **{f"dflash_k8_rc1_{t}_cg2304": dict(_RC1_ENV) for t in ST_TABLES},
    "ngram_k4_rc1": dict(_RC1_ENV),
    "dflash_k8_rc1_tp_cg2304": dict(_RC1_ENV),
    "baseline_pb4": {"PREFILL_MIN_RUNNING": "32"},
    "dflash_k8_lbhnc_cg2304": {"VLLM_KV_CACHE_LAYOUT": "LBHNC"},
    "dflash_k8_rc1_g8_cg2304": {**_RC1_ENV, "KV_GROUP_SIZE": "8"},
    "dflash_k8_rc1_g8lb_cg2304": {**_RC1_ENV, "KV_GROUP_SIZE": "8", "VLLM_KV_CACHE_LAYOUT": "LBHNC"},
    "dflash_k8_rc1_pb4g8_cg2304": {**_RC1_ENV, "KV_GROUP_SIZE": "8", "PREFILL_MIN_RUNNING": "32"},
    "dflash_k8_rc1_g8_cg2304_ret": {**_RC1_ENV, "KV_GROUP_SIZE": "8"},
    "dflash_k8_rc1_pb4g8_stA_cg2304": {**_RC1_ENV, "KV_GROUP_SIZE": "8", "PREFILL_MIN_RUNNING": "32"},
    "dflash_k8_rc1_pb4g8_stC_cg2304": {**_RC1_ENV, "KV_GROUP_SIZE": "8", "PREFILL_MIN_RUNNING": "32"},
    "dflash_k8_rc1_pb4g8_avfix_cg2304": {**_RC1_ENV, "KV_GROUP_SIZE": "8", "PREFILL_MIN_RUNNING": "32",
                                         "AV_REQUEST_AWARE": "1", "AV_PROFILE_RESERVE": "1"},
    "dflash_k8_rc1_pb8g8_cg2304": {**_RC1_ENV, "KV_GROUP_SIZE": "8", "PREFILL_MIN_RUNNING": "32"},
    "dflash_k8_rc1_pb4g8_s512": {**_RC1_ENV, "KV_GROUP_SIZE": "8", "PREFILL_MIN_RUNNING": "32"},
    "dflash_k8_rc1_pb4g8_stC_s512": {**_RC1_ENV, "KV_GROUP_SIZE": "8", "PREFILL_MIN_RUNNING": "32"},
    "dflash_k8_rc1_pb4g8_cg2304_ret": {**_RC1_ENV, "KV_GROUP_SIZE": "8", "PREFILL_MIN_RUNNING": "32"},
    "dflash_k8_rc1_pb4g8_av3_cg2304": {**_RC1_ENV, "KV_GROUP_SIZE": "8", "PREFILL_MIN_RUNNING": "32", "AV_REQUEST_AWARE": "1", "AV_RA_PROFILE2D": "1", "AV_PROFILE_RESERVE": "1"},
    "dflash_k8_rc1_pb4g8_avnt_cg2304": {**_RC1_ENV, "KV_GROUP_SIZE": "8", "PREFILL_MIN_RUNNING": "32", "AV_REQUEST_AWARE": "1", "AV_MIN_REQS": "1000000", "AV_PROFILE_RESERVE": "1"},
    "dflash_k8_rc1_pb4g8_avg48_cg2304": {**_RC1_ENV, "KV_GROUP_SIZE": "8", "PREFILL_MIN_RUNNING": "32", "AV_REQUEST_AWARE": "1", "AV_MIN_REQS": "48", "AV_PROFILE_RESERVE": "1"},
    "dflash_k8_rc1_pb4g8_av3g48_cg2304": {**_RC1_ENV, "KV_GROUP_SIZE": "8", "PREFILL_MIN_RUNNING": "32", "AV_REQUEST_AWARE": "1", "AV_RA_PROFILE2D": "1",
                                          "AV_MIN_REQS": "48", "AV_PROFILE_RESERVE": "1"},
    "dflash_k8_rc1_pb4g8sw_ssm16_cg2304": {**_RC1_ENV, "KV_GROUP_SIZE": "8", "PREFILL_MIN_RUNNING": "32",
                                           "KV_SWA_AS_FULL": "1"},
    "dflash_k8_rc1_pb4g8sw_avd_cg2304": {**_RC1_ENV, "KV_GROUP_SIZE": "8", "PREFILL_MIN_RUNNING": "32", "KV_SWA_AS_FULL": "1", "AV_REQUEST_AWARE": "1", "AV_DUAL_GRAPHS": "1", "AV_PROFILE_RESERVE": "1"},
    "dflash_k8_rc1_pb4g8sw_avntd_cg2304": {**_RC1_ENV, "KV_GROUP_SIZE": "8", "PREFILL_MIN_RUNNING": "32", "KV_SWA_AS_FULL": "1", "AV_REQUEST_AWARE": "1", "AV_DUAL_GRAPHS": "1", "AV_MIN_REQS": "1000000", "AV_PROFILE_RESERVE": "1"},
    "dflash_k8_rc1_pb4g8sw_avdg16v_cg2304": {**_RC1_ENV, "KV_GROUP_SIZE": "8", "PREFILL_MIN_RUNNING": "32", "KV_SWA_AS_FULL": "1", "AV_REQUEST_AWARE": "1", "AV_DUAL_GRAPHS": "1", "AV_MIN_REQS": "16", "AV_VARLEN_REQ_GRID": "1", "AV_PROFILE_RESERVE": "1"},
    "dflash_k8_rc1_pb4g8sw_avdg16_cg2304": {**_RC1_ENV, "KV_GROUP_SIZE": "8", "PREFILL_MIN_RUNNING": "32", "KV_SWA_AS_FULL": "1", "AV_REQUEST_AWARE": "1", "AV_DUAL_GRAPHS": "1", "AV_MIN_REQS": "16", "AV_PROFILE_RESERVE": "1"},
    "dflash_k8_rc1_pb4g8sw_avfix_cg2304": {**_RC1_ENV, "KV_GROUP_SIZE": "8", "PREFILL_MIN_RUNNING": "32", "KV_SWA_AS_FULL": "1", "AV_REQUEST_AWARE": "1", "AV_PROFILE_RESERVE": "1"},
    # removed in C-021: needs snapshots/r063 (both had AV_ASYNC_CONF=1; see REMOVED_CONFIGS)
    "dflash_k8_rc1_pb4g8sw_avc_cg2304": {**_RC1_ENV, "KV_GROUP_SIZE": "8", "PREFILL_MIN_RUNNING": "32", "KV_SWA_AS_FULL": "1", "AV_REQUEST_AWARE": "1"},
    "dflash_k8_rc1_pb4g8sw_avntc_cg2304": {**_RC1_ENV, "KV_GROUP_SIZE": "8", "PREFILL_MIN_RUNNING": "32", "KV_SWA_AS_FULL": "1", "AV_REQUEST_AWARE": "1", "AV_MIN_REQS": "1000000"},
    "dflash_k8_rc1_pb4g8sw_cg2304": {**_RC1_ENV, "KV_GROUP_SIZE": "8", "PREFILL_MIN_RUNNING": "32", "KV_SWA_AS_FULL": "1"},
    # A/B arm only (REV-005 #1): R-063's drafter mask bug on the new code
    "dflash_k8_rc1_pb4g8sw_nofix_cg2304": {**_RC1_ENV, "KV_GROUP_SIZE": "8", "PREFILL_MIN_RUNNING": "32", "KV_SWA_AS_FULL": "1",
                                           "DFLASH_CAUSAL_FIX": "0"},
    # C-010 three-arm A/B (D-027): the base above without the PREFILL_MIN_RUNNING gate
    "dflash_k8_rc1_g8sw_cg2304": {**_RC1_ENV, "KV_GROUP_SIZE": "8", "KV_SWA_AS_FULL": "1"},
    "dflash_k8_rc1_ui4g8sw_cg2304": {**_RC1_ENV, "KV_GROUP_SIZE": "8", "KV_SWA_AS_FULL": "1"},
    "dflash_k8_rc1_pb4g8sw_cg2304_ret": {**_RC1_ENV, "KV_GROUP_SIZE": "8", "PREFILL_MIN_RUNNING": "32", "KV_SWA_AS_FULL": "1"},
    "dflash_k8_rc1_pb4g8sw_s512": {**_RC1_ENV, "KV_GROUP_SIZE": "8", "PREFILL_MIN_RUNNING": "32", "KV_SWA_AS_FULL": "1"},
    "dflash_k8_rc1_pb4g8sw_stC_s512cg2560": {**_RC1_ENV, "KV_GROUP_SIZE": "8", "PREFILL_MIN_RUNNING": "32", "KV_SWA_AS_FULL": "1"},
    "dflash_k8_rc1_pb4g8sw_stC_s512": {**_RC1_ENV, "KV_GROUP_SIZE": "8", "PREFILL_MIN_RUNNING": "32", "KV_SWA_AS_FULL": "1"},
    "dflash_k8_rc1_lbhnc_cg2304": {**_RC1_ENV, "VLLM_KV_CACHE_LAYOUT": "LBHNC"},
    "dflash_k8_rc1_pb2_cg2304": {**_RC1_ENV, "PREFILL_MIN_RUNNING": "32"},
    "dflash_k8_rc1_pb4_cg2304": {**_RC1_ENV, "PREFILL_MIN_RUNNING": "32"},
    "dflash_k8_rc1_pb8_cg2304": {**_RC1_ENV, "PREFILL_MIN_RUNNING": "32"},
    "suffix_k8_rc1": dict(_RC1_ENV),
    "dflash_k8_rc1loop_cg2304": {"GDN_RECORD_COMMIT": "1", "GDN_RC_SINGLE_SLOT": "1",
                                 "GDN_RC_SINGLE_SLOT_ALIGN": "1", "GDN_RC_COMMIT_BATCHED": "0"},
    "dflash_k8_rc1avfix_cg2304": {"GDN_RECORD_COMMIT": "1", "GDN_RC_SINGLE_SLOT": "1",
                                  "GDN_RC_SINGLE_SLOT_ALIGN": "1", "AV_REQUEST_AWARE": "1", "AV_PROFILE_RESERVE": "1"},
    "dflash_k8_rc1av_cg2304": {"GDN_RECORD_COMMIT": "1", "GDN_RC_SINGLE_SLOT": "1",
                               "GDN_RC_SINGLE_SLOT_ALIGN": "1", "AV_PROFILE_RESERVE": "1"},
}

# D-030 (C3b-lite, deferred GDN commit; docs/c3b_plan.md): each arm = its base config + C3b variables
# only (_check_tables). *_c3bchk = + the shadow self-check every 25 steps (diagnostic, P2 lifecycle).
C3B_ARMS = {
    "dflash_k8_rc1_pb4g8sw_c3b_cg2304": ("dflash_k8_rc1_pb4g8sw_cg2304", {"GDN_RC_C3B": "1"}),
    "dflash_k8_rc1_pb4g8sw_c3bchk_cg2304": ("dflash_k8_rc1_pb4g8sw_cg2304", {"GDN_RC_C3B": "1", "GDN_RC_C3B_CHECK": "25"}),
    "dflash_k8_rc1_pb4g8sw_avdg16_c3b_cg2304": ("dflash_k8_rc1_pb4g8sw_avdg16_cg2304", {"GDN_RC_C3B": "1"}),
    "dflash_k8_rc1_pb4g8sw_avdg16_c3bchk_cg2304": ("dflash_k8_rc1_pb4g8sw_avdg16_cg2304",
                                                   {"GDN_RC_C3B": "1", "GDN_RC_C3B_CHECK": "25"}),
    "dflash_k8_rc1_pb4g8sw_stC_c3b_s512": ("dflash_k8_rc1_pb4g8sw_stC_s512", {"GDN_RC_C3B": "1"}),
    "dflash_k8_rc1_pb4g8sw_stC_c3bchk_s512": ("dflash_k8_rc1_pb4g8sw_stC_s512", {"GDN_RC_C3B": "1", "GDN_RC_C3B_CHECK": "25"}),
    "dflash_k8_rc1_pb4g8sw_c3b_cg2304_ret": ("dflash_k8_rc1_pb4g8sw_cg2304_ret", {"GDN_RC_C3B": "1"}),
}
for _arm, (_base, _extra) in C3B_ARMS.items():
    SERVE_CONFIGS[_arm] = list(SERVE_CONFIGS[_base])
    SERVE_ENV[_arm] = {**SERVE_ENV[_base], **_extra}

# D-026: configs that deliberately run upstream vLLM with no patch variable (no-spec baselines,
# upstream DFlash / AV / static tables, model-free drafters). _serve_env() returns {} only for these,
# so a patched config that is new or lost its SERVE_ENV entry can no longer run as upstream.
UNPATCHED_CONFIGS = frozenset({
    "baseline", "baseline_nopc", "baseline_s512", "baseline_tp", "baseline_ssm16", "baseline_noat",
    "baseline_noat_s512",
    "dflash_k8", "dflash_k4", "dflash_k16", "dflash_k8_cg2304", "dflash_k4_cg1280", "dflash_k16_cg4352",
    "dflash_k8_av_cg2304", "dflash_k16_av_cg4352", "dflash_k8_cg2304_nopc", "dflash_k8_cg4608_s512",
    "dflash_k8_stA_cg2304", "dflash_k8_stB_cg2304", "dflash_k8_stC_cg2304",
    "ngram_k4", "ngram_k4_cpu_old", "suffix_k8", "suffix_k8_nc",
})
# removed in C-021: needs snapshots/r063. These names are C-014 ablations (avc = avfix + AV_ASYNC_CONF,
# avntc = C-014 + never trim); with AV_ASYNC_CONF gone they would measure another system under the
# old name, so _serve_env() refuses them.
REMOVED_CONFIGS = frozenset({"dflash_k8_rc1_pb4g8sw_avc_cg2304", "dflash_k8_rc1_pb4g8sw_avntc_cg2304"})


def _check_tables():
    """Table consistency, checked at import (so `modal run` fails locally, before any container)."""
    bad = [f"SERVE_ENV[{n!r}] has no SERVE_CONFIGS entry" for n in SERVE_ENV if n not in SERVE_CONFIGS]
    bad += [f"{n!r} in UNPATCHED_CONFIGS/REMOVED_CONFIGS is not a config"
            for n in UNPATCHED_CONFIGS | REMOVED_CONFIGS if n not in SERVE_CONFIGS]
    bad += [f"{n!r} is in UNPATCHED_CONFIGS but has a SERVE_ENV entry" for n in UNPATCHED_CONFIGS & SERVE_ENV.keys()]
    # The one env/args dependency nothing downstream catches: model_runner always imports
    # adaptive_verification, so av_request_aware installs (and logs its marker) with AV on or off.
    for n, e in SERVE_ENV.items():
        args = SERVE_CONFIGS.get(n, [])
        spec = next((json.loads(args[i + 1]) for i, a in enumerate(args[:-1]) if a == "--speculative-config"), {})
        av = bool(spec.get("enable_adaptive_verification"))
        if e.get("AV_REQUEST_AWARE") == "1" and not av:
            bad.append(f"{n!r}: AV_REQUEST_AWARE=1 but adaptive verification is off")
        # C-024 with AV off would only fail at runtime (no "measured" line); catch it before any container.
        if e.get("AV_PROFILE_RESERVE") == "1" and not av:
            bad.append(f"{n!r}: AV_PROFILE_RESERVE=1 but adaptive verification is off")
        # C-024 review: a patched AV config without C-024 would only fail on the GPU, with R-064v6's OOM
        # about a minute after "Extended KV cache". Upstream AV stays in UNPATCHED_CONFIGS.
        if av and n not in REMOVED_CONFIGS and e.get("AV_PROFILE_RESERVE") != "1":
            bad.append(f"{n!r}: adaptive verification without AV_PROFILE_RESERVE=1 (C-024)")
        # ... nor would C-024 measure anything without the extensible KV cache (these flags turn it off,
        # vllm/config/vllm.py:3203-3211) or without CUDA graphs; the marker check would fail after startup.
        flags = {a.split("=", 1)[0].replace("_", "-") for a in (*COMMON_SERVE_ARGS, *args) if a.startswith("--")}
        off = sorted(flags & {"--enforce-eager", "--no-enable-extensible-kv-cache", "--kv-cache-memory-bytes",
                              "--num-gpu-blocks-override"})
        if e.get("AV_PROFILE_RESERVE") == "1" and off:
            bad.append(f"{n!r}: AV_PROFILE_RESERVE=1 with {', '.join(off)}: no measured KV sizing to reserve in")
    # REV-005 #1: the mask-only A/B arm may differ from its base in DFLASH_CAUSAL_FIX=0 alone.
    arm, base = "dflash_k8_rc1_pb4g8sw_nofix_cg2304", "dflash_k8_rc1_pb4g8sw_cg2304"
    if (SERVE_CONFIGS.get(arm) != SERVE_CONFIGS.get(base)
            or SERVE_ENV.get(arm) != {**SERVE_ENV.get(base, {}), "DFLASH_CAUSAL_FIX": "0"}):
        bad.append(f"{arm!r} is not {base!r} + DFLASH_CAUSAL_FIX=0")
    # REV-005 #3 / D-027: the C-010 arms differ from the base in one variable each.
    base_env = {k: v for k, v in SERVE_ENV.get(base, {}).items() if k != "PREFILL_MIN_RUNNING"}
    ui4, none = "dflash_k8_rc1_ui4g8sw_cg2304", "dflash_k8_rc1_g8sw_cg2304"
    if SERVE_CONFIGS.get(ui4) != SERVE_CONFIGS.get(base) or SERVE_ENV.get(ui4) != base_env:
        bad.append(f"{ui4!r} is not {base!r} without PREFILL_MIN_RUNNING")
    base_args = list(SERVE_CONFIGS.get(base, []))
    cadence = ["--prefill-schedule-interval", "4"]
    i = next((j for j in range(len(base_args) - 1) if base_args[j:j + 2] == cadence), None)
    if (i is None or SERVE_CONFIGS.get(none) != base_args[:i] + base_args[i + 2:]
            or SERVE_ENV.get(none) != base_env):
        bad.append(f"{none!r} is not {base!r} without --prefill-schedule-interval 4 and PREFILL_MIN_RUNNING")
    # C-024 demo: unpatched upstream DFlash + AV, and the same server with AV_PROFILE_RESERVE=1 alone.
    demo, upstream = "dflash_k8_av_cg2304_avpr", "dflash_k8_av_cg2304"
    if (SERVE_CONFIGS.get(demo) != SERVE_CONFIGS.get(upstream) or upstream not in UNPATCHED_CONFIGS
            or SERVE_ENV.get(demo) != {"AV_PROFILE_RESERVE": "1"}):
        bad.append(f"{demo!r} is not the unpatched {upstream!r} + AV_PROFILE_RESERVE=1")
    # C-024 review: the C-002 (R-008/R-009) and R-027 A/B pairs differ in AV_REQUEST_AWARE=1 alone.
    for fix, ctrl in (("dflash_k8_avfix_cg2304", demo), ("dflash_k8_rc1avfix_cg2304", "dflash_k8_rc1av_cg2304")):
        if (SERVE_CONFIGS.get(fix) != SERVE_CONFIGS.get(ctrl) or ctrl not in SERVE_ENV
                or "AV_REQUEST_AWARE" in SERVE_ENV[ctrl]
                or SERVE_ENV.get(fix) != {**SERVE_ENV[ctrl], "AV_REQUEST_AWARE": "1"}):
            bad.append(f"{fix!r} is not {ctrl!r} + AV_REQUEST_AWARE=1")
    # D-030: every C3b arm is its base + C3b variables only; C3b needs the align single slot.
    for arm, (b0, extra) in C3B_ARMS.items():
        if SERVE_CONFIGS.get(arm) != SERVE_CONFIGS.get(b0) or SERVE_ENV.get(arm) != {**SERVE_ENV.get(b0, {}), **extra}:
            bad.append(f"{arm!r} is not {b0!r} + {extra}")
        if any(k for k in SERVE_ENV.get(arm, {}) if k.startswith("GDN_RC_C3B") and k not in extra):
            bad.append(f"{arm!r}: its base already sets a GDN_RC_C3B* variable")
    for n, e in SERVE_ENV.items():
        if e.get("GDN_RC_C3B") == "1" and not (e.get("GDN_RC_SINGLE_SLOT_ALIGN") == "1"
                                               and "--no-enable-prefix-caching" not in SERVE_CONFIGS.get(n, [])):
            bad.append(f"{n!r}: GDN_RC_C3B=1 needs align single slot (GDN_RC_SINGLE_SLOT_ALIGN=1, prefix caching on)")
    if bad:
        raise RuntimeError("config tables: " + "; ".join(sorted(bad)))


_check_tables()


def _serve_env(name):
    """A copy of the patch environment of config `name`. Fails closed: a removed config, or a
    config that is neither in SERVE_ENV nor declared unpatched, raises instead of silently running
    as unpatched upstream."""
    if name not in SERVE_CONFIGS:
        raise KeyError(f"unknown config {name!r}")
    if name in REMOVED_CONFIGS:
        raise ValueError(f"{name}: removed in C-021, reproduce its runs from snapshots/r063")
    if name in SERVE_ENV:
        return dict(SERVE_ENV[name])
    if name in UNPATCHED_CONFIGS:
        return {}
    raise KeyError(f"{name}: no SERVE_ENV entry and not in UNPATCHED_CONFIGS")


# D-026: what each patch prints (stderr -> server log) once its hook is in place. The env rules in
# _requested_patches() mirror infra/patches/gdn_rc_boot.py (and av_request_aware.install for av_ra)
# on purpose instead of importing them, so the log check stays an independent oracle.
_PATCH_MARKERS = {
    "gdn_rc": '"type": "gdn_rc_installed"',
    "kv_grouping": '"type": "installed"',
    "dflash_causal": '"type": "installed"',
    "prefill_batching": '"type": "installed"',
    "av_ra": '"type": "request_aware_installed"',
    "av_profile_reserve": '"type": "installed"',
}


def _requested_patches(env):
    """Log prefixes whose installed marker must be in the server log for this env."""
    def on(k):
        return env.get(k, "") == "1"

    def positive(k):
        return int(env.get(k) or 0) > 0

    return [p for p, want in (("gdn_rc", on("GDN_RECORD_COMMIT") or on("GDN_FORCE_TRITON")),
                              ("kv_grouping", positive("KV_GROUP_SIZE")),
                              # DFLASH_CAUSAL_FIX=0 (A/B arm): C-012 without the fix -> no lines at all
                              ("dflash_causal", on("KV_SWA_AS_FULL") and env.get("DFLASH_CAUSAL_FIX", "") != "0"),
                              ("prefill_batching", positive("PREFILL_MIN_RUNNING")),
                              ("av_ra", on("AV_REQUEST_AWARE")),
                              ("av_profile_reserve", on("AV_PROFILE_RESERVE"))) if want]


# REV-005 #1: what dflash_causal's "check" line must show for DRAFT@DRAFT_REVISION, whose 6 layers are
# 5 sliding-window (causal) + 1 full attention (non-causal; results/REV-005/drafter_config.log).
_DFLASH_CAUSAL_COUNTS = {"causal_true": 5, "causal_false": 1, "layers": 6}


def _patch_records(lines, prefix):
    """The JSON records of the '[prefix] {json}' lines (None for a line that does not parse). The
    prefix may sit mid-line: a tqdm bar can precede it."""
    dec, tag, out = json.JSONDecoder(), f"[{prefix}] ", []
    for ln in lines:
        i = ln.find(tag)
        if i >= 0:
            try:
                rec = dec.raw_decode(ln, i + len(tag))[0]
            except ValueError:
                rec = None
            out.append(rec if isinstance(rec, dict) else None)
    return out


def _dflash_causal_problems(recs):
    """REV-005 #1: "installed" only says the class was patched at import. The fix has to have split
    the merged drafter group, and checked the causal flag of the metadata the drafter layers get
    (dflash_causal raises on a mismatch; this also catches a check that never ran or a skip)."""
    kinds = [r.get("type") if r else None for r in recs]
    checks = [r for r in recs if r and r.get("type") == "check"]
    problems = []
    if None in kinds:
        problems.append("[dflash_causal] printed a line that is not a JSON record")
    if "skip" in kinds:
        problems.append("[dflash_causal] skip: the drafter has no per-layer causality, nothing was split")
    if not any(r.get("split_kv_groups") for r in recs if r and r.get("type") == "split"):
        problems.append("[dflash_causal] no split line with a non-empty split_kv_groups")
    if not checks:
        problems.append("[dflash_causal] no check line: the drafter's causal flags were never verified")
    problems += [f"[dflash_causal] check {r} is not mismatch {{}} with {_DFLASH_CAUSAL_COUNTS}" for r in checks
                 if r.get("mismatch") != {} or any(r.get(k) != v for k, v in _DFLASH_CAUSAL_COUNTS.items())]
    return problems


# vLLM's own record of what KV sizing kept free (vllm/v1/worker/extensible_kv_cache.py:693-707, numbers
# from format_gib: round(bytes / 2**30, 2), vllm/utils/mem_utils.py:31-32).
_MEMORY_AFTER_WARMUP = (
    r"Memory after warmup: ([0-9.]+) GiB free, ([0-9.]+) GiB committed to the KV cache, ([0-9.]+) GiB kept "
    r"for transient activations \(([0-9.]+) GiB allocated at peak, ([0-9.]+) GiB of torch reservation "
    r"growth\); (\d+) KV cache blocks \(([0-9.]+) GiB\) fit within the requested ([0-9.]+) GiB\. Torch may "
    r"reserve up to ([0-9.]+) GiB\.")


def _memory_after_warmup(lines):
    """vLLM's "Memory after warmup" lines, as (line, {kept, peak, growth, blocks, torch cap})."""
    import re
    rx = re.compile(_MEMORY_AFTER_WARMUP)
    return [(ln, {"kept_gib": float(m[3]), "peak_gib": float(m[4]), "growth_gib": float(m[5]),
                  "blocks": int(m[6]), "torch_cap_gib": float(m[9])})
            for ln in lines for m in [rx.search(ln)] if m]


def _av_profile_reserve_problems(recs, env, lines=()):
    """C-024: "installed" only says GPUModelRunner was patched at import. Before /health, capture_model's
    AV profile must have been measured into the KV cache reserve ("measured"), once per worker: a second
    one would mean the profile after sizing was taken for an unsized cache. C-002 v3 (AV_RA_PROFILE2D=1)
    replaces the profile method after the patch, so a "rewrapped" line over it must show that its extra
    dummy runs were measured too. C-024 review: the measured profile must have seen its dummy runs
    (shapes >= 1); the profile after sizing must have finished ("after_sizing_done") with the same
    shapes and dummy runs, i.e. repeated the measured sequence; and vLLM's own "Memory after warmup"
    line (`lines`: the server log) must show the reserve the measured line left. Nothing writes the
    reserve in between (its writers run in warmup and capture: gpu_worker.py:946 and 1092,
    kernel_warmup.py:80, warmup.py:464-479), so the two agree to vLLM's 2 decimals."""
    kinds = [r.get("type") if r else None for r in recs]
    measured = [r for r in recs if r and r.get("type") == "measured"]
    done = [r for r in recs if r and r.get("type") == "after_sizing_done"]
    problems = []
    if None in kinds:
        problems.append("[av_profile_reserve] printed a line that is not a JSON record")
    if "skip" in kinds:
        problems.append("[av_profile_reserve] skip: no extensible KV cache, nothing was measured")
    if not measured:
        problems.append("[av_profile_reserve] no measured line: AV's profiling transient was not counted in "
                        "the KV cache reserve")
    pids = [r.get("pid") for r in measured]
    problems += [f"[av_profile_reserve] {pids.count(p)} measured lines from pid {p}: the profile after sizing "
                 "was measured as well" for p in sorted(set(pids), key=str) if pids.count(p) > 1]
    if env.get("AV_RA_PROFILE2D") == "1" and not any(
            "av_request_aware" in str(r.get("over")) for r in recs if r and r.get("type") == "rewrapped"):
        problems.append("[av_profile_reserve] AV_RA_PROFILE2D=1 but no rewrapped line over av_request_aware: "
                        "C-002 v3's dummy runs were not measured")
    mem = _memory_after_warmup(lines)
    for r in measured:
        p = r.get("pid")
        if not (isinstance(r.get("shapes"), int) and r["shapes"] >= 1):
            problems.append(f"[av_profile_reserve] pid {p}: the measured profile saw no dummy-run shape (vLLM API "
                            "drift?), so the segments of all its shapes stayed cached and were folded together")
        d = [x for x in done if x.get("pid") == p]
        if len(d) != 1:
            problems.append(f"[av_profile_reserve] pid {p}: {len(d)} after_sizing_done lines, not 1: the profile "
                            "after sizing did not run through C-024 once")
        elif (d[0].get("shapes"), d[0].get("dummy_runs")) != (r.get("shapes"), r.get("dummy_runs")):
            problems.append(f"[av_profile_reserve] pid {p}: the profile after sizing ran {d[0].get('shapes')} shapes "
                            f"/ {d[0].get('dummy_runs')} dummy runs, the measured one {r.get('shapes')} / "
                            f"{r.get('dummy_runs')}: it did not repeat the measured sequence")
        own = [v for ln, v in mem if f"pid={p})" in ln]
        v = own[0] if len(own) == 1 else (mem[0][1] if not own and len(mem) == len(measured) == 1 else None)
        h, g = r.get("reserved_headroom_bytes_after"), r.get("torch_reserve_growth_bytes_after")
        if v is None:
            problems.append(f"[av_profile_reserve] pid {p}: no single vLLM 'Memory after warmup' line to check the "
                            f"measured reserve against ({len(mem)} in the log)")
        elif not (isinstance(h, int) and isinstance(g, int)) or (v["kept_gib"], v["peak_gib"], v["growth_gib"]) != (
                round(max(h, g) / 2**30, 2), round(h / 2**30, 2), round(g / 2**30, 2)):
            problems.append(f"[av_profile_reserve] pid {p}: vLLM sized the KV cache with {v['kept_gib']} GiB kept "
                            f"({v['peak_gib']} at peak, {v['growth_gib']} growth), not the measured reserve "
                            f"(bytes {h} / {g})")
    return problems


def _check_patch_markers(name, env, log_text):
    """D-026: prove from the server log that exactly the requested patches are live. Each requested
    patch must have printed its installed marker; any other patch prefix, and the loader's own
    [gdn_rc_boot] (printed only on failure), must not appear at all. dflash_causal must also show its
    split and a passing check (_dflash_causal_problems), av_profile_reserve its measurement
    (_av_profile_reserve_problems), and C-002 v3 (AV_RA_PROFILE2D=1) its 2-D profile. Returns the
    problems."""
    import re
    lines = re.split(r"[\r\n]+", log_text)   # \r too: tqdm bars share lines with other output
    want = _requested_patches(env)
    seen = {p: [ln for ln in lines if f"[{p}] " in ln] for p in (*_PATCH_MARKERS, "gdn_rc_boot")}
    problems = [f"[{p}] requested by the env but no {m} line" for p, m in _PATCH_MARKERS.items()
                if p in want and not any(m in ln for ln in seen[p])]
    problems += [f"[{p}] not requested but printed {len(v)} lines" for p, v in seen.items() if p not in want and v]
    summary = {"config": name, "requested": want, "lines": {p: len(v) for p, v in seen.items()}}
    if "dflash_causal" in want:
        recs = _patch_records(seen["dflash_causal"], "dflash_causal")
        problems += _dflash_causal_problems(recs)
        # which build paths were checked before /health (the first GPU runs show if both are)
        summary["dflash_causal_checked"] = [r.get("path") for r in recs if r and r.get("type") == "check"]
    if "gdn_rc" in want:
        # D-030: GDN_RC_C3B=1 allocates its arrays in the model-state hook, before /health; without it
        # no C3b record may appear (the delivered configs must run today's commit).
        c3b_lines = [r for r in _patch_records(seen["gdn_rc"], "gdn_rc") if r and r.get("type") == "gdn_rc_c3b_alloc"]
        if env.get("GDN_RC_C3B") == "1" and not c3b_lines:
            problems.append("[gdn_rc] GDN_RC_C3B=1 but no gdn_rc_c3b_alloc line")
        if env.get("GDN_RC_C3B") != "1" and c3b_lines:
            problems.append("[gdn_rc] C3b arrays allocated without GDN_RC_C3B=1")
        summary["c3b"] = c3b_lines[:1]
    if "av_ra" in want and env.get("AV_RA_PROFILE2D") == "1":
        # C-024 review: v3 catches any failure of its own timed runs, an OOM included, and then serves as
        # v2 under the v3 name (infra/patches/av_request_aware.py:120-122). Both profiles print before /health.
        recs = [r for r in _patch_records(seen["av_ra"], "av_ra") if r and r.get("type") == "profile2d"]
        failed = [r.get("status") for r in recs if "status" in r]
        if failed or not any("slope_ms_per_tok" in r for r in recs):
            problems.append(f"[av_ra] AV_RA_PROFILE2D=1 but C-002 v3's 2-D profile did not succeed ({len(recs)} "
                            f"profile2d lines, failed: {failed}): the server would price drafts as v2")
        summary["av_ra_profile2d"] = {"ok": sum("slope_ms_per_tok" in r for r in recs), "failed": len(failed)}
    if "av_profile_reserve" in want:
        recs = _patch_records(seen["av_profile_reserve"], "av_profile_reserve")
        problems += _av_profile_reserve_problems(recs, env, lines)
        # what sizing keeps free before/after the measured profile (pass 1 runs before /health), what
        # vLLM's sizing printed, and how far the profile after sizing grew torch's reservation
        summary["av_profile_reserve_measured"] = [
            {k: r.get(k) for k in ("kept_gib_before", "kept_gib_after", "profile_peak_gib",
                                   "torch_reserve_growth_gib_after", "shapes")}
            for r in recs if r and r.get("type") == "measured"]
        summary["av_profile_reserve_vllm"] = [v for _, v in _memory_after_warmup(lines)]
        summary["av_profile_reserve_after_sizing"] = [
            {k: r.get(k) for k in ("room_gib", "reserved_growth_gib", "shapes")}
            for r in recs if r and r.get("type") == "after_sizing_done"]
    print("[patch_markers] " + json.dumps({**summary, "ok": not problems}), flush=True)
    return problems


def _serve_argv(extra_args, port=8000):
    """`vllm serve` argv of a config: COMMON_SERVE_ARGS, then its own args (a later flag wins, e.g.
    --max-num-seqs 512). _Server runs exactly this and _write_manifest records it."""
    return ["vllm", "serve", TARGET, "--port", str(port), *COMMON_SERVE_ARGS, *extra_args]


class _Server:
    """Context manager: start `vllm serve` with a config, stop it on exit."""

    def __init__(self, name, extra_args, log_path, port=8000, env=None):
        self.cmd = _serve_argv(extra_args, port)
        self.name, self.log_path, self.port = name, log_path, port
        self.env = {**os.environ, **(env or {})}

    def __enter__(self):
        # Review finding 4: a server from a previous config that is still bound to the port would
        # answer /health for this one. Refuse to start unless the port is free.
        import socket
        with socket.socket() as sk:
            if sk.connect_ex(("127.0.0.1", self.port)) == 0:
                raise RuntimeError(f"port {self.port} is still in use before launching {self.name}")
        print(f"[{self.name}] launching: {' '.join(self.cmd)}", flush=True)
        self.log = open(self.log_path, "w")
        self.proc = subprocess.Popen(self.cmd, stdout=self.log, stderr=subprocess.STDOUT, env=self.env)
        try:
            self.startup_s = _wait_healthy(self.proc, self.port)
            if self.proc.poll() is not None:  # healthy answer but our process is gone -> not ours
                raise RuntimeError(f"{self.name}: /health answered but the server process exited")
            # Every patch installs during startup, so by /health its marker is in the log.
            log_text = Path(self.log_path).read_text(errors="replace")
            problems = _check_patch_markers(self.name, self.env, log_text)
            if problems:
                raise RuntimeError(f"{self.name}: patch markers do not match the env: {problems}")
        except BaseException:
            self._stop()  # __exit__ is not called when __enter__ raises
            raise
        print(f"[{self.name}] healthy after {self.startup_s:.0f}s (pid {self.proc.pid})", flush=True)
        return self

    def _stop(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=30)
        self.log.close()

    def __exit__(self, *exc):
        self._stop()


def _find_metric(d, name, stat="avg"):
    """Recursively find `name` in aiperf's JSON export; return its `stat` (avg/p50/p99) or scalar."""
    if isinstance(d, dict):
        if name in d:
            v = d[name]
            return v.get(stat) if isinstance(v, dict) else v
        for v in d.values():
            r = _find_metric(v, name, stat)
            if r is not None:
                return r
    elif isinstance(d, list):
        for v in d:
            r = _find_metric(v, name, stat)
            if r is not None:
                return r
    return None


def _write_manifest(run_dir, args, configs=()):
    """Review finding 13: what exactly produced this run (code, models, hardware). `configs`: the
    server configs the run starts."""
    import hashlib
    import platform

    def sha(f):
        return hashlib.sha256(f.read_bytes()).hexdigest()[:16]
    man = {"args": args, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "python": platform.python_version()}
    man["patches_sha256"] = {f.name: sha(f) for f in sorted(Path("/opt/patches").glob("*.py"))}
    # D-026: tie the run to the harness version too (the config tables live in this file), and to the
    # kernel sources where kernel_image mounts them (bytecode caches are not sources).
    man["harness_sha256"] = {Path(__file__).name: sha(Path(__file__))}
    kdir = Path("/root/gdn_state_recovery")
    if kdir.is_dir():
        man["kernels_sha256"] = {str(f.relative_to(kdir)): sha(f) for f in sorted(kdir.rglob("*"))
                                 if f.is_file() and "__pycache__" not in f.parts}
    man["hf_revisions"] = {TARGET: TARGET_REVISION, DRAFT: DRAFT_REVISION}
    # REV-005 7c: the argv each server gets, so the manifest shows the --revision/--tokenizer-revision
    # and drafter revision actually passed, not only which snapshots the cache holds (below).
    man["serve_argv"] = {n: _serve_argv(SERVE_CONFIGS[n]) if n in SERVE_CONFIGS else None for n in configs}
    snaps = {}
    for repo in (TARGET, DRAFT):
        d = Path(os.environ.get("HF_HOME", "/cache/hf")) / "hub" / f"models--{repo.replace('/', '--')}" / "snapshots"
        snaps[repo] = sorted(x.name for x in d.iterdir()) if d.exists() else None
    man["hf_snapshots"] = snaps
    for key, cmd in (("versions", "pip list 2>/dev/null | grep -iE 'vllm|torch|flashinfer|triton|aiperf'"),
                     ("gpu", "nvidia-smi --query-gpu=name,driver_version,power.limit,clocks.max.sm --format=csv,noheader"),
                     ("cpu", "lscpu | grep -E 'Model name|^CPU\\(s\\)|Thread|MHz'")):
        man[key] = subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()
    t0 = time.perf_counter()
    acc = 0
    for i in range(3_000_000):
        acc += i * i % 7
    man["cpu_probe_s"] = round(time.perf_counter() - t0, 4)  # gVisor reports "Model name: unknown"
    (run_dir / "manifest.json").write_text(json.dumps(man, indent=1))
    print(f"manifest: cpu_probe_s={man['cpu_probe_s']} gpu={man['gpu']}", flush=True)
    return man


def _accept_len(m0, m1):
    delta = {k: m1.get(k, 0) - m0.get(k, 0) for k in m1}
    drafts = sum(v for k, v in delta.items() if k.startswith("vllm:spec_decode_num_drafts_total"))
    acc = sum(v for k, v in delta.items() if k.startswith("vllm:spec_decode_num_accepted_tokens_total"))
    return (1 + acc / drafts) if drafts else None


def _add_error(row, msg):
    row["error"] = f"{row['error']}; {msg}" if row.get("error") else msg


def _profiling_phase(art, n_req):
    """REV-005 5a: request accounting of aiperf's profiling phase (<art>/phase_manifest.json) and
    why it is incomplete ("" = all n_req requests succeeded). aiperf exits 0 with failed requests
    (R-063h1 baseline_noat_s512 c=512: 2046/2048 after two connection resets)."""
    f = art / "phase_manifest.json"
    try:
        phases = [p for p in json.loads(f.read_text())["phases"] if p.get("phase_kind") == "profiling"]
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        return None, f"no readable {f.name} ({type(e).__name__})"
    if len(phases) != 1:
        return None, f"{len(phases)} profiling phases in {f.name}"
    p = phases[0]
    info = {k: p.get(k) for k in ("successful_request_count", "total_request_count",
                                  "error_request_count", "was_cancelled")}
    info["error_types"] = {}
    for e in p.get("error_summary") or []:
        t = (e.get("error_details") or {}).get("type") or "unknown"
        info["error_types"][t] = info["error_types"].get(t, 0) + (e.get("count") or 0)
    why = []  # a missing count reads as incomplete: fail closed if aiperf's schema changes
    if (info["successful_request_count"], info["total_request_count"]) != (n_req, n_req):
        why.append(f"{info['successful_request_count']}/{info['total_request_count']} successful, "
                   f"{n_req} requested")
    if info["error_request_count"] != 0:
        why.append(f"{info['error_request_count']} errors {info['error_types']}")
    if info["was_cancelled"] is not False:
        why.append(f"was_cancelled={info['was_cancelled']}")
    return info, "; ".join(why)


@app.function(image=image, gpu="H100!", volumes=VOLUMES, secrets=[hf_secret], timeout=3 * 3600)
def sweep(run_id: str,
          configs: str = "baseline,dflash_k8,dflash_k4",
          concurrencies: str = "1,2,4,8,16,32,64,128,256",
          dataset: str = "spec_al_gsm8k",
          osl: int = 512,
          av_trace: bool = False,
          min_requests: int = 32):
    """For each server config: start vLLM once, then sweep client concurrency with aiperf.

    av_trace=True sets AV_TRACE_PATH so the adaptive-verification instrumentation
    (infra/patches/av_instrument.py) logs to <run_dir>/<config>.av_trace.jsonl.
    REV-005 #5: each (config, concurrency) attempt has an attempt_id, in its artifact dir
    (attempt.json) and in its row; a row whose profiling phase did not complete every request gets
    "error" (and is still written). One call per run id (below)."""
    run_dir = Path("/results") / run_id
    rows_path = run_dir / "sweep.jsonl"
    # REV-005 round 2: manifest.json (patch/harness hashes, serve_argv) describes one call, and
    # final_pareto pairs a run's rows as one H100, so rows an earlier call left behind would pass as
    # this call's. Refused before anything is written; re-run into a new id (final_pareto --runs a,b).
    if rows_path.exists():
        raise RuntimeError(f"{rows_path} exists: run id {run_id} belongs to an earlier sweep call, use a new one")
    run_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(f"nvidia-smi > {run_dir}/nvidia-smi.txt; pip list 2>/dev/null | "
                   f"grep -iE 'vllm|torch|flashinfer|triton' > {run_dir}/versions.txt; "
                   f"{AIPERF} --version > {run_dir}/aiperf_version.txt 2>&1", shell=True)
    coords = set()  # coordinates this call already ran (a config or concurrency listed twice)
    concs = [int(c) for c in concurrencies.split(",")]
    _write_manifest(run_dir, {"fn": "sweep", "configs": configs, "concurrencies": concurrencies,
                              "dataset": dataset, "osl": osl, "min_requests": min_requests},
                    configs.split(","))
    # R-040b ran on an H200 although gpu="H100" was requested (Modal may upgrade); pinned to
    # "H100!" since, and every row now records the GPU it ran on.
    gpu_name = subprocess.run("nvidia-smi --query-gpu=name --format=csv,noheader", shell=True,
                              capture_output=True, text=True).stdout.strip()
    print(f"GPU: {gpu_name}", flush=True)

    for name in configs.split(","):
        try:
            env = _serve_env(name)
            if av_trace:
                env["AV_TRACE_PATH"] = str(run_dir / f"{name}.av_trace.jsonl")
            with _Server(name, SERVE_CONFIGS[name], run_dir / f"{name}.server.log", env=env) as srv:
                for c in concs:
                    art = run_dir / name / f"c{c}"
                    n_req = max(min_requests, 4 * c)
                    attempt_id = f"{run_id}/{name}/c{c}/{uuid.uuid4().hex[:12]}"
                    if (name, c) in coords:
                        print(f"WARNING !!! {rows_path} already has a row for {name} c={c} (config or "
                              f"concurrency listed twice): attempt {attempt_id} replaces that row's exports "
                              "and appends another row; the aggregator binds rows by attempt id", flush=True)
                    if art.exists():  # review finding 12: never read a previous attempt's export
                        shutil.rmtree(art)
                    start_time = time.strftime("%Y-%m-%dT%H:%M:%S%z")
                    cmd = [
                        AIPERF, "profile",
                        "--model", TARGET, "--tokenizer", TARGET, "--tokenizer-revision", TARGET_REVISION,
                        "--url", f"localhost:{srv.port}",
                        "--endpoint-type", "chat", "--streaming",
                        "--public-dataset", dataset,
                        "--osl", str(osl),
                        "--extra-inputs", "temperature:0",
                        "--concurrency", str(c),
                        "--request-count", str(n_req),
                        "--warmup-request-count", str(max(8, c)),
                        "--random-seed", "0",
                        "--no-gpu-telemetry",
                        "--ui-type", "none",
                        "--artifact-dir", str(art),
                    ]
                    m0 = _spec_metrics(srv.port)
                    t0 = time.time()
                    with _GaugeSampler(srv.port) as gs:
                        p = subprocess.run(cmd, capture_output=True, text=True)
                    wall = time.time() - t0
                    m1 = _spec_metrics(srv.port)
                    art.mkdir(parents=True, exist_ok=True)
                    (art / "aiperf_stdout.txt").write_text(p.stdout + "\n--- stderr ---\n" + p.stderr)
                    # REV-005 5b: bind the exports in `art` to this attempt's row. Written once aiperf has
                    # exited, so aiperf still starts without an artifact dir, as in every run up to R-063
                    # (what 0.13.0 does with an existing one is unverified). The rmtree above already
                    # removed the previous attempt's id, so an attempt that dies leaves none to bind to.
                    (art / "attempt.json").write_text(json.dumps(
                        {"attempt_id": attempt_id, "config": name, "concurrency": c, "requests": n_req,
                         "start_time": start_time}, indent=1))

                    row = {"config": name, "concurrency": c, "requests": n_req, "attempt_id": attempt_id,
                           "wall_s": wall, "gpu": gpu_name, "returncode": p.returncode, "aiperf_cmd": cmd,
                           # REV-005 7c: aiperf counts output tokens with this tokenizer; pinned like the
                           # server's (R-064v0: aiperf 0.13.0 has --tokenizer-revision; up to R-064v5 it
                           # loaded HF "main", recorded there as what main resolved to)
                           "aiperf_tokenizer_revision": TARGET_REVISION,
                           "accept_len": _accept_len(m0, m1),
                           "gauges": gs.summary(),
                           # raw counter deltas incl. per-position acceptance, for offline E[accept | V]
                           "spec_delta": {k: m1.get(k, 0) - m0.get(k, 0) for k in m1 if m1.get(k, 0) != m0.get(k, 0)}}
                    # aiperf writes the whole-run export at the top of `art` and per-phase copies under
                    # art/phases/{warmup,profiling}/ (R-063: requiring a unique rglob match broke every row)
                    exports = [art / "profile_export_aiperf.json"] if (art / "profile_export_aiperf.json").exists() else []
                    if len(exports) == 1:
                        data = json.loads(exports[0].read_text())
                        for k in ("output_token_throughput", "output_token_throughput_per_user",
                                  "time_to_first_token", "inter_token_latency",
                                  "request_latency", "output_sequence_length", "request_count"):
                            row[k] = _find_metric(data, k)
                        # review finding 10: report tail latency next to throughput
                        for k in ("time_to_first_token", "request_latency", "inter_token_latency"):
                            for q in ("p50", "p99"):
                                row[f"{k}_{q}"] = _find_metric(data, k, stat=q)
                    else:
                        row["error"] = f"no aiperf export in {art}"
                    # review finding 11: acceptance length and gauges over the PROFILING phase only
                    sm = [f for f in (art / "server_metrics_export.json",) if f.exists()]
                    if sm:
                        smd = json.loads(sm[0].read_text())
                        rng = smd.get("summary", {}).get("phase_time_ranges", {}).get("profiling")
                        met = smd.get("metrics", {})

                        def tot(k):
                            return sum(x["stats"]["total"] for x in met.get(k, {}).get("series", []))
                        if smd.get("metrics_phase") == "profiling" and tot("vllm:spec_decode_num_drafts"):
                            row["accept_len_profiling"] = 1 + (tot("vllm:spec_decode_num_accepted_tokens")
                                                               / tot("vllm:spec_decode_num_drafts"))
                        if rng:
                            row["gauges_profiling"] = gs.summary((rng["start_ns"], rng["end_ns"]))
                    row["profiling_phase"], why = _profiling_phase(art, n_req)
                    if why:
                        _add_error(row, f"incomplete profiling: {why}")
                    with open(rows_path, "a") as f:
                        f.write(json.dumps(row) + "\n")
                    coords.add((name, c))
                    print(f"[{name}] c={c:>3} rc={p.returncode} "
                          f"tok/s/gpu={row.get('output_token_throughput')} "
                          f"tok/s/user={row.get('output_token_throughput_per_user')} "
                          f"accept_len={row['accept_len']} ({wall:.0f}s)"
                          + (f" FAILED: {row['error']}" if row.get("error") else ""), flush=True)
        except Exception as e:  # one broken config must not kill the rest of the sweep
            print(f"[{name}] FAILED: {type(e).__name__}: {e}", flush=True)
            with open(rows_path, "a") as f:
                f.write(json.dumps({"config": name, "error": f"{type(e).__name__}: {e}"}) + "\n")
        results.commit()  # persist after each config so partial results survive a crash
    # REV-005 4a, audit 2026-11-29: R-064v6/v8 (every config failed at server start) exited 0. The
    # other configs still ran and everything is committed; now the call itself fails too.
    failed = []
    for line in rows_path.read_text().splitlines() if rows_path.exists() else []:
        r = json.loads(line)
        if r.get("error"):
            failed.append(f"{r.get('config')}@c{r.get('concurrency', '-')}: {r['error']}")
    if failed:
        raise RuntimeError(f"sweep {run_id}: {len(failed)} failed row(s), results kept in {rows_path}: "
                           + "; ".join(failed))
    return str(rows_path)


# ---------------------------------------------------------------------------
# R-005+: Nsight Systems profiling of a running server under steady load
# ---------------------------------------------------------------------------

NSYS_STATS_REPORTS = "cuda_gpu_kern_sum,cuda_api_sum,cuda_gpu_mem_time_sum,nvtx_sum"


def _post(port, path, body=None):
    data = json.dumps(body).encode() if body is not None else b""
    req = urllib.request.Request(f"http://localhost:{port}{path}", data=data, method="POST",
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=120).read().decode()


@app.function(image=image, gpu="H100!", volumes=VOLUMES, secrets=[hf_secret], timeout=3600)
def profile(run_id: str,
            config: str = "dflash_k8",
            concurrency: int = 64,
            warmup_s: int = 20,
            max_iterations: int = 100,
            dataset: str = "spec_al_gsm8k",
            osl: int = 512,
            gmu: float = 0.0):
    """Run vLLM under nsys, drive steady load with aiperf, capture a window of steps.

    Capture is gated by cudaProfilerStart/Stop, which vLLM issues on
    POST /start_profile and /stop_profile when --profiler-config.profiler=cuda.
    """
    run_dir = Path("/results") / run_id / f"{config}_c{concurrency}"
    run_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(f"nsys --version > {run_dir}/nsys_version.txt 2>&1", shell=True)
    rep = run_dir / "trace"
    nsys_prefix = [
        "nsys", "profile",
        "--trace=cuda,nvtx,osrt",
        "--trace-fork-before-exec=true",
        "--cuda-graph-trace=node",
        "--capture-range=cudaProfilerApi",
        "--capture-range-end=stop",
        "--force-overwrite=true",
        "-o", str(rep),
    ]
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"  # recommended by vLLM docs for nsys

    # gmu > 0 (R-068n3/n4): nsys's own device memory plus the default gmu's thin margin made both the
    # base and the C3b server OOM at c=256 (R-068n1/n2); 0.90 leaves the margin R-032-era traces had.
    # Only the KV size changes, not the per-kernel times a trace is read for.
    extra = ["--gpu-memory-utilization", str(gmu)] if gmu > 0 else []
    srv = _Server(config, [*SERVE_CONFIGS[config], "--profiler-config.profiler", "cuda", *extra],
                  run_dir / "server.log", env=_serve_env(config))
    srv.cmd = nsys_prefix + srv.cmd
    with srv:
        aiperf_cmd = [
            AIPERF, "profile", "--model", TARGET, "--tokenizer", TARGET, "--tokenizer-revision", TARGET_REVISION,
            "--url", f"localhost:{srv.port}", "--endpoint-type", "chat", "--streaming",
            "--public-dataset", dataset, "--osl", str(osl),
            "--extra-inputs", "temperature:0",
            # Duration-based so load always covers warmup + capture window (R-011 bug: at c=1,
            # 8*c requests finished before /start_profile and the trace had no GPU activity).
            "--concurrency", str(concurrency), "--benchmark-duration", str(warmup_s + 40),
            "--random-seed", "0", "--no-gpu-telemetry", "--ui-type", "none",
            "--artifact-dir", str(run_dir / "aiperf"),
        ]
        load = subprocess.Popen(aiperf_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        time.sleep(warmup_s)  # let the batch fill up to steady state
        m0 = _spec_metrics(srv.port)
        print("start_profile:", _post(srv.port, "/start_profile",
                                      {"profile_prefix": f"{config}_c{concurrency}",
                                       "max_iterations": max_iterations}), flush=True)
        time.sleep(10)
        print("stop_profile:", _post(srv.port, "/stop_profile"), flush=True)
        m1 = _spec_metrics(srv.port)
        out, _ = load.communicate(timeout=1800)
        (run_dir / "aiperf_stdout.txt").write_text(out)
    # Server exit lets nsys finalize the report.
    time.sleep(5)
    reps = sorted(run_dir.glob("trace*.nsys-rep"))
    print("reports:", [r.name for r in reps], flush=True)
    summary = {"config": config, "concurrency": concurrency, "reports": [r.name for r in reps],
               "accept_len_during_window": _accept_len(m0, m1)}
    if reps:
        st = subprocess.run(["nsys", "stats", "--report", NSYS_STATS_REPORTS, "--format", "csv",
                             "--output", str(run_dir / "stats"), str(reps[-1])],
                            capture_output=True, text=True)
        (run_dir / "nsys_stats_stdout.txt").write_text(st.stdout + "\n--- stderr ---\n" + st.stderr)
        subprocess.run(["nsys", "export", "--type", "sqlite", "--force-overwrite", "true",
                        "-o", str(run_dir / "trace.sqlite"), str(reps[-1])], capture_output=True)
        summary["stats_rc"] = st.returncode
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    results.commit()
    return summary


# ---------------------------------------------------------------------------
# A1: quality / losslessness sanity check (GSM8K, greedy)
# ---------------------------------------------------------------------------

GSM8K_SUFFIX = "\nPlease reason step by step, and put the final numeric answer after '####'."


def _gsm8k(n):
    # Official OpenAI release (JSONL); avoids needing pandas/pyarrow in the image.
    url = ("https://raw.githubusercontent.com/openai/grade-school-math/master/"
           "grade_school_math/data/test.jsonl")
    lines = urllib.request.urlopen(url, timeout=60).read().decode().splitlines()[:n]
    rows = [json.loads(l) for l in lines]
    return [(r["question"], r["answer"].split("####")[-1].strip().replace(",", "")) for r in rows]


def _extract_answer(text):
    import re
    tail = text.split("####")[-1] if "####" in text else text
    nums = re.findall(r"-?\d[\d,]*\.?\d*", tail)
    return nums[-1].replace(",", "").rstrip(".") if nums else None


def _num_eq(a, b):
    if a is None or b is None:
        return False
    try:
        return abs(float(a) - float(b)) < 1e-6
    except ValueError:
        return a == b


def _run_gsm8k(port, items, concurrency, max_tokens):
    from concurrent.futures import ThreadPoolExecutor

    def one(q):
        body = json.dumps({
            "model": TARGET, "temperature": 0.0, "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": q + GSM8K_SUFFIX}],
            "chat_template_kwargs": {"enable_thinking": False},
            "logprobs": False,
        }).encode()
        req = urllib.request.Request(f"http://localhost:{port}/v1/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"})
        r = json.loads(urllib.request.urlopen(req, timeout=900).read())
        return r["choices"][0]["message"]["content"], r["usage"]["completion_tokens"]

    with ThreadPoolExecutor(concurrency) as ex:
        return list(ex.map(one, [q for q, _ in items]))


@app.function(image=image, gpu="H100!", volumes=VOLUMES, secrets=[hf_secret], timeout=3 * 3600)
def quality(run_id: str,
            configs: str = "baseline,dflash_k8_cg2304,dflash_k8_avfix_cg2304",
            n: int = 200, concurrency: int = 32, max_tokens: int = 1024,
            baseline_repeat_concurrency: int = 8, ref: str = "baseline"):
    """GSM8K accuracy + greedy output identity vs baseline. The baseline is also re-run at a
    different concurrency to measure how much outputs change from batch shape alone."""
    plan = [(c, concurrency) for c in configs.split(",")]
    if baseline_repeat_concurrency:
        plan.insert(1, ("baseline", baseline_repeat_concurrency))
    ref_tag, tags = f"{ref}@c{concurrency}", [f"{name}@c{conc}" for name, conc in plan]
    # REV-005 4b: a ref outside the plan left out every *_vs_ref field and still had problems == [].
    if ref_tag not in tags:
        raise ValueError(f"ref {ref_tag} is not one of the runs {tags}")
    import numpy as np
    run_dir = Path("/results") / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_manifest(run_dir, {"fn": "quality", "configs": configs, "n": n, "concurrency": concurrency, "ref": ref},
                    [name for name, _ in plan])
    items = _gsm8k(n)
    outputs = {}
    for name, conc in plan:
        tag = f"{name}@c{conc}"
        try:
            # restart per (config, concurrency) only when the config changes
            with _Server(name, SERVE_CONFIGS[name], run_dir / f"{tag}.server.log",
                         env=_serve_env(name)) as srv:
                t0 = time.time()
                res = _run_gsm8k(srv.port, items, conc, max_tokens)
                outputs[tag] = res
                acc = np.mean([_num_eq(_extract_answer(t), gold) for (t, _), (_, gold) in zip(res, items)])
                print(f"[{tag}] GSM8K acc={acc:.3f} ({time.time() - t0:.0f}s)", flush=True)
        except Exception as e:
            print(f"[{tag}] FAILED: {type(e).__name__}: {e}", flush=True)
    summary = {"n": n, "max_tokens": max_tokens, "ref": ref_tag, "results": {}}
    for tag, res in outputs.items():
        acc = float(np.mean([_num_eq(_extract_answer(t), gold) for (t, _), (_, gold) in zip(res, items)]))
        entry = {"accuracy": acc, "mean_tokens": float(np.mean([k for _, k in res]))}
        if ref_tag in outputs and tag != ref_tag:
            ref_res = outputs[ref_tag]
            same = [a == b for (a, _), (b, _) in zip(res, ref_res)]
            same_ans = [_extract_answer(a) == _extract_answer(b) for (a, _), (b, _) in zip(res, ref_res)]
            first_div = [next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
                         for (a, _), (b, _) in zip(res, ref_res) if a != b]
            entry.update({"identical_text_vs_ref": float(np.mean(same)),
                          "same_answer_vs_ref": float(np.mean(same_ans)),
                          "median_first_divergence_char": float(np.median(first_div)) if first_div else None})
        summary["results"][tag] = entry
    problems = [f"{name}@c{conc}: missing" for name, conc in plan if f"{name}@c{conc}" not in outputs]
    problems += [f"{tag}: {len(res)}/{len(items)} samples" for tag, res in outputs.items() if len(res) != len(items)]
    got = len(outputs[ref_tag]) if ref_tag in outputs else None
    if got != n:  # REV-005 4b: no complete ref, no comparison, whatever the other configs did
        problems.append(f"ref {ref_tag}: {'missing' if got is None else f'{got}/{n} samples'}, "
                        "so the *_vs_ref comparison is missing or partial")
    summary["problems"] = problems
    (run_dir / "quality.json").write_text(json.dumps(summary, indent=2))
    (run_dir / "outputs.json").write_text(json.dumps(
        {tag: [t for t, _ in res] for tag, res in outputs.items()}))
    results.commit()
    print(json.dumps(summary, indent=2))
    if problems:  # review finding 3: an incomplete comparison must not look like a result
        raise RuntimeError(f"quality incomplete: {problems}")
    return summary


# ---------------------------------------------------------------------------
# R-021 (D-012 C2): multi-turn test that REUSES decode-time prefix-cache checkpoints
# ---------------------------------------------------------------------------

MT_PREAMBLE = (
    "You are a careful math tutor. Follow these rules for every problem. "
    "First restate the problem in your own words and list every quantity that is given. "
    "Then plan the solution before computing anything, naming the operations you will use. "
    "Carry out each arithmetic operation on its own line, showing the numbers involved. "
    "After each intermediate result, briefly say what it represents in the problem. "
    "Never skip a step, even when it looks obvious, and never round intermediate values. "
    "If a quantity is a percentage, convert it to a fraction before using it. "
    "If units are involved, keep track of them in every line. "
    "When the computation is done, check the result against the original question. "
) * 3   # R-021b: x4 made every turn-1 prompt 600-701 tokens (> 576), so no decode-time crossing


def _json_post(port, path, body):
    return json.loads(_post(port, path, body))


@app.function(image=image, gpu="H100!", volumes=VOLUMES, secrets=[hf_secret], timeout=3 * 3600)
def multiturn(run_id: str,
              configs: str = "dflash_k8_tri_cg2304,dflash_k8_rc_cg2304",
              n: int = 60, max_tokens1: int = 400, max_tokens2: int = 160,
              ref: str = "dflash_k8_tri_cg2304"):
    """Two-turn conversations at c=1, fed as token ids so turn 2's prompt is EXACTLY
    turn-1 prompt + turn-1 output + a follow-up. The long preamble puts the turn-1 prompt at
    ~450-560 tokens, so the first 576-token mamba block boundary is crossed during turn-1
    DECODE; turn 2 then hits that block in the prefix cache and starts from the state that
    was checkpointed at decode time (mamba 'align' mode). Compares turn-2 outputs vs `ref`."""
    # As in quality() (REV-005 4b): a ref outside `configs` left results {} with problems == [], so
    # the call "passed" with no comparison. Checked before anything is written or started.
    if ref not in configs.split(","):
        raise ValueError(f"ref {ref} is not one of the configs {configs}")
    run_dir = Path("/results") / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_manifest(run_dir, {"fn": "multiturn", "configs": configs, "n": n, "ref": ref}, configs.split(","))
    items = _gsm8k(n)
    follow = "\n\nPlease double-check every arithmetic step above and restate the final answer."
    out = {}
    for name in configs.split(","):
        try:
            with _Server(name, SERVE_CONFIGS[name], run_dir / f"{name}.server.log",
                         env=_serve_env(name)) as srv:
                port, rows = srv.port, []
                fol = _json_post(port, "/tokenize", {"model": TARGET, "prompt": follow,
                                                     "add_special_tokens": False})["tokens"]
                m0 = urllib.request.urlopen(f"http://localhost:{port}/metrics").read().decode()
                for q, _gold in items:
                    p1 = _json_post(port, "/tokenize", {
                        "model": TARGET, "add_generation_prompt": True,
                        "chat_template_kwargs": {"enable_thinking": False},
                        "messages": [{"role": "system", "content": MT_PREAMBLE},
                                     {"role": "user", "content": q + GSM8K_SUFFIX}]})["tokens"]
                    r1 = _json_post(port, "/v1/completions", {
                        "model": TARGET, "prompt": p1, "max_tokens": max_tokens1, "temperature": 0,
                        "return_token_ids": True})["choices"][0]
                    o1 = r1["token_ids"]
                    p2 = p1 + o1 + fol
                    r2 = _json_post(port, "/v1/completions", {
                        "model": TARGET, "prompt": p2, "max_tokens": max_tokens2, "temperature": 0,
                        "return_token_ids": True})["choices"][0]
                    rows.append({"p1_len": len(p1), "o1_len": len(o1), "t1": r1["text"], "t2": r2["text"],
                                 "decode_crosses_576": len(p1) < 576 <= len(p1) + len(o1) - 1})
                m1 = urllib.request.urlopen(f"http://localhost:{port}/metrics").read().decode()

                def ctr(text, key):
                    return sum(float(l.rpartition(" ")[2]) for l in text.splitlines()
                               if l.startswith(key) and not l.startswith("#"))
                pc = {k: ctr(m1, k) - ctr(m0, k) for k in ("vllm:prefix_cache_queries", "vllm:prefix_cache_hits")}
                out[name] = {"rows": rows, "prefix_cache": pc}
                print(f"[{name}] done; prefix cache delta {pc}; "
                      f"decode-crossing convs {sum(r['decode_crosses_576'] for r in rows)}/{len(rows)}", flush=True)
        except Exception as e:
            print(f"[{name}] FAILED: {type(e).__name__}: {e}", flush=True)
    summary = {"n": n, "ref": ref, "results": {}}
    if ref in out:
        R = out[ref]["rows"]
        for name, d in out.items():
            rows = d["rows"]
            same1 = [a["t1"] == b["t1"] for a, b in zip(rows, R)]
            same2 = [a["t2"] == b["t2"] for a, b in zip(rows, R)]
            cross = [r["decode_crosses_576"] for r in R]
            summary["results"][name] = {
                "turn1_identical": sum(same1) / len(rows), "turn2_identical": sum(same2) / len(rows),
                "turn2_identical_given_turn1_identical_and_crossing":
                    (sum(s2 for s1, s2, c in zip(same1, same2, cross) if s1 and c) /
                     max(1, sum(1 for s1, c in zip(same1, cross) if s1 and c))),
                "n_turn1_identical_and_crossing": sum(1 for s1, c in zip(same1, cross) if s1 and c),
                "prefix_cache": d["prefix_cache"]}
    problems = [f"{c}: missing" for c in configs.split(",") if c not in out]
    problems += [f"{c}: {len(d['rows'])}/{n} rows" for c, d in out.items() if len(d["rows"]) != n]
    summary["problems"] = problems
    (run_dir / "multiturn.json").write_text(json.dumps(summary, indent=2))
    (run_dir / "multiturn_outputs.json").write_text(json.dumps(out))
    results.commit()
    print(json.dumps(summary, indent=2))
    if problems:  # review finding 3
        raise RuntimeError(f"multiturn incomplete: {problems}")
    return summary


# ---------------------------------------------------------------------------
# D-012 step A: GDN record/commit kernel prototype (no vLLM server involved)
# ---------------------------------------------------------------------------

kernel_image = image.add_local_dir("gdn_state_recovery", "/root/gdn_state_recovery")  # mounted at runtime, no rebuild


@app.function(image=kernel_image, gpu="H100!", volumes=VOLUMES, timeout=1800)
def gdn_kernel_test(run_id: str, bench_bs: str = "1,8,32,64,128", steps: int = 9, n_accept: int = 6):
    T = steps  # Modal CLI lowercases parameter names, so avoid a capital T
    import sys
    sys.path.insert(0, "/root/gdn_state_recovery")
    import gdn_recover as g
    run_dir = Path("/results") / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    out = {"correctness": [g.check_correctness(B=4, T=T), g.check_correctness(B=3, T=17)],
           "bench": g.bench(Bs=tuple(int(x) for x in bench_bs.split(",")), T=T, n_accept=n_accept)}
    (run_dir / "gdn_kernel.json").write_text(json.dumps(out, indent=1))
    results.commit()
    print(json.dumps(out, indent=1))
    # REV-005 4a: in-process, so only a crash used to fail `modal run`. A failed check now does too:
    # record and write-all share one kernel, so o must be bitwise equal; commit vs write-all is not
    # bitwise (FMA), so every error vs the fp32 reference must stay <= 1e-5. R-012 measured at most
    # 1.79e-7 (fp32 rounding), while a commit of the wrong prefix or slot is off by orders of magnitude
    # more (S0 ~ 0.1 N(0,1), one token's update is O(0.1)). Every value is tested: `not x <= tol` also
    # fails NaN, which max() would drop unless it came first.
    tol = 1e-5
    bad = [(c["B"], c["T"], c["o_record_vs_writeall_bitwise"],
            [x for k, v in c.items() if "maxerr" in k for x in (v if isinstance(v, list) else [v]) if not x <= tol])
           for c in out["correctness"]]
    bad = [b for b in bad if not b[2] or b[3]]
    if bad:
        raise RuntimeError(f"gdn_kernel_test: correctness failed for (B, T, o bitwise, errors > {tol}) {bad}; "
                           f"see {run_dir / 'gdn_kernel.json'}")
    return out


@app.function(image=kernel_image, gpu="H100!", volumes=VOLUMES, timeout=1800)
def gdn_rc_unit_test(run_id: str, script: str = "test_gdn_rc_vs_upstream.py"):
    """C-004 vs upstream Triton GDN MTP kernel, inside the vLLM image (no server).
    `script` selects another file in gdn_state_recovery/ (e.g. bench_record_tile.py for R-019). A non-zero
    exit of the script raises once its output is saved, so `modal run` fails too (REV-005 4a)."""
    run_dir = Path("/results") / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_manifest(run_dir, {"fn": "gdn_rc_unit_test", "script": script})  # D-026: incl. kernels_sha256
    p = subprocess.run(["python", f"/root/gdn_state_recovery/{script}"], capture_output=True, text=True)
    out_name = "unit_test.txt" if script.startswith("test_") else script.replace(".py", ".txt")
    (run_dir / out_name).write_text(p.stdout + "\n--- stderr ---\n" + p.stderr)
    results.commit()
    print(p.stdout[-6000:])
    print(p.stderr[-3000:])
    if p.returncode != 0:  # a returned status never reached the CLI: `modal run` exited 0 (REV-005)
        raise RuntimeError(f"{script} exited with status {p.returncode}; output in {run_dir / out_name}")
    return p.returncode


@app.function(image=kernel_image, gpu="H100!", volumes=VOLUMES, secrets=[hf_secret], timeout=3600)
def state_dump(run_id: str, config: str = "dflash_k8_rc1_pb4g8sw_cg2304", dataset: str = "spec_al_mtbench",
               concurrency: int = 8, duration_s: int = 150, every: int = 40, reqs: int = 2, max_dumps: int = 30,
               osl: int = 512):
    """R-067 (E2, docs/state_recovery_eval.md): serve `config` with the read-only GDN record dump on
    (GDN_RC_DUMP_*; gdn_record_commit._maybe_dump), drive it with aiperf, then run
    gdn_state_recovery/analyze_state_recovery.py on the dumps in this container. Only the analysis JSON, the
    server log and the aiperf output go to the results volume (the dumps are ~100 MiB each)."""
    run_dir = Path("/results") / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    dump_dir = Path("/tmp/gdn_dump")
    _write_manifest(run_dir, {"fn": "state_dump", "config": config, "dataset": dataset,
                              "concurrency": concurrency, "every": every, "reqs": reqs, "max_dumps": max_dumps})
    env = _serve_env(config)
    if env.get("GDN_RC_SINGLE_SLOT") != "1":
        raise ValueError(f"{config}: the dump needs a single-slot record/commit config")
    env.update({"GDN_RC_DUMP_DIR": str(dump_dir), "GDN_RC_DUMP_EVERY": str(every),
                "GDN_RC_DUMP_REQS": str(reqs), "GDN_RC_DUMP_MAX": str(max_dumps)})
    with _Server(config, SERVE_CONFIGS[config], run_dir / "server.log", env=env) as srv:
        aiperf_cmd = [
            AIPERF, "profile", "--model", TARGET, "--tokenizer", TARGET, "--tokenizer-revision", TARGET_REVISION,
            "--url", f"localhost:{srv.port}", "--endpoint-type", "chat", "--streaming",
            "--public-dataset", dataset, "--osl", str(osl), "--extra-inputs", "temperature:0",
            "--concurrency", str(concurrency), "--benchmark-duration", str(duration_s),
            "--random-seed", "0", "--no-gpu-telemetry", "--ui-type", "none",
            "--artifact-dir", str(run_dir / "aiperf"),
        ]
        p = subprocess.run(aiperf_cmd, capture_output=True, text=True, timeout=duration_s + 900)
        (run_dir / "aiperf_stdout.txt").write_text(p.stdout + "\n--- stderr ---\n" + p.stderr)
    dumps = sorted(dump_dir.glob("dump_*.pt"))
    print(f"dumps: {len(dumps)}", flush=True)
    if not dumps:
        results.commit()
        raise RuntimeError(f"state_dump: no dumps written; see {run_dir / 'server.log'}")
    a = subprocess.run(["python", "-I", "/root/gdn_state_recovery/analyze_state_recovery.py", str(dump_dir),
                        str(run_dir / "state_recovery_numerics.json")], capture_output=True, text=True)
    (run_dir / "analysis.txt").write_text(a.stdout + "\n--- stderr ---\n" + a.stderr)
    results.commit()
    print(a.stdout[-8000:])
    print(a.stderr[-3000:])
    if a.returncode != 0:
        raise RuntimeError(f"analyze_state_recovery.py exited with status {a.returncode}")
    return len(dumps)


@app.function(image=image, volumes=VOLUMES, timeout=600)
def src(cmd: str = "python -c 'import vllm; print(vllm.__file__)'"):
    """Read-only source inspection inside the serving image (CPU only, no GPU): runs `cmd` in the
    vLLM package directory and prints its output. Used for $0 source checks (e.g. D-020)."""
    import vllm
    root = Path(vllm.__file__).parent
    p = subprocess.run(cmd, shell=True, cwd=root, capture_output=True, text=True)
    print(p.stdout[-60000:])
    if p.stderr:
        print("--- stderr ---\n" + p.stderr[-5000:])


def _loader_outcome(returncode, stderr):
    """Outcome of a loader_check run: "ok" = exit 0 and no [gdn_rc_boot] line; "fail" = the loader
    refused (exit 1 with its [gdn_rc_boot] line). Anything else, e.g. `code` itself crashing,
    matches neither expectation."""
    refused = "[gdn_rc_boot] " in stderr
    if returncode == 0 and not refused:
        return "ok"
    if returncode == 1 and refused:
        return "fail"
    return f"exit {returncode}" + (" with a [gdn_rc_boot] line" if refused else " without a [gdn_rc_boot] line")


@app.function(image=image, timeout=900)
def loader_check(env_json: str = "{}", config: str = "", code: str = "import vllm", expect: str = "ok"):
    """D-026, CPU only: does the patch loader fail closed? Runs `code` in a fresh interpreter of the
    serving image (so the .pth boot hook runs first) with SERVE_ENV of `config` (optional) updated
    by `env_json`, reports exit code, stdout and stderr, and raises unless the outcome is `expect`
    (REV-005 4a: "ok" or "fail", see _loader_outcome). E.g. env_json='{"KV_SWA_AS_FULL": "1"}' with
    expect="fail"; a delivered config, or no patch variable at all, with expect="ok"."""
    import sys
    if expect not in ("ok", "fail"):
        raise ValueError(f"expect={expect!r}: must be 'ok' or 'fail'")
    env = _serve_env(config) if config else {}
    env.update({k: str(v) for k, v in json.loads(env_json).items()})
    p = subprocess.run([sys.executable, "-c", code], env={**os.environ, **env},
                       capture_output=True, text=True, timeout=600)
    observed = _loader_outcome(p.returncode, p.stderr)
    out = {"config": config or None, "env": env, "code": code, "returncode": p.returncode,
           "expect": expect, "observed": observed}
    print("[loader_check] " + json.dumps(out), flush=True)
    print(f"--- stdout ---\n{p.stdout[-4000:]}\n--- stderr ---\n{p.stderr[-8000:]}", flush=True)
    if observed != expect:
        raise RuntimeError(f"loader_check: expected {expect!r}, observed {observed!r}")
    return {**out, "stdout": p.stdout[-4000:], "stderr": p.stderr[-8000:]}


@app.function(image=image, gpu="H100!", volumes=VOLUMES, secrets=[hf_secret], timeout=1800)
def pyspy(run_id: str, config: str = "dflash_k8_stA_cg2304", concurrency: int = 128,
          warmup_s: int = 40, record_s: int = 15, dataset: str = "spec_al_gsm8k", osl: int = 512):
    """R-031p (B3): Python stack sampling of the server processes under steady load, to see what the
    CPU does while the GPU idles (R-031: 23 ms/step gap with the static table at k=0).
    py-spy cannot attach under Modal's gVisor (EACCES), so this uses the in-process sampler
    infra/patches/stack_sampler.py (started by the .pth boot hook when PY_SAMPLER_PATH is set):
    sampling starts when the trigger file appears and writes stacks.<pid>.txt per process."""
    run_dir = Path("/results") / run_id / f"{config}_c{concurrency}"
    run_dir.mkdir(parents=True, exist_ok=True)
    trigger = run_dir / "start_sampling"
    trigger.unlink(missing_ok=True)
    env = _serve_env(config)
    env.update({"PY_SAMPLER_PATH": str(run_dir / "stacks"), "PY_SAMPLER_TRIGGER": str(trigger),
                "PY_SAMPLER_DURATION": str(record_s), "PY_SAMPLER_INTERVAL_MS": "5"})
    with _Server(config, SERVE_CONFIGS[config], run_dir / "server.log", env=env) as srv:
        aiperf_cmd = [
            AIPERF, "profile", "--model", TARGET, "--tokenizer", TARGET, "--tokenizer-revision", TARGET_REVISION,
            "--url", f"localhost:{srv.port}", "--endpoint-type", "chat", "--streaming",
            "--public-dataset", dataset, "--osl", str(osl), "--extra-inputs", "temperature:0",
            "--concurrency", str(concurrency), "--benchmark-duration", str(warmup_s + record_s + 30),
            "--random-seed", "0", "--no-gpu-telemetry", "--ui-type", "none",
            "--artifact-dir", str(run_dir / "aiperf"),
        ]
        load = subprocess.Popen(aiperf_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        time.sleep(warmup_s)
        trigger.write_text("go")
        print("sampling started", flush=True)
        time.sleep(record_s + 5)
        out, _ = load.communicate(timeout=1200)
        (run_dir / "aiperf_stdout.txt").write_text(out)
    print("stack files:", sorted(p.name for p in run_dir.glob("stacks.*.txt")), flush=True)
    results.commit()
