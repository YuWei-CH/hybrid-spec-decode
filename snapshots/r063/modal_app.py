"""Modal app for the Inco take-home (Day 1 checkpoint).

Entry points:
  modal run infra/modal_app.py::download_models   # CPU-only: pull weights into a Volume
  modal run infra/modal_app.py::smoke             # H100: baseline vs DFlash quick check
  modal run infra/modal_app.py::sweep             # H100: aiperf concurrency sweep -> Pareto data

Design notes:
- The vLLM server and the client run in the *same* container and talk over
  localhost, so network latency never pollutes tok/s numbers.
- Model weights live in a Volume (downloaded once on a cheap CPU container).
- Every run writes logs + metrics to the `inco-results` Volume under
  /results/<run_id>/; pull them locally with `modal volume get`.
"""

import json
import os
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

import modal

VLLM_VERSION = "0.34.0"
TARGET = "Qwen/Qwen3.5-4B"
DRAFT = "z-lab/Qwen3.5-4B-DFlash"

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
    """CPU-only: download target + draft weights into the hf-cache Volume."""
    from huggingface_hub import snapshot_download

    for repo in (TARGET, DRAFT):
        t0 = time.time()
        path = snapshot_download(repo)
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
    cmd = [
        "vllm", "serve", TARGET,
        "--port", str(port),
        "--max-model-len", "8192",
        "--gpu-memory-utilization", "0.90",
        "--language-model-only",
        *extra_args,
    ]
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
def smoke(run_id: str = "R-003", block_size: int = 8, max_tokens: int = 512):
    """Day 1 checkpoint: does DFlash run in stock vLLM, and is acceptance sane?"""
    run_dir = Path("/results") / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(f"nvidia-smi > {run_dir}/nvidia-smi.txt; pip list 2>/dev/null | "
                   f"grep -iE 'vllm|torch|flashinfer|triton' > {run_dir}/versions.txt",
                   shell=True)

    spec = json.dumps({"method": "dflash", "model": DRAFT, "num_speculative_tokens": block_size})
    out = {
        "baseline": _run_config("baseline", [], run_dir, max_tokens),
        "dflash": _run_config(f"dflash_k{block_size}", ["--speculative-config", spec], run_dir, max_tokens),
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
    "--gpu-memory-utilization", "0.90",
    "--language-model-only",
    "--max-num-seqs", "256",     # default is 128; must cover the top of the sweep
    "--async-scheduling",        # explicit: hard-fails if unsupported -> direct evidence
]


def _dflash(k, cg_cap=None, **spec_extra):
    """DFlash with k drafted tokens. cg_cap raises the CUDA-graph capture cap;
    spec_extra adds speculative-config keys (e.g. enable_adaptive_verification=True)."""
    args = ["--speculative-config",
            json.dumps({"method": "dflash", "model": DRAFT, "num_speculative_tokens": k, **spec_extra})]
    if cg_cap:
        args += ["--max-cudagraph-capture-size", str(cg_cap)]
    return args


def _spec(method, k, cg_cap, **extra):
    """Non-DFlash drafters (ngram_gpu / suffix): no draft model; cg_cap = 256 * (1 + k)."""
    return ["--speculative-config", json.dumps({"method": method, "num_speculative_tokens": k, **extra}),
            "--max-cudagraph-capture-size", str(cg_cap)]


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
    "dflash_k8_av_cg2304": _dflash(8, cg_cap=2304, enable_adaptive_verification=True),
    "dflash_k16_av_cg4352": _dflash(16, cg_cap=4352, enable_adaptive_verification=True),
    # C-002: same server args as dflash_k8_av_cg2304; behaviour differs only via SERVE_ENV.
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
    # side). 2x2 with dflash_k8_cg2304 / dflash_k8_avfix_cg2304 / dflash_k8_rc1_cg2304.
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
    # R-036 (C-010): batched prefill admission (env PREFILL_INTERVAL / PREFILL_MIN_RUNNING)
    "baseline_pb4": [],
    "dflash_k8_rc1_pb2_cg2304": _dflash(8, cg_cap=2304),
    "dflash_k8_rc1_pb4_cg2304": _dflash(8, cg_cap=2304),
    "dflash_k8_rc1_pb8_cg2304": _dflash(8, cg_cap=2304),
    # R-037: request a layer-outermost KV cache layout (VLLM_KV_CACHE_LAYOUT=LBHNC). With DFlash the
    # draft layers add page sizes, the default block-outermost layout then takes the "packed" grouping
    # path -> 38 KV cache groups (no-spec: 4), and the scheduler's per-group Python bookkeeping
    # costs 7-18 ms/step (R-031s). LBHNC is block-compact but not block-outermost.
    "dflash_k8_lbhnc_cg2304": _dflash(8, cg_cap=2304),
    "dflash_k8_rc1_lbhnc_cg2304": _dflash(8, cg_cap=2304),
    # R-038 (C-011): KV cache group size override (KV_GROUP_SIZE=8: the target's natural 24 GDN / 8 attn)
    "dflash_k8_rc1_g8_cg2304": _dflash(8, cg_cap=2304),
    "dflash_k8_rc1_g8lb_cg2304": _dflash(8, cg_cap=2304),
    "dflash_k8_rc1_pb4g8_cg2304": _dflash(8, cg_cap=2304),
    # R-039: C-011 / C-010 correctness (retention 576 for the multi-turn checkpoint-reuse test)
    "dflash_k8_rc1_g8_cg2304_ret": _dflash(8, cg_cap=2304) + ["--prefix-cache-retention-interval", "576"],
    "dflash_k8_rc1_pb4g8_cg2304_ret": _dflash(8, cg_cap=2304) + ["--prefix-cache-retention-interval", "576"],
    # R-040: re-evaluate the compute-side knobs on top of the CPU fixes (C-010 N=4 + C-011 G=8)
    "dflash_k8_rc1_pb4g8_stA_cg2304": _dflash(8, cg_cap=2304, num_speculative_tokens_per_batch_size=ST_TABLES["stA"]),
    "dflash_k8_rc1_pb4g8_stC_cg2304": _dflash(8, cg_cap=2304, num_speculative_tokens_per_batch_size=ST_TABLES["stC"]),
    "dflash_k8_rc1_pb4g8_avfix_cg2304": _dflash(8, cg_cap=2304, enable_adaptive_verification=True),
    "dflash_k8_rc1_pb8g8_cg2304": _dflash(8, cg_cap=2304),
    # R-041: max_num_seqs 512 on top of the CPU fixes (C-011 also gave +30% KV capacity)
    "dflash_k8_rc1_pb4g8_s512": _dflash(8, cg_cap=4608) + ["--max-num-seqs", "512"],
    "dflash_k8_rc1_pb4g8_stC_s512": _dflash(8, cg_cap=4608, num_speculative_tokens_per_batch_size=[[1, 64, 8], [65, 512, 4]])
        + ["--max-num-seqs", "512"],
    # R-043 (AV v3 / gate): C-002 v3 = per-R verify slope from self-timed dummy runs;
    # avnt = AV loaded but never trims (gate 10^6): isolates AV's structural cost from trimming.
    "dflash_k8_rc1_pb4g8_av3_cg2304": _dflash(8, cg_cap=2304, enable_adaptive_verification=True),
    "dflash_k8_rc1_pb4g8_avnt_cg2304": _dflash(8, cg_cap=2304, enable_adaptive_verification=True),
    "dflash_k8_rc1_pb4g8_avg48_cg2304": _dflash(8, cg_cap=2304, enable_adaptive_verification=True),
    "dflash_k8_rc1_pb4g8_av3g48_cg2304": _dflash(8, cg_cap=2304, enable_adaptive_verification=True),
    # R-044 (C-012, fourth wall): drafter SWA layers promoted to full-attention allocation so the
    # drafter's 6 layers form one KV bucket (sw = KV_SWA_AS_FULL=1).
    "dflash_k8_rc1_pb4g8sw_cg2304": _dflash(8, cg_cap=2304),
    # R-046 (C-014): AV on the C-012 base; avc = non-blocking confidence D2H; avntc = C-014 + never trim
    "dflash_k8_rc1_pb4g8sw_avfix_cg2304": _dflash(8, cg_cap=2304, enable_adaptive_verification=True),
    "dflash_k8_rc1_pb4g8sw_avc_cg2304": _dflash(8, cg_cap=2304, enable_adaptive_verification=True),
    "dflash_k8_rc1_pb4g8sw_avntc_cg2304": _dflash(8, cg_cap=2304, enable_adaptive_verification=True),
    # R-048 (C-015): + uniform decode graphs next to AV's varlen graphs (d = C-014 + C-015)
    "dflash_k8_rc1_pb4g8sw_avd_cg2304": _dflash(8, cg_cap=2304, enable_adaptive_verification=True),
    "dflash_k8_rc1_pb4g8sw_avntd_cg2304": _dflash(8, cg_cap=2304, enable_adaptive_verification=True),
    "dflash_k8_rc1_pb4g8sw_avdg16_cg2304": _dflash(8, cg_cap=2304, enable_adaptive_verification=True),
    "dflash_k8_rc1_pb4g8sw_avdg16v_cg2304": _dflash(8, cg_cap=2304, enable_adaptive_verification=True),  # + C-016
    "dflash_k8_rc1_pb4g8sw_cg2304_ret": _dflash(8, cg_cap=2304) + ["--prefix-cache-retention-interval", "576"],
    "dflash_k8_rc1_pb4g8sw_s512": _dflash(8, cg_cap=4608) + ["--max-num-seqs", "512"],
    "dflash_k8_rc1_pb4g8sw_stC_s512": _dflash(8, cg_cap=4608, num_speculative_tokens_per_batch_size=[[1, 64, 8], [65, 512, 4]])
        + ["--max-num-seqs", "512"],
    # table C caps k at 4 above 64 requests, so no step needs more than 512 x 5 = 2560 tokens: a
    # 4608-token capture cap only buys ~4 GiB of unused graph memory (R-045: ~2.1 MB per token).
    "dflash_k8_rc1_pb4g8sw_stC_s512cg2560": _dflash(8, cg_cap=2560, num_speculative_tokens_per_batch_size=[[1, 64, 8], [65, 512, 4]])
        + ["--max-num-seqs", "512"],
    # C-013 (LOSSY, opt-in): GDN recurrent state stored in bf16 instead of the model's fp32
    # (Qwen3.5 config sets mamba_ssm_dtype=float32). Halves the 24 GDN pages per request and the
    # state read/write traffic per decode step. Must be judged together with GSM8K accuracy.
    "baseline_ssm16": ["--mamba-ssm-cache-dtype", "bfloat16"],
    # R-056: is no-spec's per-process bistability at c=256 (R-055) caused by FlashInfer's startup autotune?
    "baseline_noat": ["--disable-flashinfer-autotune"],
    "baseline_noat_s512": ["--disable-flashinfer-autotune", "--max-num-seqs", "512"],
    "dflash_k8_rc1_pb4g8sw_ssm16_cg2304": _dflash(8, cg_cap=2304) + ["--mamba-ssm-cache-dtype", "bfloat16"],
    "ngram_k4_cpu_old": ["--speculative-config", json.dumps(
        {"method": "ngram", "num_speculative_tokens": 4, "prompt_lookup_max": 4, "prompt_lookup_min": 2})],
}


# Per-config environment for the server process (patch toggles).
SERVE_ENV = {
    "dflash_k8_avfix_cg2304": {"AV_REQUEST_AWARE": "1"},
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
                                  "GDN_RC_SINGLE_SLOT_ALIGN": "1", "GDN_RC_MAX_REQS": "512"},
    "dflash_k8_rc1nb_cg2304": {"GDN_RECORD_COMMIT": "1", "GDN_RC_SINGLE_SLOT": "1",
                               "GDN_RC_SINGLE_SLOT_ALIGN": "1", "GDN_RC_NO_BOUNDARY": "1"},
    "dflash_k8_rc1sync_cg2304": {"GDN_RECORD_COMMIT": "1", "GDN_RC_SINGLE_SLOT": "1",
                                 "GDN_RC_SINGLE_SLOT_ALIGN": "1"},
    **{f"dflash_k8_rc1_{t}_cg2304": dict(_RC1_ENV) for t in ST_TABLES},
    "ngram_k4_rc1": dict(_RC1_ENV),
    "dflash_k8_rc1_tp_cg2304": dict(_RC1_ENV),
    "baseline_pb4": {"PREFILL_INTERVAL": "4"},
    "dflash_k8_lbhnc_cg2304": {"VLLM_KV_CACHE_LAYOUT": "LBHNC"},
    "dflash_k8_rc1_g8_cg2304": {**_RC1_ENV, "KV_GROUP_SIZE": "8"},
    "dflash_k8_rc1_g8lb_cg2304": {**_RC1_ENV, "KV_GROUP_SIZE": "8", "VLLM_KV_CACHE_LAYOUT": "LBHNC"},
    "dflash_k8_rc1_pb4g8_cg2304": {**_RC1_ENV, "KV_GROUP_SIZE": "8", "PREFILL_INTERVAL": "4"},
    "dflash_k8_rc1_g8_cg2304_ret": {**_RC1_ENV, "KV_GROUP_SIZE": "8"},
    "dflash_k8_rc1_pb4g8_stA_cg2304": {**_RC1_ENV, "KV_GROUP_SIZE": "8", "PREFILL_INTERVAL": "4"},
    "dflash_k8_rc1_pb4g8_stC_cg2304": {**_RC1_ENV, "KV_GROUP_SIZE": "8", "PREFILL_INTERVAL": "4"},
    "dflash_k8_rc1_pb4g8_avfix_cg2304": {**_RC1_ENV, "KV_GROUP_SIZE": "8", "PREFILL_INTERVAL": "4",
                                         "AV_REQUEST_AWARE": "1"},
    "dflash_k8_rc1_pb8g8_cg2304": {**_RC1_ENV, "KV_GROUP_SIZE": "8", "PREFILL_INTERVAL": "8"},
    "dflash_k8_rc1_pb4g8_s512": {**_RC1_ENV, "KV_GROUP_SIZE": "8", "PREFILL_INTERVAL": "4", "GDN_RC_MAX_REQS": "512"},
    "dflash_k8_rc1_pb4g8_stC_s512": {**_RC1_ENV, "KV_GROUP_SIZE": "8", "PREFILL_INTERVAL": "4", "GDN_RC_MAX_REQS": "512"},
    "dflash_k8_rc1_pb4g8_cg2304_ret": {**_RC1_ENV, "KV_GROUP_SIZE": "8", "PREFILL_INTERVAL": "4"},
    "dflash_k8_rc1_pb4g8_av3_cg2304": {**_RC1_ENV, "KV_GROUP_SIZE": "8", "PREFILL_INTERVAL": "4", "AV_REQUEST_AWARE": "1", "AV_RA_PROFILE2D": "1"},
    "dflash_k8_rc1_pb4g8_avnt_cg2304": {**_RC1_ENV, "KV_GROUP_SIZE": "8", "PREFILL_INTERVAL": "4", "AV_REQUEST_AWARE": "1", "AV_MIN_REQS": "1000000"},
    "dflash_k8_rc1_pb4g8_avg48_cg2304": {**_RC1_ENV, "KV_GROUP_SIZE": "8", "PREFILL_INTERVAL": "4", "AV_REQUEST_AWARE": "1", "AV_MIN_REQS": "48"},
    "dflash_k8_rc1_pb4g8_av3g48_cg2304": {**_RC1_ENV, "KV_GROUP_SIZE": "8", "PREFILL_INTERVAL": "4", "AV_REQUEST_AWARE": "1", "AV_RA_PROFILE2D": "1",
                                          "AV_MIN_REQS": "48"},
    "dflash_k8_rc1_pb4g8sw_ssm16_cg2304": {**_RC1_ENV, "KV_GROUP_SIZE": "8", "PREFILL_INTERVAL": "4",
                                           "KV_SWA_AS_FULL": "1"},
    "dflash_k8_rc1_pb4g8sw_avd_cg2304": {**_RC1_ENV, "KV_GROUP_SIZE": "8", "PREFILL_INTERVAL": "4", "KV_SWA_AS_FULL": "1", "AV_REQUEST_AWARE": "1", "AV_ASYNC_CONF": "1", "AV_DUAL_GRAPHS": "1"},
    "dflash_k8_rc1_pb4g8sw_avntd_cg2304": {**_RC1_ENV, "KV_GROUP_SIZE": "8", "PREFILL_INTERVAL": "4", "KV_SWA_AS_FULL": "1", "AV_REQUEST_AWARE": "1", "AV_ASYNC_CONF": "1", "AV_DUAL_GRAPHS": "1", "AV_MIN_REQS": "1000000"},
    "dflash_k8_rc1_pb4g8sw_avdg16v_cg2304": {**_RC1_ENV, "KV_GROUP_SIZE": "8", "PREFILL_INTERVAL": "4", "KV_SWA_AS_FULL": "1", "AV_REQUEST_AWARE": "1", "AV_ASYNC_CONF": "1", "AV_DUAL_GRAPHS": "1", "AV_MIN_REQS": "16", "AV_VARLEN_REQ_GRID": "1"},
    "dflash_k8_rc1_pb4g8sw_avdg16_cg2304": {**_RC1_ENV, "KV_GROUP_SIZE": "8", "PREFILL_INTERVAL": "4", "KV_SWA_AS_FULL": "1", "AV_REQUEST_AWARE": "1", "AV_ASYNC_CONF": "1", "AV_DUAL_GRAPHS": "1", "AV_MIN_REQS": "16"},
    "dflash_k8_rc1_pb4g8sw_avfix_cg2304": {**_RC1_ENV, "KV_GROUP_SIZE": "8", "PREFILL_INTERVAL": "4", "KV_SWA_AS_FULL": "1", "AV_REQUEST_AWARE": "1"},
    "dflash_k8_rc1_pb4g8sw_avc_cg2304": {**_RC1_ENV, "KV_GROUP_SIZE": "8", "PREFILL_INTERVAL": "4", "KV_SWA_AS_FULL": "1", "AV_REQUEST_AWARE": "1", "AV_ASYNC_CONF": "1"},
    "dflash_k8_rc1_pb4g8sw_avntc_cg2304": {**_RC1_ENV, "KV_GROUP_SIZE": "8", "PREFILL_INTERVAL": "4", "KV_SWA_AS_FULL": "1", "AV_REQUEST_AWARE": "1", "AV_ASYNC_CONF": "1", "AV_MIN_REQS": "1000000"},
    "dflash_k8_rc1_pb4g8sw_cg2304": {**_RC1_ENV, "KV_GROUP_SIZE": "8", "PREFILL_INTERVAL": "4", "KV_SWA_AS_FULL": "1"},
    "dflash_k8_rc1_pb4g8sw_cg2304_ret": {**_RC1_ENV, "KV_GROUP_SIZE": "8", "PREFILL_INTERVAL": "4", "KV_SWA_AS_FULL": "1"},
    "dflash_k8_rc1_pb4g8sw_s512": {**_RC1_ENV, "KV_GROUP_SIZE": "8", "PREFILL_INTERVAL": "4", "KV_SWA_AS_FULL": "1", "GDN_RC_MAX_REQS": "512"},
    "dflash_k8_rc1_pb4g8sw_stC_s512cg2560": {**_RC1_ENV, "KV_GROUP_SIZE": "8", "PREFILL_INTERVAL": "4",
                                             "KV_SWA_AS_FULL": "1", "GDN_RC_MAX_REQS": "512"},
    "dflash_k8_rc1_pb4g8sw_stC_s512": {**_RC1_ENV, "KV_GROUP_SIZE": "8", "PREFILL_INTERVAL": "4", "KV_SWA_AS_FULL": "1", "GDN_RC_MAX_REQS": "512"},
    "dflash_k8_rc1_lbhnc_cg2304": {**_RC1_ENV, "VLLM_KV_CACHE_LAYOUT": "LBHNC"},
    "dflash_k8_rc1_pb2_cg2304": {**_RC1_ENV, "PREFILL_INTERVAL": "2"},
    "dflash_k8_rc1_pb4_cg2304": {**_RC1_ENV, "PREFILL_INTERVAL": "4"},
    "dflash_k8_rc1_pb8_cg2304": {**_RC1_ENV, "PREFILL_INTERVAL": "8"},
    "suffix_k8_rc1": dict(_RC1_ENV),
    "dflash_k8_rc1loop_cg2304": {"GDN_RECORD_COMMIT": "1", "GDN_RC_SINGLE_SLOT": "1",
                                 "GDN_RC_SINGLE_SLOT_ALIGN": "1", "GDN_RC_COMMIT_BATCHED": "0"},
    "dflash_k8_rc1avfix_cg2304": {"GDN_RECORD_COMMIT": "1", "GDN_RC_SINGLE_SLOT": "1",
                                  "GDN_RC_SINGLE_SLOT_ALIGN": "1", "AV_REQUEST_AWARE": "1"},
    "dflash_k8_rc1av_cg2304": {"GDN_RECORD_COMMIT": "1", "GDN_RC_SINGLE_SLOT": "1",
                               "GDN_RC_SINGLE_SLOT_ALIGN": "1"},
}


class _Server:
    """Context manager: start `vllm serve` with a config, stop it on exit."""

    def __init__(self, name, extra_args, log_path, port=8000, env=None):
        self.cmd = ["vllm", "serve", TARGET, "--port", str(port), *COMMON_SERVE_ARGS, *extra_args]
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


def _write_manifest(run_dir, args):
    """Review finding 13: what exactly produced this run (code, models, hardware)."""
    import hashlib
    import platform
    man = {"args": args, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "python": platform.python_version()}
    man["patches_sha256"] = {f.name: hashlib.sha256(f.read_bytes()).hexdigest()[:16]
                             for f in sorted(Path("/opt/patches").glob("*.py"))}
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


@app.function(image=image, gpu="H100!", volumes=VOLUMES, secrets=[hf_secret], timeout=3 * 3600)
def sweep(run_id: str = "R-004",
          configs: str = "baseline,dflash_k8,dflash_k4",
          concurrencies: str = "1,2,4,8,16,32,64,128,256",
          dataset: str = "spec_al_gsm8k",
          osl: int = 512,
          av_trace: bool = False,
          min_requests: int = 32):
    """For each server config: start vLLM once, then sweep client concurrency with aiperf.

    av_trace=True sets AV_TRACE_PATH so the adaptive-verification instrumentation
    (infra/patches/av_instrument.py) logs to <run_dir>/<config>.av_trace.jsonl."""
    run_dir = Path("/results") / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(f"nvidia-smi > {run_dir}/nvidia-smi.txt; pip list 2>/dev/null | "
                   f"grep -iE 'vllm|torch|flashinfer|triton' > {run_dir}/versions.txt; "
                   f"{AIPERF} --version > {run_dir}/aiperf_version.txt 2>&1", shell=True)
    rows_path = run_dir / "sweep.jsonl"
    concs = [int(c) for c in concurrencies.split(",")]
    _write_manifest(run_dir, {"fn": "sweep", "configs": configs, "concurrencies": concurrencies,
                              "dataset": dataset, "osl": osl, "min_requests": min_requests})
    # R-040b ran on an H200 although gpu="H100" was requested (Modal may upgrade); pinned to
    # "H100!" since, and every row now records the GPU it ran on.
    gpu_name = subprocess.run("nvidia-smi --query-gpu=name --format=csv,noheader", shell=True,
                              capture_output=True, text=True).stdout.strip()
    print(f"GPU: {gpu_name}", flush=True)

    for name in configs.split(","):
        try:
            env = dict(SERVE_ENV.get(name, {}))
            if av_trace:
                env["AV_TRACE_PATH"] = str(run_dir / f"{name}.av_trace.jsonl")
            with _Server(name, SERVE_CONFIGS[name], run_dir / f"{name}.server.log", env=env) as srv:
                for c in concs:
                    art = run_dir / name / f"c{c}"
                    if art.exists():  # review finding 12: never read a previous attempt's export
                        shutil.rmtree(art)
                    n_req = max(min_requests, 4 * c)
                    cmd = [
                        AIPERF, "profile",
                        "--model", TARGET, "--tokenizer", TARGET,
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

                    row = {"config": name, "concurrency": c, "requests": n_req, "wall_s": wall, "gpu": gpu_name,
                           "returncode": p.returncode, "aiperf_cmd": cmd,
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
                    with open(rows_path, "a") as f:
                        f.write(json.dumps(row) + "\n")
                    print(f"[{name}] c={c:>3} rc={p.returncode} "
                          f"tok/s/gpu={row.get('output_token_throughput')} "
                          f"tok/s/user={row.get('output_token_throughput_per_user')} "
                          f"accept_len={row['accept_len']} ({wall:.0f}s)", flush=True)
        except Exception as e:  # one broken config must not kill the rest of the sweep
            print(f"[{name}] FAILED: {type(e).__name__}: {e}", flush=True)
            with open(rows_path, "a") as f:
                f.write(json.dumps({"config": name, "error": f"{type(e).__name__}: {e}"}) + "\n")
        results.commit()  # persist after each config so partial results survive a crash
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
def profile(run_id: str = "R-005",
            config: str = "dflash_k8",
            concurrency: int = 64,
            warmup_s: int = 20,
            max_iterations: int = 100,
            dataset: str = "spec_al_gsm8k",
            osl: int = 512):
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

    srv = _Server(config, [*SERVE_CONFIGS[config], "--profiler-config.profiler", "cuda"],
                  run_dir / "server.log", env=SERVE_ENV.get(config))
    srv.cmd = nsys_prefix + srv.cmd
    with srv:
        aiperf_cmd = [
            AIPERF, "profile", "--model", TARGET, "--tokenizer", TARGET,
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
def quality(run_id: str = "R-010",
            configs: str = "baseline,dflash_k8_cg2304,dflash_k8_avfix_cg2304",
            n: int = 200, concurrency: int = 32, max_tokens: int = 1024,
            baseline_repeat_concurrency: int = 8, ref: str = "baseline"):
    """GSM8K accuracy + greedy output identity vs baseline. The baseline is also re-run at a
    different concurrency to measure how much outputs change from batch shape alone."""
    import numpy as np
    run_dir = Path("/results") / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_manifest(run_dir, {"fn": "quality", "configs": configs, "n": n, "concurrency": concurrency, "ref": ref})
    items = _gsm8k(n)
    outputs = {}
    plan = [(c, concurrency) for c in configs.split(",")]
    if baseline_repeat_concurrency:
        plan.insert(1, ("baseline", baseline_repeat_concurrency))
    for name, conc in plan:
        tag = f"{name}@c{conc}"
        try:
            # restart per (config, concurrency) only when the config changes
            with _Server(name, SERVE_CONFIGS[name], run_dir / f"{tag}.server.log",
                         env=SERVE_ENV.get(name)) as srv:
                t0 = time.time()
                res = _run_gsm8k(srv.port, items, conc, max_tokens)
                outputs[tag] = res
                acc = np.mean([_num_eq(_extract_answer(t), gold) for (t, _), (_, gold) in zip(res, items)])
                print(f"[{tag}] GSM8K acc={acc:.3f} ({time.time() - t0:.0f}s)", flush=True)
        except Exception as e:
            print(f"[{tag}] FAILED: {type(e).__name__}: {e}", flush=True)
    ref_tag = f"{ref}@c{concurrency}"
    summary = {"n": n, "max_tokens": max_tokens, "ref": ref_tag, "results": {}}
    for tag, res in outputs.items():
        acc = float(np.mean([_num_eq(_extract_answer(t), gold) for (t, _), (_, gold) in zip(res, items)]))
        entry = {"accuracy": acc, "mean_tokens": float(np.mean([k for _, k in res]))}
        if ref_tag in outputs and tag != ref_tag:
            ref = outputs[ref_tag]
            same = [a == b for (a, _), (b, _) in zip(res, ref)]
            same_ans = [_extract_answer(a) == _extract_answer(b) for (a, _), (b, _) in zip(res, ref)]
            first_div = [next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
                         for (a, _), (b, _) in zip(res, ref) if a != b]
            entry.update({"identical_text_vs_ref": float(np.mean(same)),
                          "same_answer_vs_ref": float(np.mean(same_ans)),
                          "median_first_divergence_char": float(np.median(first_div)) if first_div else None})
        summary["results"][tag] = entry
    problems = [f"{name}@c{conc}: missing" for name, conc in plan if f"{name}@c{conc}" not in outputs]
    problems += [f"{tag}: {len(res)}/{len(items)} samples" for tag, res in outputs.items() if len(res) != len(items)]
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
def multiturn(run_id: str = "R-021",
              configs: str = "dflash_k8_tri_cg2304,dflash_k8_rc_cg2304",
              n: int = 60, max_tokens1: int = 400, max_tokens2: int = 160,
              ref: str = "dflash_k8_tri_cg2304"):
    """Two-turn conversations at c=1, fed as token ids so turn 2's prompt is EXACTLY
    turn-1 prompt + turn-1 output + a follow-up. The long preamble puts the turn-1 prompt at
    ~450-560 tokens, so the first 576-token mamba block boundary is crossed during turn-1
    DECODE; turn 2 then hits that block in the prefix cache and starts from the state that
    was checkpointed at decode time (mamba 'align' mode). Compares turn-2 outputs vs `ref`."""
    run_dir = Path("/results") / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_manifest(run_dir, {"fn": "multiturn", "configs": configs, "n": n, "ref": ref})
    items = _gsm8k(n)
    follow = "\n\nPlease double-check every arithmetic step above and restate the final answer."
    out = {}
    for name in configs.split(","):
        try:
            with _Server(name, SERVE_CONFIGS[name], run_dir / f"{name}.server.log",
                         env=SERVE_ENV.get(name)) as srv:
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

kernel_image = image.add_local_dir("kernels", "/root/kernels")  # mounted at runtime, no rebuild


@app.function(image=kernel_image, gpu="H100!", volumes=VOLUMES, timeout=1800)
def gdn_kernel_test(run_id: str = "R-012", bench_bs: str = "1,8,32,64,128", steps: int = 9, n_accept: int = 6):
    T = steps  # Modal CLI lowercases parameter names, so avoid a capital T
    import sys
    sys.path.insert(0, "/root/kernels")
    import gdn_recover as g
    run_dir = Path("/results") / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    out = {"correctness": [g.check_correctness(B=4, T=T), g.check_correctness(B=3, T=17)],
           "bench": g.bench(Bs=tuple(int(x) for x in bench_bs.split(",")), T=T, n_accept=n_accept)}
    (run_dir / "gdn_kernel.json").write_text(json.dumps(out, indent=1))
    results.commit()
    print(json.dumps(out, indent=1))
    return out


@app.function(image=kernel_image, gpu="H100!", volumes=VOLUMES, timeout=1800)
def gdn_rc_unit_test(run_id: str = "R-013a", script: str = "test_gdn_rc_vs_upstream.py"):
    """C-004 vs upstream Triton GDN MTP kernel, inside the vLLM image (no server).
    `script` selects another file in kernels/ (e.g. bench_record_tile.py for R-019)."""
    run_dir = Path("/results") / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    p = subprocess.run(["python", f"/root/kernels/{script}"], capture_output=True, text=True)
    out_name = "unit_test.txt" if script.startswith("test_") else script.replace(".py", ".txt")
    (run_dir / out_name).write_text(p.stdout + "\n--- stderr ---\n" + p.stderr)
    results.commit()
    print(p.stdout[-6000:])
    print(p.stderr[-3000:])
    return p.returncode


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


@app.function(image=image, gpu="H100!", volumes=VOLUMES, secrets=[hf_secret], timeout=1800)
def pyspy(run_id: str = "R-031p", config: str = "dflash_k8_stA_cg2304", concurrency: int = 128,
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
    env = dict(SERVE_ENV.get(config, {}))
    env.update({"PY_SAMPLER_PATH": str(run_dir / "stacks"), "PY_SAMPLER_TRIGGER": str(trigger),
                "PY_SAMPLER_DURATION": str(record_s), "PY_SAMPLER_INTERVAL_MS": "5"})
    with _Server(config, SERVE_CONFIGS[config], run_dir / "server.log", env=env) as srv:
        aiperf_cmd = [
            AIPERF, "profile", "--model", TARGET, "--tokenizer", TARGET,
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
