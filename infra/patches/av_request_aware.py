"""C-002: request-aware verify cost model for vLLM adaptive verification.

Problem (R-008): AdaptiveVerificationManager profiles the verify cost as a 1-D curve
over target-token count using dummy batches of N requests x 1 token, then prices real
verify batches of R requests x (1+V) tokens by their token count alone. On hybrid
(GDN/Mamba) models an extra *request* costs a full recurrent-state read/write while an
extra verified *token* inside a request is much cheaper, so the curve over-prices
drafts below ~max_num_reqs tokens (over-trimming at low/mid concurrency) and is nearly
flat above it (no trimming at high concurrency).

Fix: also profile the full-verification shape (R requests x (1+k) tokens, via
`_dummy_run(uniform_decode=True)`) and price a pure-decode batch of R requests with b
admitted drafts by interpolating, at fixed R, between the two measured shapes:

    verify(R, b) = c1(R) + b / (R * k) * (cfull(R) - c1(R))

c1(R)    = forward ms of R requests x 1 token   (no drafts verified)
cfull(R) = forward ms of R requests x (1+k)     (all drafts verified)

Batches that also carry prefill tokens (non-draft tokens != R) keep the upstream 1-D
table, so the change can only affect pure decode steps. The first 1-D fallback and, every
1000 AV steps, the decode_2d / fallback_1d / gated counts are printed to stderr, so a run's
log shows whether the 2-D model actually priced the decode steps.

Enabled when AV_REQUEST_AWARE=1 in the server environment; otherwise a no-op.

v3 (AV_RA_PROFILE2D=1, 2026-11-28, after R-040): v2 prices every verified draft token at the
slope measured at R = max_num_reqs (compute-bound regime) for *all* R. At small R the step is
memory-bound and an extra verified token is almost free, so v2 over-trims there (R-040: AL -4%
and tok/s -3..-7% at c<=32). vLLM never times uniform-decode dummy runs (R-009b), so v3 times
them itself after the upstream profile: wall time (sync'd) of R x 1 and R x (1+k) dummy runs
for R = 1, 2, 4, ..., max_num_reqs; the per-token slope at R is their difference / (R*k).
Both runs include the same drafter call, which cancels in the difference.

Gate (AV_MIN_REQS=M): batches with fewer than M requests are never trimmed (no sort either).

C-014 (AV_ASYNC_CONF=1, non-blocking confidence D2H) was removed on 2026-11-29: R-046 measured
no gain on 4 machines, and it changed semantics (about 49% of steps published no new confidence
snapshot). AV_ASYNC_CONF now fails at install; the version tested in R-063 is in snapshots/r063/.

C-015 (AV_DUAL_GRAPHS=1, after R-047p): with AV, vLLM captures only token-keyed *varlen* decode
graphs with num_reqs = min(num_tokens, max_num_reqs) (worst case: 1 token per request), instead of
the per-request-count uniform decode graphs. An untrimmed c=32 batch (288 tokens) then replays a
graph sized for 256 requests: every per-request kernel (GDN state, attention metadata) does 8x
the work. That is AV's "structural" cost (R-044: -11..-17% at c=32 even when nothing is trimmed).
Fix: build both dispatch tables. Untrimmed batches are uniform (the runner computes the uniform
query length from the *trimmed* token count, so a trimmed batch is never uniform) and dispatch()
already tries the uniform table first; trimmed batches fall through to the varlen graphs.

C-016 (AV_VARLEN_REQ_GRID=1, needs C-015, after R-050): *trimmed* batches still replay varlen
graphs padded to num_reqs = min(T, max_num_reqs) (c=16..32 kept a 3..6% loss). For every varlen
token size T, also capture variants with num_reqs = ceil(T/q) * {1, 1.5, 2, 3, 4.5} (q = 1 + k),
and order each size's candidates by ascending num_reqs so dispatch() (first compatible
descriptor of the smallest captured T >= num_tokens) takes the tightest request padding.
"""

import json
import os
import sys
import time
from collections import defaultdict

import numpy as np

_STATS = {"steps": 0, "decode_2d": 0, "fallback_1d": 0, "gated": 0}
_STATS_EVERY = 1000  # AV steps between stderr stats lines
_PROFILE2D = os.environ.get("AV_RA_PROFILE2D") == "1"
_MIN_REQS = int(os.environ.get("AV_MIN_REQS", "0") or 0)
_DUAL_GRAPHS = os.environ.get("AV_DUAL_GRAPHS") == "1"
_VARLEN_REQ_GRID = os.environ.get("AV_VARLEN_REQ_GRID") == "1"
_RUNNER_MOD = "vllm.v1.worker.gpu.model_runner"


def _err(rec):
    print(f"[av_ra] {json.dumps(rec)}", file=sys.stderr, flush=True)


def _stats_tick():
    if _STATS["steps"] % _STATS_EVERY == 0:
        _err({"type": "request_aware_stats", **_STATS, "t": round(time.time(), 1)})


def _patch_runner(mod):
    """v3: after the upstream AV profile, time R x 1 and R x (1+k) dummy runs ourselves."""
    import torch
    import vllm.envs as envs
    cls = mod.GPUModelRunner
    orig = cls.profile_adaptive_verification

    def profile_adaptive_verification(self):
        orig(self)
        av = self.adaptive_verification
        try:
            q = int(self.decode_query_len)
            max_reqs, max_tok = int(self.max_num_reqs), int(self.max_num_tokens)
            ctx = envs.VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN
            rs, r = [], 1
            while r <= max_reqs and r * q <= max_tok:
                rs.append(r)
                r *= 2
            if rs and rs[-1] != max_reqs and max_reqs * q <= max_tok:
                rs.append(max_reqs)

            def timed(**kw):
                ts = []
                for _ in range(6):
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    self._dummy_run(**kw, context_len=ctx, skip_eplb=True)
                    torch.cuda.synchronize()
                    ts.append((time.perf_counter() - t0) * 1e3)
                return float(np.median(ts[1:]))

            t1 = [timed(num_tokens=r) for r in rs]
            tq = [timed(num_tokens=r * q, uniform_decode=True) for r in rs]
            slopes = [max(b - a, 0.0) / (r * (q - 1)) for r, a, b in zip(rs, t1, tq)]
            av._ra_slope = (np.array(rs, dtype=np.float64), np.array(slopes, dtype=np.float64))
            rec = {"type": "profile2d", "q": q, "R": rs, "t1_ms": [round(x, 3) for x in t1],
                   "tq_ms": [round(x, 3) for x in tq], "slope_ms_per_tok": [round(x, 5) for x in slopes]}
        except Exception as e:  # never break startup: fall back to v2
            av._ra_slope = None
            rec = {"type": "profile2d", "status": f"failed: {e!r}"}
        _err(rec)
        _log(rec)

    cls.profile_adaptive_verification = profile_adaptive_verification
    _err({"type": "profile2d_installed"})


def _add_varlen_req_grid(self, cu):
    """C-016: request-count variants of the varlen decode graphs + rebuilt token-keyed dispatch."""
    from dataclasses import replace
    from itertools import groupby
    FULL, PW = cu.CUDAGraphMode.FULL, cu.CUDAGraphMode.PIECEWISE
    q = int(self.decode_query_len)
    full = self._capture_descs.get(FULL, [])
    have = set(full)
    new = []
    for d in full:
        if d.uniform_token_count is not None or d.max_query_len is None or d.num_reqs is None:
            continue  # only varlen decode descriptors
        base = -(-d.num_tokens // q)
        for f in (1.0, 1.5, 2.0, 3.0, 4.5):
            r = int(-(-base * f // 1))
            if r < d.num_reqs:
                v = replace(d, num_reqs=r)
                if v not in have:
                    have.add(v)
                    new.append(v)
    self._capture_descs[FULL] = sorted(full + new, key=lambda d: d.num_tokens, reverse=True)
    token_keyed = [d for descs in self._capture_descs.values() for d in descs
                   if d.uniform_token_count is None]
    cands = {}
    for mode in (FULL, PW):
        mode_descs = sorted((d for d in token_keyed if d.cg_mode == mode),
                            key=lambda d: (d.num_tokens, d.num_reqs if d.num_reqs is not None else 1 << 30))
        for loras in self.lora_capture_cases:
            ld = [d for d in mode_descs if d.num_active_loras == loras]
            start = 0
            for T, grp in groupby(ld, lambda d: d.num_tokens):
                m = list(grp)
                for i in range(start, T + 1):
                    cands.setdefault((i, loras), []).extend(m)
                start = T + 1
    self._candidates = cands
    _err({"type": "varlen_req_grid", "extra_varlen_descs": len(new), "q": q})


def _patch_cudagraph_manager():
    """C-015: in varlen (AV) mode also build/capture the uniform decode graphs."""
    from vllm.v1.worker.gpu import cudagraph_utils as cu
    cls = cu.CudaGraphManager
    if getattr(cls, "_c015", False):
        return
    orig = cls._init_candidates

    def _init_candidates(self):
        if not self.varlen_decode:
            return orig(self)
        self.varlen_decode = False
        orig(self)  # uniform decode graphs + prefill token-keyed graphs
        uni_decode = dict(self._decode_descs)
        uni_capture = {m: list(v) for m, v in self._capture_descs.items()}
        self._candidates, self._decode_descs, self._capture_descs = {}, {}, {}
        self.varlen_decode = True
        orig(self)  # varlen token-keyed decode graphs + prefill token-keyed graphs
        self._decode_descs = uni_decode
        n_extra = 0
        for mode, descs in uni_capture.items():
            have = set(self._capture_descs.get(mode, []))
            extra = [d for d in descs if d.uniform_token_count is not None and d not in have]
            n_extra += len(extra)
            self._capture_descs[mode] = sorted(self._capture_descs.get(mode, []) + extra,
                                               key=lambda d: d.num_tokens, reverse=True)
        if _VARLEN_REQ_GRID:
            _add_varlen_req_grid(self, cu)
        _err({"type": "dual_graphs", "uniform_decode_tables": len(uni_decode),
              "extra_uniform_descs": n_extra,
              "capture_counts": {str(m): len(v) for m, v in self._capture_descs.items()}})
    cls._init_candidates = _init_candidates
    cls._c015 = True


def _install_runner_hook(manager_cls):
    """adaptive_verification is imported *while* model_runner executes, so GPUModelRunner does
    not exist yet. Patch it on the first manager construction (the runner builds the manager
    before it profiles)."""
    orig_init = manager_cls.__init__
    done = [False]

    def __init__(self, *a, **kw):
        orig_init(self, *a, **kw)
        self._ra_slope = None
        if not done[0]:
            done[0] = True
            _patch_runner(sys.modules[_RUNNER_MOD])
    manager_cls.__init__ = __init__


def _log(rec):
    path = os.environ.get("AV_TRACE_PATH")
    if path:
        rec["pid"] = os.getpid()
        with open(path, "a") as f:
            f.write(json.dumps(rec) + "\n")


def install(manager_cls):
    # Checked before the AV_REQUEST_AWARE gate: any config that still sets it expects C-014.
    # install() runs inside vLLM's import of adaptive_verification, so this stops the server.
    if os.environ.get("AV_ASYNC_CONF"):
        raise RuntimeError(
            "[av_ra] C-014 (AV_ASYNC_CONF, non-blocking confidence D2H) was removed: no gain in "
            "R-046, and about 49% of steps published no new confidence snapshot. Unset "
            "AV_ASYNC_CONF; the version tested in R-063 is "
            "snapshots/r063/patches/av_request_aware.py.")
    if os.environ.get("AV_REQUEST_AWARE") != "1":
        return
    import vllm.envs as envs
    from vllm.v1.worker.gpu.spec_decode import adaptive_verification as av

    orig_batches = manager_cls.batches_to_profile
    orig_set_initial = manager_cls.set_initial_cost_curves

    def batches_to_profile(self, capture_sizes):
        yield from orig_batches(self, capture_sizes)
        return  # v2: uniform-decode dummy runs are not timed by vLLM (R-009b); keep upstream batches only
        q = self.num_speculative_steps + self.num_bonus_tokens
        max_tokens = self.req_states.max_num_batched_tokens
        max_reqs = self.req_states.max_num_reqs
        r = 1
        sizes = []
        while r <= max_reqs and r * q <= max_tokens:
            sizes.append(r)
            r *= 2
        if sizes and sizes[-1] != max_reqs and max_reqs * q <= max_tokens:
            sizes.append(max_reqs)
        _log({"type": "request_aware_batches", "q": q, "R": sizes})
        for r in sizes:
            for _ in range(av._PROFILE_REPLAYS):
                yield {"num_tokens": r * q, "uniform_decode": True,
                       "context_len": envs.VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN}

    def set_initial_cost_curves(self, samples):
        orig_set_initial(self, samples)  # keeps the upstream 1-D tables as fallback
        _log({"type": "request_aware_samples",
              "samples": [[s.num_reqs, s.num_target_tokens, round(s.forward_ms, 3),
                           round(s.drafter_ms, 3), bool(s.full_cudagraph)] for s in samples]})
        # v2 (after R-009b): vLLM never records timings for the uniform-decode dummy runs, but
        # its own profile already contains a fixed-request series: at num_reqs == max_num_reqs
        # the extra tokens go *into existing requests*, which is exactly the marginal cost of
        # verifying one more draft. Model: verify(R, b) = c1(R) + slope_tok * b, where
        #   c1(R)     = median ms of R requests x 1 token            (per-request part)
        #   slope_tok = least-squares ms/token at R = max_num_reqs  (per-token part)
        one = defaultdict(list)
        fixed_r = []
        rmax = self.req_states.max_num_reqs
        for s in samples:
            if not s.full_cudagraph or s.num_reqs <= 0:
                continue
            if s.num_target_tokens == s.num_reqs:
                one[s.num_reqs].append(s.forward_ms)
            elif s.num_reqs == rmax and s.num_target_tokens > rmax:
                fixed_r.append((s.num_target_tokens, s.forward_ms))
        rs = sorted(one)
        if len(rs) < 2 or len(fixed_r) < 3:
            _log({"type": "request_aware", "status": "disabled: not enough samples",
                  "one": rs, "fixed_r_points": len(fixed_r)})
            self._ra_table = None
            return
        x = np.array([t for t, _ in fixed_r], dtype=np.float64)
        y = np.array([m for _, m in fixed_r], dtype=np.float64)
        slope = float(max(np.polyfit(x, y, 1)[0], 0.0))
        c1 = np.maximum.accumulate(np.array([np.median(one[r]) for r in rs]))
        self._ra_table = (np.array(rs, dtype=np.float64), c1, slope)
        _log({"type": "request_aware", "status": "enabled", "R": rs,
              "c1_ms": [round(float(v), 3) for v in c1], "slope_ms_per_token": round(slope, 5),
              "fixed_r_points": len(fixed_r)})

    def _verify_cost_2d(self, num_reqs, budgets):
        rs, c1, slope = self._ra_table
        if getattr(self, "_ra_slope", None) is not None:  # v3: slope measured at this R
            srs, sl = self._ra_slope
            slope = float(np.interp(num_reqs, srs, sl))
        return float(np.interp(num_reqs, rs, c1)) + slope * budgets

    def get_num_tokens(self, num_tokens_per_req, draft_tokens):
        """Upstream get_num_tokens with the verify cost replaced for pure decode batches."""
        assert self.cost_tables is not None
        _STATS["steps"] += 1
        req_ids = list(num_tokens_per_req)
        num_reqs = len(req_ids)
        scheduled_tokens = np.fromiter(num_tokens_per_req.values(), dtype=np.int32, count=num_reqs)
        scheduled_drafts = np.fromiter((len(draft_tokens.get(r, ())) for r in req_ids),
                                       dtype=np.int32, count=num_reqs)
        num_non_draft_tokens = scheduled_tokens - scheduled_drafts
        if num_reqs < _MIN_REQS:  # gate: low concurrency -> verify every draft, skip the model
            nnd_total = int(num_non_draft_tokens.sum())
            draft_budget = min(int(scheduled_drafts.sum()),
                               max(0, self._max_total_logits - num_reqs * self.num_bonus_tokens))
            self._batch_budget = (
                {r: int(n) for r, n in zip(req_ids, scheduled_drafts, strict=True)},
                {r: int(n) for r, n in zip(req_ids, num_non_draft_tokens, strict=True)},
                draft_budget,
            )
            _STATS["gated"] += 1
            _stats_tick()
            return nnd_total + draft_budget
        slots = np.fromiter(map(self.req_states.req_id_to_index.__getitem__, req_ids),
                            dtype=np.int32, count=num_reqs)
        stale = self._stale_confidences[self._stale_idx].np[slots]
        survival = np.cumprod(stale.astype(np.float64), axis=1)
        steps = np.arange(self.num_speculative_steps)
        valid = steps[None, :] < scheduled_drafts[:, None]
        scores = np.sort(survival[valid])[::-1]
        nnd_total = int(num_non_draft_tokens.sum())
        max_budget = min(int(scheduled_drafts.sum()),
                         max(0, self._max_total_logits - num_reqs * self.num_bonus_tokens))
        scores = scores[:max_budget]
        draft_cost_ms, verify_cost_ms = self.cost_tables
        num_sampling = np.count_nonzero(
            self.req_states.num_computed_tokens_np[slots] + num_non_draft_tokens
            >= self.req_states.prefill_len.np[slots])
        est_accepted = np.concatenate(([num_sampling], num_sampling + np.cumsum(scores)))
        budgets = np.arange(max_budget + 1, dtype=np.float64)
        if getattr(self, "_ra_table", None) is not None and nnd_total == num_reqs and num_reqs > 0:
            costs = draft_cost_ms[num_reqs] + self._verify_cost_2d(num_reqs, budgets)
            _STATS["decode_2d"] += 1
        else:
            costs = draft_cost_ms[num_reqs] + verify_cost_ms[nnd_total: nnd_total + max_budget + 1]
            _STATS["fallback_1d"] += 1
            # One reason per run: _ra_table is fixed before serving starts (set_initial_cost_curves,
            # model_runner.py:1234, runs only at startup: in capture_model and, with the extensible
            # KV cache, again in extend_kv_cache, gpu_worker.py:1014), so every fallback while
            # serving has the reason printed here and fallback_1d counts them all.
            if _STATS["fallback_1d"] == 1:
                _err({"type": "request_aware_fallback_1d", "first_at_step": _STATS["steps"],
                      "reason": ("no_2d_table" if getattr(self, "_ra_table", None) is None
                                 else "not_pure_decode"),
                      "num_reqs": num_reqs, "non_draft_tokens": nnd_total})
        draft_budget = int(np.argmax(est_accepted / costs))
        self._batch_budget = (
            {r: int(n) for r, n in zip(req_ids, scheduled_drafts, strict=True)},
            {r: int(n) for r, n in zip(req_ids, num_non_draft_tokens, strict=True)},
            draft_budget,
        )
        if _STATS["steps"] % 500 == 0:
            _log({"type": "request_aware_stats", **_STATS})
        _stats_tick()
        return nnd_total + draft_budget

    if _PROFILE2D:
        _install_runner_hook(manager_cls)
    if _DUAL_GRAPHS:
        try:
            _patch_cudagraph_manager()
        except Exception as e:  # e.g. module not importable yet: retry at manager construction
            _err({"type": "dual_graphs_deferred", "err": repr(e)})
            orig_init = manager_cls.__init__

            def __init__(self, *a, **kw):
                orig_init(self, *a, **kw)
                _patch_cudagraph_manager()
            manager_cls.__init__ = __init__
    manager_cls.batches_to_profile = batches_to_profile
    manager_cls.set_initial_cost_curves = set_initial_cost_curves
    manager_cls._verify_cost_2d = _verify_cost_2d
    manager_cls.get_num_tokens = get_num_tokens
    _log({"type": "request_aware_installed"})
    _err({"type": "request_aware_installed", "profile2d": _PROFILE2D, "min_reqs": _MIN_REQS,
          "dual_graphs": _DUAL_GRAPHS, "varlen_req_grid": _VARLEN_REQ_GRID})
