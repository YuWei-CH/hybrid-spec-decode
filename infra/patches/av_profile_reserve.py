"""C-024: count adaptive verification's profiling transient in the extensible KV cache's reserve.

Bug (R-064v4, v5 and v6, H100, D-026's default gpu_memory_utilization): the adaptive-verification
(AV) config dflash_k8_rc1_pb4g8sw_avdg16_cg2304 OOMs at engine start. vLLM 0.34.0's extensible KV
cache keeps free only the transients it measured before graph capture: the sizing steps run inside
_measure_sizing_step (vllm/v1/worker/gpu/warmup.py:452-479, used at 515/525/539) and
gpu_worker.py:1090-1092 folds their peak in ("Measure before capture"). capture_model then runs AV's
first profile and empties the cache (model_runner.py:1195-1199). Its dummy runs give every request up
to VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN tokens of context (envs.py:1165, default 8192;
set_dummy_context, input_batch.py:231-276) for every capture size plus tail sizes up to
max_num_batched_tokens (batches_to_profile, spec_decode/adaptive_verification.py:305-327). That
transient is never measured.
measure_kv_cache_blocks (extensible_kv_cache.py:621-708) keeps free max(reserved_headroom_bytes,
torch_reserve_growth_bytes) plus a margin (:592-618) and caps torch's allocator at what is left
(:683-692). gpu_worker.extend_kv_cache then commits that size and profiles AV again "against the
final cache" (gpu_worker.py:1007-1014). The shapes are the same (only the block ids differ: they wrap
over the committed blocks, model_runner.py:1977-1988, input_batch.py:264-276), but the cap has no
room left for them.
R-064v6: 1.44 GiB kept, 3317 blocks, "Torch may reserve up to 18.58 GiB", then "Tried to allocate
3.62 GiB" in the target's FlashAttention forward. R-063 (same config, gmu 0.90) had a 24.72 GiB cap.

Fix: run capture_model's profile inside upstream's own sizing-step measurement,
warmup._measure_sizing_step. It empties torch's cache, restarts peak tracking and runs the step.
Then it folds the allocated peak into reserved_headroom_bytes (record_transient_peak,
extensible_kv_cache.py:268-278) and the reservation growth into torch_reserve_growth_bytes, which are
the two numbers sizing keeps free. Peak tracking is reset first, so that the helper's opening
record_transient_peak folds nothing of capture's: upstream measures before capture on purpose. The
second profile, after sizing, runs the same sequence of dummy runs (see Shapes).

Shapes (C-024 review): the profile runs its shapes in ascending order, every capture size and then
the tail sizes (3456, 4608 and 8192 tokens for a 2304-token capture limit). Above the capture limit
FlashAttention picks its own split count (num_splits=0, v1/attention/backends/flash_attn.py:864-874)
and allocates a [splits, heads, tokens, head_dim] fp32 buffer (R-064v5/v6 ran out on 2.04 and 3.62
GiB). Each tail size's buffer outgrows every block torch has cached, so it takes a new segment, and
before sizing no cap makes torch hand the old ones back (extensible_kv_cache.py:385 first runs from
:692). One measurement over the bare profile would fold the whole stack (about 7.2-7.5 GiB of
growth, about 2,850 KV blocks on R-064v6's H100 instead of about 3,040). So both profiles start each
new dummy-run shape from an emptied cache, gc.collect() and empty_cache() as _measure_sizing_step
does before every sizing step (warmup.py:465-466). The measurement then folds the largest single
shape, and the profile after sizing repeats exactly the measured sequence, so it does not depend on
torch releasing cached segments at the cap (R-064v5/v6 still held 1.46-1.67 GiB that live blocks
pinned). Only each shape's first run starts from the emptied cache. A CUDA-graph replay allocates
next to nothing in its timed region (step_timing.forward_start at model_runner.py:2116 to
forward_end at :991); an eager tail pays its allocations in its first of 5 runs, as upstream's first
run of each tail already does for its new segment. The cost curves take each shape's median
(set_initial_cost_curves, adaptive_verification.py:329-348) and C-002 v3 drops its first of 6 runs.

Evidence for the predicate: "not sized yet" means ExtensibleKVCache.torch_memory_limit is None. It
is None from __init__ (extensible_kv_cache.py:121-123) until measure_kv_cache_blocks sets it (:692,
called at gpu_worker.py:1231). Its only other writers are free() at shutdown (:387-390) and the
weight-update loan (:742-755), and neither runs a profile. The profile runs only from capture_model
(model_runner.py:1196; profile_only skips it) and from extend_kv_cache (gpu_worker.py:1014), and
sizing comes between the two (gpu_worker.py:1103 -> 1231, then core.py:404-418).

C-002 v3 (AV_RA_PROFILE2D=1) replaces profile_adaptive_verification later than this patch: at the
first AdaptiveVerificationManager construction, in initialize_kv_cache (model_runner.py:738).
capture_model therefore re-wraps the replacement, so that its extra timed dummy runs are measured
too (they call self._dummy_run, so the shape hook covers them). A per-runner busy flag lets the inner
wrapper pass through. _measure_sizing_step is looked up only when the profile runs. model_runner can
first be imported from inside warmup (warmup.py:35, reached via gpu_worker.py:80 ->
kernel_warmup.py:21 -> attention_warmup.py:7), and then warmup is only half-initialised when this
module patches model_runner. If the helper is missing, the profile raises instead of sizing without
it.

Scope: GPUModelRunner (vllm/v1/worker/gpu) with the extensible KV cache, 0.34.0's default. Without
the extensible cache the profile runs unchanged and "skip" is logged. AV needs full CUDA graphs
(adaptive_verification.py:41, asserted from model_runner.py:787-791), so it never runs under
enforce_eager. Inert unless AV_PROFILE_RESERVE=1. Logs "[av_profile_reserve] {json}" on stderr:
"installed"; "rewrapped" (over another patch's replacement); "measured" (the reserve before/after,
with the shapes and dummy runs seen); "after_sizing" (torch's cap and room, before the second
profile), "after_sizing_done" (its shapes, dummy runs and reservation growth) and "skip" (once each).
"""
import contextlib
import gc
import importlib
import importlib.abc
import importlib.util
import json
import os
import sys
import time

_ENABLED = os.environ.get("AV_PROFILE_RESERVE", "0") == "1"
_TARGET = "vllm.v1.worker.gpu.model_runner"
_WARMUP = "vllm.v1.worker.gpu.warmup"
_WRAPPERS = set()  # our profile_adaptive_verification wrappers, by identity
_MISSING = object()


def _log(rec):
    print(f"[av_profile_reserve] {json.dumps(rec)}", file=sys.stderr, flush=True)


def _gib(n):
    return round(n / (1 << 30), 3)


def _once(runner, rec):
    seen = getattr(runner, "_av_profile_reserve_logged", None)
    if seen is None:
        seen = runner._av_profile_reserve_logged = set()
    if rec["type"] not in seen:
        seen.add(rec["type"])
        _log(rec)


def _sizing_step():
    """Upstream's measuring context manager, looked up late (see the module docstring)."""
    fn = getattr(importlib.import_module(_WARMUP), "_measure_sizing_step", None)
    if not callable(fn):
        raise RuntimeError(f"[av_profile_reserve] {_WARMUP}._measure_sizing_step is missing (vLLM API "
                           "drift): the AV profiling transient cannot be counted in the KV cache reserve")
    return fn


def _shape(args, kwargs):
    """A dummy run's shape: its scalar arguments. The profile passes num_tokens and context_len,
    C-002 v3 adds uniform_decode; skip_eplb does not change the step."""
    items = [(f"arg{i}", a) for i, a in enumerate(args)] + sorted(kwargs.items())
    return tuple((k, v if isinstance(v, (bool, int, float, str, type(None))) else type(v).__name__)
                 for k, v in items if k != "skip_eplb")


@contextlib.contextmanager
def _fresh_shapes(runner):
    """Start each new dummy-run shape from an emptied allocator cache (Shapes, module docstring).
    Shadows runner._dummy_run on the instance for one profile and yields what it saw."""
    import torch

    counts = {"shapes": 0, "dummy_runs": 0}
    own = vars(runner)
    saved = own.get("_dummy_run", _MISSING)
    run = runner._dummy_run
    last = [_MISSING]

    def _dummy_run(*args, **kwargs):
        shape = _shape(args, kwargs)
        if shape != last[0]:
            last[0] = shape
            counts["shapes"] += 1
            gc.collect()
            torch.accelerator.empty_cache()
        counts["dummy_runs"] += 1
        return run(*args, **kwargs)

    own["_dummy_run"] = _dummy_run
    try:
        yield counts
    finally:
        if saved is _MISSING:
            own.pop("_dummy_run", None)
        else:
            own["_dummy_run"] = saved


def _measured(runner, kv, inner, args, kwargs):
    import torch
    import vllm.envs as envs

    measure = _sizing_step()
    h0, g0 = kv.reserved_headroom_bytes, kv.torch_reserve_growth_bytes
    # Peak tracking last restarted before capture (warmup.py:467). Restart it, so that the helper's
    # opening record_transient_peak sees no peak above what capture keeps allocated.
    torch.accelerator.reset_peak_memory_stats(runner.device)
    t0 = time.perf_counter()
    with _fresh_shapes(runner) as counts, measure(runner):
        out = inner(runner, *args, **kwargs)
    seconds = time.perf_counter() - t0
    stats = torch.accelerator.memory_stats(runner.device)  # peak since the helper's own reset
    peak = stats.get("allocated_bytes.all.peak", 0) - stats.get("allocated_bytes.all.current", 0)
    h1, g1 = kv.reserved_headroom_bytes, kv.torch_reserve_growth_bytes
    _log({"type": "measured", "pid": os.getpid(),
          "reserved_headroom_bytes_before": h0, "reserved_headroom_bytes_after": h1,
          "torch_reserve_growth_bytes_before": g0, "torch_reserve_growth_bytes_after": g1,
          "reserved_headroom_gib_before": _gib(h0), "reserved_headroom_gib_after": _gib(h1),
          "torch_reserve_growth_gib_before": _gib(g0), "torch_reserve_growth_gib_after": _gib(g1),
          # what measure_kv_cache_blocks keeps free ("GiB kept for transient activations")
          "kept_gib_before": _gib(max(h0, g0)), "kept_gib_after": _gib(max(h1, g1)),
          "profile_peak_gib": _gib(peak), "seconds": round(seconds, 1),
          # the shapes started from an emptied cache, and the dummy runs among them
          "shapes": counts["shapes"], "dummy_runs": counts["dummy_runs"],
          # batches_to_profile's input: each capture size (and each tail size) runs 5 times
          "capture_sizes": len(runner.cudagraph_manager.captured_token_counts()),
          "context_len": getattr(envs, "VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN", None)})
    return out


def _after_sizing(runner, kv, inner, args, kwargs):
    """extend_kv_cache's profile against the final cache: the measured sequence, under torch's cap."""
    import torch

    dev, limit = runner.device, kv.torch_memory_limit
    reserved0 = torch.accelerator.memory_reserved(dev)
    _once(runner, {"type": "after_sizing", "pid": os.getpid(), "torch_memory_limit_gib": _gib(limit),
                   "kept_gib": _gib(max(kv.reserved_headroom_bytes, kv.torch_reserve_growth_bytes)),
                   "room_gib": _gib(limit - reserved0)})
    # Only for the done line: after sizing nothing reads the peak stats any more (vLLM reads them in
    # the startup memory profiling, record_transient_peak and _measure_sizing_step, all earlier).
    torch.accelerator.reset_peak_memory_stats(dev)
    t0 = time.perf_counter()
    with _fresh_shapes(runner) as counts:
        out = inner(runner, *args, **kwargs)
    stats = torch.accelerator.memory_stats(dev)
    _once(runner, {"type": "after_sizing_done", "pid": os.getpid(),
                   "shapes": counts["shapes"], "dummy_runs": counts["dummy_runs"],
                   "reserved_growth_gib": _gib(stats.get("reserved_bytes.all.peak", 0) - reserved0),
                   "room_gib": _gib(limit - reserved0), "seconds": round(time.perf_counter() - t0, 1)})
    return out


def _wrap(inner):
    """profile_adaptive_verification, measured into the reserve before the KV cache is sized."""
    if inner in _WRAPPERS:
        return inner

    def profile_adaptive_verification(self, *args, **kwargs):
        if getattr(self, "_av_profile_reserve_busy", False):
            return inner(self, *args, **kwargs)  # an outer wrapper of ours handles this call
        kv = getattr(self, "extensible_kv_cache", None)
        self._av_profile_reserve_busy = True
        try:
            if kv is None:
                _once(self, {"type": "skip", "reason": "no extensible KV cache: nothing is sized "
                             "from measured memory"})
                return inner(self, *args, **kwargs)
            if kv.torch_memory_limit is None:  # not sized yet: capture_model's profile
                return _measured(self, kv, inner, args, kwargs)
            return _after_sizing(self, kv, inner, args, kwargs)  # extend_kv_cache's profile
        finally:
            self._av_profile_reserve_busy = False

    profile_adaptive_verification.__wrapped__ = inner
    _WRAPPERS.add(profile_adaptive_verification)
    return profile_adaptive_verification


def _patch(mod):
    cls = mod.GPUModelRunner
    if getattr(cls, "_av_profile_reserve_patched", False):  # install() may run more than once
        return
    for name in ("profile_adaptive_verification", "capture_model", "_dummy_run"):
        if not callable(getattr(cls, name, None)):
            raise RuntimeError(f"[av_profile_reserve] GPUModelRunner.{name} is missing (vLLM API drift)")
    cls.profile_adaptive_verification = _wrap(cls.profile_adaptive_verification)
    orig_capture = cls.capture_model

    def capture_model(self, *args, **kwargs):
        # The first profile runs in here (model_runner.py:1196). C-002 v3 replaces the method after
        # _patch (see the module docstring): wrap what is installed now, so that we stay outermost.
        cur = cls.profile_adaptive_verification
        if cur not in _WRAPPERS:
            cls.profile_adaptive_verification = _wrap(cur)
            _log({"type": "rewrapped",
                  "over": f"{getattr(cur, '__module__', '?')}.{getattr(cur, '__qualname__', '?')}"})
        return orig_capture(self, *args, **kwargs)

    cls.capture_model = capture_model
    cls._av_profile_reserve_patched = True
    _log({"type": "installed"})


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != _TARGET:
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(name)
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return spec
        orig_exec = spec.loader.exec_module

        def exec_module(module):
            orig_exec(module)
            _patch(module)
        spec.loader.exec_module = exec_module
        return spec


def install():
    if not _ENABLED:
        return
    if _TARGET in sys.modules:
        _patch(sys.modules[_TARGET])
    elif not any(isinstance(f, _Finder) for f in sys.meta_path):
        sys.meta_path.insert(0, _Finder())


install()
