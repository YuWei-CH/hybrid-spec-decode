"""C-010: batch prefill admission on a single GPU, reusing vLLM's DP prefill-throttling path.

Why (R-031s, R-032): on Qwen3.5 (breakable CUDA graphs) a step that mixes prefills with decodes
runs every GDN layer eagerly between graph pieces. That costs ~45 ms of fixed Python per mixed
step at c=128 (GPU idle half of the step) almost independent of how many prefills it carries, and
with DFlash ~53% of all steps are mixed. Admitting new prefill work only every N-th step shares
that fixed cost across more prefills.

How: vLLM's Scheduler.schedule(throttle_prefills=True) already defers all prefill compute on a
step when decodes are running and the rank is not capacity-bound (used by the DP engine core
with `prefill_schedule_interval`). The single-GPU EngineCore never sets it. This patch overrides
EngineCore._should_throttle_prefills:

    throttle  <=>  N > 1  and  #running >= PREFILL_MIN_RUNNING  and  (next step) % N != 0

Env: PREFILL_INTERVAL=N (unset/<=1: inert), PREFILL_MIN_RUNNING=M (default 32, so low concurrency
is untouched). Cost: a new request may wait up to N-1 extra steps for its first prefill chunk.
"""
import importlib.abc
import importlib.util
import json
import os
import sys

_N = int(os.environ.get("PREFILL_INTERVAL", "0"))
_M = int(os.environ.get("PREFILL_MIN_RUNNING", "32"))
_STATS = {"calls": 0, "throttled": 0}
_TARGET = "vllm.v1.engine.core"


def _log(rec):
    print(f"[prefill_batching] {json.dumps(rec)}", file=sys.stderr, flush=True)


def _patch(mod):
    cls = mod.EngineCore

    def _should_throttle_prefills(self):
        sch = self.scheduler
        _STATS["calls"] += 1
        running = getattr(sch, "running", ())
        thr = len(running) >= _M and (getattr(sch, "current_step", 0) + 1) % _N != 0
        if thr:
            _STATS["throttled"] += 1
        if _STATS["calls"] in (1, 1000, 10000, 50000):
            _log({"type": "stats", "N": _N, "M": _M, **_STATS})
        return thr

    cls._should_throttle_prefills = _should_throttle_prefills
    _log({"type": "installed", "N": _N, "M": _M, "class": cls.__name__})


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
    if _N <= 1:
        return
    if _TARGET in sys.modules:
        _patch(sys.modules[_TARGET])
    elif not any(isinstance(f, _Finder) for f in sys.meta_path):
        sys.meta_path.insert(0, _Finder())


install()
