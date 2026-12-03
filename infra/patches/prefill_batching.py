"""C-010 v2: a min-running gate on vLLM's own local prefill cadence (2026-11-29).

Why (R-031s, R-032): on Qwen3.5 (breakable CUDA graphs) a step that mixes prefills with decodes
runs every GDN layer eagerly between graph pieces. That costs ~45 ms of fixed Python per mixed
step at c=128 (GPU idle half of the step) almost independent of how many prefills it carries, and
with DFlash ~53% of all steps are mixed. Admitting new prefill work only every N-th step shares
that fixed cost across more prefills.

v1 (R-036..R-063, frozen in snapshots/r063/) overrode EngineCore._should_throttle_prefills with
`len(running) >= M and (current_step + 1) % N != 0`. That duplicated vLLM 0.34.0's own
--prefill-schedule-interval, which a single-GPU engine (data_parallel_size == 1) already applies
inside Scheduler.schedule, and it keyed the cadence on current_step, which upstream avoids because
it "counts every schedule() call including empty ones, so it would expire the hold early".

v2: the cadence is upstream's (hold prefill until N executed steps have passed since the last
prefill-carrying step, with upstream's capacity escape). The only addition is the gate: the hold
applies only while at least M running requests are decoding (not prefill chunks), so low
concurrency is untouched.

Env: PREFILL_MIN_RUNNING=M > 0 activates it (v1 used M=32; M=1 behaves exactly like upstream, plus
the stats lines) and the server must also get --prefill-schedule-interval N > 1, else the scheduler
refuses to start. PREFILL_INTERVAL (v1) is rejected at import.
Cost: a new request may wait up to N-1 extra executed steps for its first prefill chunk.
"""
import importlib.abc
import importlib.util
import json
import os
import sys
import time

_TARGET = "vllm.v1.core.sched.scheduler"
_STATS_EVERY = 1000
_STATS = {"calls": 0, "gate_open": 0, "held": 0, "held_pending": 0}


def _log(rec):
    print(f"[prefill_batching] {json.dumps(rec)}", file=sys.stderr, flush=True)


def _min_running():
    """M from PREFILL_MIN_RUNNING, None when inert; raises on the removed v1 variable."""
    if os.environ.get("PREFILL_INTERVAL"):
        raise RuntimeError(
            "[prefill_batching] C-010 v1 (PREFILL_INTERVAL) was removed: pass the cadence as the "
            "server arg --prefill-schedule-interval N and set PREFILL_MIN_RUNNING=M (v1 used "
            "M=32). The version tested in R-063 is snapshots/r063/patches/prefill_batching.py.")
    raw = os.environ.get("PREFILL_MIN_RUNNING", "")
    try:
        m = int(raw or 0)
    except ValueError:
        raise RuntimeError(
            f"[prefill_batching] PREFILL_MIN_RUNNING must be an integer, got {raw!r}") from None
    return m if m > 0 else None  # as in gdn_rc_boot, only a positive M requests the patch


_M = _min_running()


def _patch(mod):
    cls = mod.Scheduler  # AsyncScheduler inherits schedule() and calls this __init__ via super()
    if getattr(cls, "_c010_gate", False):  # install() may run again (gdn_rc_boot calls it)
        return
    orig_init, orig_schedule = cls.__init__, cls.schedule

    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        if self.local_prefill_interval <= 1:  # nothing to gate: fail instead of a silent no-op
            raise RuntimeError(
                f"[prefill_batching] PREFILL_MIN_RUNNING={_M} gates vLLM's local prefill cadence, "
                "which is off here (local_prefill_interval=1): pass --prefill-schedule-interval "
                "N>1 (applied locally only when data_parallel_size == 1)")

    def schedule(self, *args, **kwargs):
        n, running = self.local_prefill_interval, self.running
        num_decodes = sum(1 for r in running if not r.is_prefill_chunk) if len(running) >= _M else 0
        _STATS["calls"] += 1
        if num_decodes >= _M:  # gate open: upstream decides, nothing is changed
            _STATS["gate_open"] += 1
            # Upstream's hold condition (scheduler.py:796-807), evaluated here only to count it.
            if (num_decodes and not self.prefill_capacity_bound
                    and self.num_executed_steps + 1 - self.last_prefill_step < n):
                _STATS["held"] += 1
                if self.get_request_counts()[1] or num_decodes < len(running):
                    _STATS["held_pending"] += 1  # held while prefill work was waiting
            out = orig_schedule(self, *args, **kwargs)
        else:
            # Lift the hold for this call only. Not by setting local_prefill_interval = 1: upstream
            # stamps last_prefill_step only while the interval is > 1 (scheduler.py:1701), so a
            # prefill carried here would not restart the cadence and the first call after the
            # gate reopens would be released early. Instead present the last prefill a full
            # interval back (upstream's "never gated" start, scheduler.py:420) and keep upstream's
            # stamp if this call carried prefill. The capacity escape needs nothing: upstream
            # refreshes it on every call that is not held and reaches the waiting-queue phase (no
            # preemption, not paused; scheduler.py:1066, 1687-1689), as it does without the gate.
            real, released = self.last_prefill_step, self.num_executed_steps + 1 - n
            self.last_prefill_step = released
            try:
                out = orig_schedule(self, *args, **kwargs)
            finally:
                if self.last_prefill_step == released:  # not restamped: no prefill this call
                    self.last_prefill_step = real
        if _STATS["calls"] % _STATS_EVERY == 0:
            _log({"type": "stats", "N": n, "M": _M, **_STATS,
                  "executed_steps": self.num_executed_steps, "t": round(time.time(), 1)})
        return out

    cls.__init__ = __init__
    cls.schedule = schedule
    cls._c010_gate = True
    _log({"type": "installed", "mode": "upstream_interval+min_running", "M": _M})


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
    if _M is None:
        return
    if _TARGET in sys.modules:
        _patch(sys.modules[_TARGET])
    elif not any(isinstance(f, _Finder) for f in sys.meta_path):
        sys.meta_path.insert(0, _Finder())


install()
