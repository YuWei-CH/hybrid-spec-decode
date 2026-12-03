"""R-031p: in-process Python stack sampler (py-spy cannot attach under Modal's gVisor: EACCES).

Enabled only when PY_SAMPLER_PATH is set. If PY_SAMPLER_TRIGGER is set, sampling starts when that
file appears (instead of after PY_SAMPLER_DELAY). In every Python process that starts with it (via the
gdn_rc_hook.pth boot hook, so also vLLM's spawned EngineCore), a daemon thread waits
PY_SAMPLER_DELAY seconds, then for PY_SAMPLER_DURATION seconds samples sys._current_frames()
every PY_SAMPLER_INTERVAL_MS and finally writes collapsed stacks
("<thread>;<outer frame>;...;<inner frame> <count>") to <PY_SAMPLER_PATH>.<pid>.txt.
Frames are file:function:line, innermost last (flamegraph.pl / speedscope "collapsed" format).
"""
import os
import sys
import threading
import time
from collections import Counter


def _run(path, delay, duration, interval):
    trigger = os.environ.get("PY_SAMPLER_TRIGGER")
    if trigger:                       # start when the driver creates this file (load is steady)
        while not os.path.exists(trigger):
            time.sleep(0.5)
    else:
        time.sleep(delay)
    me = threading.get_ident()
    counts = Counter()
    n = 0
    t_end = time.time() + duration
    while time.time() < t_end:
        names = {t.ident: t.name for t in threading.enumerate()}
        for tid, frame in sys._current_frames().items():
            if tid == me:
                continue
            stack = []
            f = frame
            while f is not None and len(stack) < 60:
                co = f.f_code
                stack.append(f"{os.path.basename(co.co_filename)}:{co.co_name}:{f.f_lineno}")
                f = f.f_back
            counts[names.get(tid, str(tid)) + ";" + ";".join(reversed(stack))] += 1
        n += 1
        time.sleep(interval)
    with open(f"{path}.{os.getpid()}.txt", "w") as out:
        out.write(f"# pid={os.getpid()} argv={sys.argv[:3]} samples={n} interval_ms={interval * 1e3:.1f}\n")
        for k, v in counts.most_common():
            out.write(f"{k} {v}\n")


def start():
    path = os.environ.get("PY_SAMPLER_PATH")
    if not path:
        return
    args = (path, float(os.environ.get("PY_SAMPLER_DELAY", "60")),
            float(os.environ.get("PY_SAMPLER_DURATION", "15")),
            float(os.environ.get("PY_SAMPLER_INTERVAL_MS", "5")) / 1e3)
    threading.Thread(target=_run, args=args, name="stack_sampler", daemon=True).start()


start()
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=start)
