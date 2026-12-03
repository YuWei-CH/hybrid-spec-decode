"""Patch loader, imported at interpreter start via gdn_rc_hook.pth in site-packages (NOT
sitecustomize: shadowing Modal's own sitecustomize broke the container runtime in R-013a). It runs
in every Python process of the image, vLLM's spawned EngineCore included, so with no patch
variable set it imports nothing and prints nothing.

D-026: fail closed. The old loader wrapped every import in try/except-and-print, and CPython's
site.addpackage also catches any Exception raised by a .pth line and carries on, so a patch that
failed to load left the server running as upstream under a patched config name. Now:
  * removed variables, and combinations a patch would silently ignore, are rejected before
    anything is imported;
  * a requested patch imports and installs, or the process exits with status 1. os._exit, not
    raise: site.py would swallow the exception.
av_request_aware is not loaded here (av_instrument.py --apply hooks it into vLLM's
adaptive_verification module), but its variables are checked here too.
"""
import os
import sys

_REMOVED = {   # R-063 used both; that version is frozen in snapshots/r063/
    "PREFILL_INTERVAL": "C-010 takes the cadence from vLLM's --prefill-schedule-interval N now, "
                        "set PREFILL_MIN_RUNNING=M for the gate",
    "AV_ASYNC_CONF": "C-014 was deleted",
}
# The patches test these with == "1" (the default-on ones, see _DEFAULTS, with != "0" or == "1"), so
# any other value would be silently misread.
_FLAGS = ("GDN_RECORD_COMMIT", "GDN_FORCE_TRITON", "GDN_RC_SINGLE_SLOT", "GDN_RC_SINGLE_SLOT_ALIGN",
          "GDN_RC_COMMIT_BATCHED", "GDN_RC_COMMIT_FMA", "GDN_RC_NO_BOUNDARY", "GDN_RC_ROWS_HOST",
          "KV_SWA_AS_FULL", "DFLASH_CAUSAL_FIX", "AV_REQUEST_AWARE", "AV_DUAL_GRAPHS", "AV_VARLEN_REQ_GRID",
          "AV_RA_PROFILE2D", "AV_PROFILE_RESERVE", "GDN_RC_C3B")
_INTS = ("KV_GROUP_SIZE", "PREFILL_MIN_RUNNING", "AV_MIN_REQS",
         "GDN_RC_MAX_REQS", "GDN_RC_BV", "GDN_RC_WARPS", "GDN_RC_COMMIT_BATCH_MAX_R",
         "GDN_RC_DUMP_EVERY", "GDN_RC_DUMP_REQS", "GDN_RC_DUMP_MAX",
         "GDN_RC_C3B_CHECK", "GDN_RC_C3B_MIN_R", "GDN_RC_C3B_MARGIN")
# gdn_record_commit treats every GDN_RC_TILE value other than bitwise/fast as "upstream".
_CHOICES = {"GDN_RC_TILE": ("bitwise", "fast", "upstream")}
# A knob only does something when set to a value other than its patch's default ("0" unless listed).
_DEFAULTS = {"DFLASH_CAUSAL_FIX": "1", "GDN_RC_COMMIT_BATCHED": "1", "GDN_RC_COMMIT_FMA": "1",
             "GDN_RC_TILE": "bitwise", "GDN_RC_COMMIT_BATCH_MAX_R": "32"}
_NEEDS = {     # knob -> flags that must be "1"; otherwise its patch ignores the knob without a word
    "GDN_RC_SINGLE_SLOT": ("GDN_RECORD_COMMIT",),
    "GDN_RC_SINGLE_SLOT_ALIGN": ("GDN_RC_SINGLE_SLOT",),
    # record/commit only (GDN_FORCE_TRITON reads none of them). GDN_RC_NO_BOUNDARY also acts on the
    # multi-slot align commit, so it needs no single slot.
    **dict.fromkeys(("GDN_RC_MAX_REQS", "GDN_RC_COMMIT_BATCHED", "GDN_RC_COMMIT_FMA", "GDN_RC_NO_BOUNDARY",
                     "GDN_RC_ROWS_HOST", "GDN_RC_TILE", "GDN_RC_BV", "GDN_RC_WARPS",
                     "GDN_RC_COMMIT_BATCH_MAX_R"), ("GDN_RECORD_COMMIT",)),
    # R-067 (E2, docs/state_recovery_eval.md): read-only dump of S0 + records before commit
    **dict.fromkeys(("GDN_RC_DUMP_DIR", "GDN_RC_DUMP_EVERY", "GDN_RC_DUMP_REQS", "GDN_RC_DUMP_MAX"),
                    ("GDN_RECORD_COMMIT", "GDN_RC_SINGLE_SLOT")),
    # D-030 (C3b-lite, deferred commit): align single slot only; its knobs need it on.
    "GDN_RC_C3B": ("GDN_RECORD_COMMIT", "GDN_RC_SINGLE_SLOT", "GDN_RC_SINGLE_SLOT_ALIGN"),
    **dict.fromkeys(("GDN_RC_C3B_CHECK", "GDN_RC_C3B_MIN_R", "GDN_RC_C3B_MARGIN"), ("GDN_RC_C3B",)),
    "AV_MIN_REQS": ("AV_REQUEST_AWARE",),
    "AV_DUAL_GRAPHS": ("AV_REQUEST_AWARE",),
    "AV_VARLEN_REQ_GRID": ("AV_REQUEST_AWARE", "AV_DUAL_GRAPHS"),  # C-016 extends C-015's graphs
    "AV_RA_PROFILE2D": ("AV_REQUEST_AWARE",),
}


def _int(v):
    """'' -> 0; a non-negative integer -> itself; anything else -> None (invalid)."""
    try:
        n = int(v or 0)
    except ValueError:
        return None
    return n if n >= 0 else None


def env_errors(env):
    """Every problem with the patch variables in `env`; empty means valid."""
    def get(k):
        return env.get(k, "")

    errs = [f"{k}={get(k)!r}: removed ({why})" for k, why in _REMOVED.items() if get(k)]
    errs += [f"{k}={get(k)!r}: expected 0 or 1" for k in _FLAGS if get(k) not in ("", "0", "1")]
    errs += [f"{k}={get(k)!r}: expected an integer >= 0" for k in _INTS if _int(get(k)) is None]
    errs += [f"{k}={get(k)!r}: expected one of {', '.join(c)}" for k, c in _CHOICES.items()
             if get(k) not in ("", *c)]
    errs += [f"{k}={get(k)} needs {p}=1" for k, ps in _NEEDS.items()
             if get(k) not in ("", _DEFAULTS.get(k, "0")) for p in ps if get(p) != "1"]
    if get("GDN_RC_C3B") == "1":
        # D-030: the dump reads row-keyed records and the commit-time S0 that C3b no longer has;
        # NO_BOUNDARY would skip the eager checkpoint write C3b's safety argument relies on.
        errs += [f"GDN_RC_C3B=1 and {k} are exclusive" for k in ("GDN_RC_DUMP_DIR", "GDN_RC_NO_BOUNDARY")
                 if get(k) not in ("", "0")]
    if get("GDN_RECORD_COMMIT") == "1" and get("GDN_FORCE_TRITON") == "1":
        errs.append("GDN_RECORD_COMMIT=1 and GDN_FORCE_TRITON=1 are exclusive (record/commit wins)")
    if get("KV_SWA_AS_FULL") == "1" and (_int(get("KV_GROUP_SIZE")) or 0) <= 0:
        errs.append("KV_SWA_AS_FULL=1 needs KV_GROUP_SIZE>0 (C-012 runs inside C-011's grouping)")
    # REV-005 #1 mask-only A/B arm: DFLASH_CAUSAL_FIX=0 keeps C-012's merged drafter group with
    # upstream's one causal flag per KV group (R-063's mask). Without C-012 the mask is already
    # right, so the arm would not reproduce the bug it exists for.
    if get("DFLASH_CAUSAL_FIX") == "0" and get("KV_SWA_AS_FULL") != "1":
        errs.append("DFLASH_CAUSAL_FIX=0 needs KV_SWA_AS_FULL=1 (it switches off C-012's causal fix)")
    return errs


def requested(env):
    """Patch modules `env` asks for, in load order."""
    def on(k):
        return env.get(k, "") == "1"

    def positive(k):
        return (_int(env.get(k, "")) or 0) > 0

    return [mod for mod, want in (
        ("gdn_record_commit", on("GDN_RECORD_COMMIT") or on("GDN_FORCE_TRITON")),  # C-004 .. C-018
        ("stack_sampler", bool(env.get("PY_SAMPLER_PATH"))),                       # R-031p
        ("prefill_batching", positive("PREFILL_MIN_RUNNING")),                     # C-010
        ("kv_grouping", positive("KV_GROUP_SIZE")),                                # C-011 / C-012
        ("dflash_causal", on("KV_SWA_AS_FULL")                                     # C-012 causal fix,
         and env.get("DFLASH_CAUSAL_FIX", "") != "0"),                             # unless A/B-ed off
        ("av_profile_reserve", on("AV_PROFILE_RESERVE")),                          # C-024
    ) if want]


def _fail(rec, exc=None):
    """Report on stderr and exit 1. Nothing may escape from here: site.py would print the
    exception and let the process carry on unpatched."""
    try:
        import json
        if exc is not None:
            import traceback
            traceback.print_exception(exc)
        rec.update(pid=os.getpid(), argv=getattr(sys, "argv", [])[:3])
        print(f"[gdn_rc_boot] {json.dumps(rec)}", file=sys.stderr, flush=True)
        sys.stdout.flush()
    finally:
        os._exit(1)


def _boot():
    errs = env_errors(os.environ)
    if errs:
        _fail({"type": "env_error", "errors": errs})
    for name in requested(os.environ):
        try:
            mod = __import__(name)
            # Every patch's install() is idempotent (guarded _Finder), so calling it is safe for the
            # modules that already install themselves on import; stack_sampler starts on import.
            if hasattr(mod, "install"):
                mod.install()
        except BaseException as e:  # incl. SystemExit: a requested patch must never be skipped
            _fail({"type": "load_error", "patch": name, "error": repr(e)}, e)


_boot()
