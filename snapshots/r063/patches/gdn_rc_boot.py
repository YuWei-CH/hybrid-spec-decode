# Imported at interpreter start via gdn_rc_hook.pth in site-packages (NOT sitecustomize: shadowing
# Modal's own sitecustomize broke the container runtime in R-013a). Installs C-004 post-import
# hooks only when GDN_RECORD_COMMIT=1 or GDN_FORCE_TRITON=1; otherwise a no-op.
try:
    import gdn_record_commit as _grc
    _grc.install()
except Exception as _e:
    import sys
    print(f"[gdn_rc_boot] install failed: {_e!r}", file=sys.stderr)
try:   # R-031p: in-process stack sampler, inert unless PY_SAMPLER_PATH is set
    import os as _os
    if _os.environ.get("PY_SAMPLER_PATH"):
        import stack_sampler  # noqa: F401
except Exception as _e:
    import sys
    print(f"[gdn_rc_boot] stack_sampler failed: {_e!r}", file=sys.stderr)
try:   # C-010: batched prefill admission, inert unless PREFILL_INTERVAL > 1
    import os as _os
    if int(_os.environ.get("PREFILL_INTERVAL", "0") or 0) > 1:
        import prefill_batching  # noqa: F401
except Exception as _e:
    import sys
    print(f"[gdn_rc_boot] prefill_batching failed: {_e!r}", file=sys.stderr)
try:   # C-011: KV cache group size override, inert unless KV_GROUP_SIZE is set
    import os as _os
    if int(_os.environ.get("KV_GROUP_SIZE", "0") or 0) > 0:
        import kv_grouping  # noqa: F401
except Exception as _e:
    import sys
    print(f"[gdn_rc_boot] kv_grouping failed: {_e!r}", file=sys.stderr)
