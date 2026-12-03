"""C-012 causal fix: per-layer causality for DFlash drafter layers that share a KV cache group.

Bug (changes.md C-012, self-review 2026-11-29): C-012 (KV_SWA_AS_FULL=1) promotes the drafter's 5
sliding-window layers (causal) to FullAttentionSpec(sliding_window=W), so they share ONE KV cache
group with its full-attention layer (non-causal). Upstream DFlash keeps causality per KV group
(DFlashSpeculator.set_attn fills `_group_causal = {kv_group_id: causal}` layer by layer, so the
last layer wins), build_attn_metadata builds one CommonAttentionMetadata per KV group with that
flag, and init_attn_backend puts the 6 layers into ONE AttentionGroup (same backend, spec and head
count) whose builder gives all of them one metadata object. The SWA layers ran non-causal
(FlashAttention then also opens their window to the right). Greedy target output is unchanged;
c=1 acceptance length fell 1.05% (MT) / 0.56% (GSM).

Fix (the design of upstream PR #67386, "Preserve DFlash per-layer causality"): after
DFlashSpeculator.set_attn, a drafter KV group whose layers disagree on causality gets one
AttentionGroup per causal mode, each with its OWN metadata builders, created the way
init_attn_backend's Phase 3 creates them (same kernel block size, builder count, config, device
and workspace). Own builders are required: FlashAttention's builder derives scheduler metadata
from the causal flag and keeps it in a persistent per-builder buffer for CUDA-graph replay, so two
metadata objects from one builder would alias. Each split group builds its metadata, eagerly and
for graph capture, with its own causal flag in place of the KV group's. The KV cache layout
(C-012's 5 groups) is unchanged. Anything that cannot be split or verified raises instead of
serving with a wrong mask.

Inert unless KV_SWA_AS_FULL=1 and DFLASH_CAUSAL_FIX != "0" (the mask-only A/B arm). In this project
C-012 is what merges causal and non-causal drafter layers into one KV group: upstream's own
SWA -> full promotion (unify_hybrid_kv_cache_specs with the hybrid manager disabled) would do the
same, but cannot apply to this hybrid target. Logs "[dflash_causal] {json}" on stderr: "installed";
"split" (per-layer causal, attention groups per KV group); and, after every set_attn, one "check"
per metadata build path ("eager": build_metadata, "capture": build_metadata_for_cudagraph_capture,
which FULL drafter graphs replay) of the causal flag on the metadata the drafter layers receive.
"""
import importlib.abc
import importlib.util
import json
import os
import sys

# DFLASH_CAUSAL_FIX=0 (mask-only A/B arm; gdn_rc_boot allows it only with KV_SWA_AS_FULL=1) keeps
# C-012's layout without this fix, i.e. R-063's drafter mask on the new code.
_ENABLED = (os.environ.get("KV_SWA_AS_FULL", "0") == "1"
            and os.environ.get("DFLASH_CAUSAL_FIX", "1") != "0")
_TARGET = "vllm.v1.worker.gpu.spec_decode.dflash.speculator"


def _log(rec):
    print(f"[dflash_causal] {json.dumps(rec)}", file=sys.stderr, flush=True)


def _group_cls():
    from dataclasses import dataclass, field, replace

    from vllm.v1.worker.utils import AttentionGroup

    @dataclass(eq=False)
    class CausalAttentionGroup(AttentionGroup):
        """Drafter layers of one causal mode. build_attn_metadata hands every attention group of
        a KV group the same CommonAttentionMetadata, whose `causal` is the KV group's."""

        causal: bool = field(kw_only=True)

        def _with_own_causal(self, common_attn_metadata):
            if common_attn_metadata.causal is self.causal:
                return common_attn_metadata
            return replace(common_attn_metadata, causal=self.causal)

        def build_metadata(self, common_attn_metadata, ubatch_idx=0, common_prefix_len=0,
                           **kwargs):
            return super().build_metadata(self._with_own_causal(common_attn_metadata),
                                          ubatch_idx, common_prefix_len, **kwargs)

        def build_metadata_for_cudagraph_capture(self, common_attn_metadata, ubatch_idx=0):
            return super().build_metadata_for_cudagraph_capture(
                self._with_own_causal(common_attn_metadata), ubatch_idx)

    return CausalAttentionGroup


def _split(spec, group_cls):
    """Split every drafter KV group with mixed causality into one attention group (with its own
    builders) per causal mode. Returns {layer: causal} for the runtime check."""
    from vllm.v1.kv_cache_interface import get_kv_cache_spec_sliding_window
    from vllm.v1.worker.utils import prepare_kernel_block_sizes

    model = spec.model
    if not (hasattr(model, "get_draft_kv_cache_layer_names")
            and hasattr(model, "get_draft_attn_causal")):
        # Upstream then gives every drafter layer the same flag: nothing can be overwritten.
        _log({"type": "skip", "reason": "drafter has no per-layer causality"})
        return None
    names = list(model.get_draft_kv_cache_layer_names())
    flags = [bool(c) for c in model.get_draft_attn_causal()]
    if len(names) != len(flags) or len(set(names)) != len(names):
        raise RuntimeError(f"[dflash_causal] per-layer causality does not line up: "
                           f"{len(names)} layer names, {len(flags)} flags")
    causal = dict(zip(names, flags))
    attn_groups = spec.attn_groups  # per KV cache group, from init_attn_backend in set_attn
    unknown = sorted({n for gs in attn_groups for g in gs for n in g.layer_names} - causal.keys())
    if unknown:
        raise RuntimeError(f"[dflash_causal] drafter attention layers of unknown causality: "
                           f"{unknown}")

    # Phase 2 (kernel block size per KV group) and the Phase 3 workspace of init_attn_backend,
    # taken from the unsplit groups: the split keeps every group's backend and KV cache spec.
    kernel_block_sizes = prepare_kernel_block_sizes(spec.kv_cache_config, attn_groups)
    workspace = next((b._get_workspace_buffer() for gs in attn_groups for g in gs
                      for b in g.metadata_builders if hasattr(b, "_get_workspace_buffer")), None)
    split = []
    for gid, groups in enumerate(attn_groups):
        if len({causal[n] for g in groups for n in g.layer_names}) < 2:
            continue  # one causal mode: the per-KV-group flag is right for every layer
        new = []
        for g in groups:
            ref = g.get_metadata_builder()
            for mode in (True, False):
                layers = [n for n in g.layer_names if causal[n] is mode]
                if not layers:
                    continue
                ng = group_cls(g.backend, layers, g.kv_cache_spec, gid, causal=mode)
                ng.create_metadata_builders(
                    vllm_config=ref.vllm_config, device=ref.device,
                    kernel_block_size=(kernel_block_sizes[gid]
                                       if gid < len(kernel_block_sizes) else None),
                    num_metadata_builders=len(g.metadata_builders))
                for b in ng.metadata_builders:
                    if workspace is not None and hasattr(b, "set_workspace_buffer"):
                        b.set_workspace_buffer(workspace)
                # The FlashAttention fix-up DFlashSpeculator.set_attn applied to the builder it
                # replaces (a no-op for C-012's promoted FullAttentionSpec; kept so the split
                # does not depend on that).
                b0 = ng.get_metadata_builder()
                if (getattr(b0, "aot_schedule", False)
                        and get_kv_cache_spec_sliding_window(b0.kv_cache_spec)):
                    b0.aot_schedule = False
                new.append(ng)
        attn_groups[gid] = new
        split.append(gid)
    if split:
        # A property of the builder instances, so re-derive it for the new ones. attn_cg_support
        # depends only on backend class and spec, which the split keeps.
        spec._configure_decode_metadata_update()
    groups_log = {gid: [[causal[g.layer_names[0]], len(g.layer_names)] for g in gs]
                  for gid, gs in enumerate(attn_groups) if gs}
    _log({"type": "split", "layer_causal": causal, "split_kv_groups": split,
          "num_attn_groups": {gid: len(gs) for gid, gs in groups_log.items()},
          "attn_groups": groups_log})
    return causal


def _check(expected, attn_metadata, path):
    """The causal flag on the metadata object each drafter layer actually receives."""
    got = {n: getattr(attn_metadata.get(n), "causal", None) for n in expected}
    bad = {n: [expected[n], repr(v)] for n, v in got.items() if v is not expected[n]}
    _log({"type": "check", "path": path, "causal_true": sum(v is True for v in got.values()),
          "causal_false": sum(v is False for v in got.values()), "layers": len(got),
          "mismatch": bad})
    if bad:
        raise RuntimeError(f"[dflash_causal] drafter layers would run with the wrong causal "
                           f"mask (layer: [expected, got]): {bad}")


def _patch(mod):
    cls = mod.DFlashSpeculator
    if getattr(cls, "_dflash_causal_patched", False):  # install() may run more than once
        return
    group_cls = _group_cls()
    orig_set_attn, orig_capture, orig_generate = cls.set_attn, cls.capture, cls._generate_draft

    def set_attn(self, *args, **kwargs):
        orig_set_attn(self, *args, **kwargs)
        # set_attn runs once per KV cache (re)initialization. After each, check the first drafter
        # metadata of BOTH build paths (CausalAttentionGroup overrides both): which comes first
        # depends on vLLM's startup (0.34.0: warmup_kernels' steps draft eagerly before
        # capture_model), and FULL graphs replay the capture-built one in serving, where no eager
        # draft may ever run.
        self._dflash_causal_expected = _split(self, group_cls)
        self._dflash_causal_pending = {"eager", "capture"} if self._dflash_causal_expected else set()

    def capture(self, *args, **kwargs):
        # DFlashCudaGraphManager.capture calls _generate_draft with capture-built metadata only.
        self._dflash_causal_capturing = True
        try:
            return orig_capture(self, *args, **kwargs)
        finally:
            self._dflash_causal_capturing = False

    def _generate_draft(self, num_reqs, num_tokens_padded, attn_metadata, *args, **kwargs):
        pending = getattr(self, "_dflash_causal_pending", None)
        if pending and attn_metadata is not None:  # None: memory-profiling dummy run, no metadata
            path = "capture" if getattr(self, "_dflash_causal_capturing", False) else "eager"
            if path in pending:
                pending.discard(path)
                _check(self._dflash_causal_expected, attn_metadata, path)
        return orig_generate(self, num_reqs, num_tokens_padded, attn_metadata, *args, **kwargs)

    cls.set_attn = set_attn
    cls.capture = capture
    cls._generate_draft = _generate_draft
    cls._dflash_causal_patched = True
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
