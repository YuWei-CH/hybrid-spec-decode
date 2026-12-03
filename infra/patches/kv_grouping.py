"""C-011: KV cache group size override for hybrid target + drafter.

Why (R-037, R-031s): vLLM's `_get_kv_cache_groups_uniform_page_size` sets the group size to the
SMALLEST layer count among KV spec buckets (a heuristic for n:1 hybrid patterns). Qwen3.5-4B alone
has 24 GDN + 8 attention layers -> group size 8 -> 4 KV cache groups. Adding the DFlash drafter adds
spec buckets with very few layers, the group size collapses to 1 and every layer becomes its own
group: 38 groups. The scheduler's KV bookkeeping is a Python loop over groups x requests every
step, ~8-20x more expensive than without speculation (7-18 vs 0.9 ms/step).

What: when KV_GROUP_SIZE=G is set, wrap the function so the same grouping code runs with group
size G (buckets that are not a multiple of G get padding layers, exactly as upstream pads today,
with upstream's padding warning). Logs the bucket sizes and the resulting number of groups.

C-012 (KV_SWA_AS_FULL=1, R-041 "fourth wall"): with G=8 the drafter's two small buckets
(5 SlidingWindow + 1 FullAttention layers, 8 KV heads x 128) are each padded to 8 layers, so per
576-token block a request holds 8+8 drafter pages of which only 6 are used (1-layer group: 7/8
wasted). Before bucketing, promote SlidingWindowSpec -> FullAttentionSpec(sliding_window=W), the
same conversion upstream applies when the hybrid allocator is disabled
(`_promote_local_kv_cache_specs`: "Attention modules keep their original sliding-window compute
behavior"). The 6 drafter layers then merge into one bucket (FullAttentionSpec.merge accepts the
mix of window/no-window layers). Cost: blocks outside the window are no longer freed -- irrelevant
while contexts stay below the window (DFlash drafter: 4096), more KV per request beyond it.
C-012 runs inside the C-011 override, so KV_SWA_AS_FULL=1 without KV_GROUP_SIZE is an error.
"""
import importlib.abc
import importlib.util
import json
import os
import sys

_G = int(os.environ.get("KV_GROUP_SIZE") or 0)
_SWA_AS_FULL = os.environ.get("KV_SWA_AS_FULL", "0") == "1"
_TARGET = "vllm.v1.core.kv_cache_planning"


def _promote_swa(kv_cache_spec):
    """C-012: SlidingWindowSpec -> FullAttentionSpec(sliding_window=W), in place (like upstream)."""
    from dataclasses import fields

    from vllm.v1.kv_cache_interface import AttentionSpec, FullAttentionSpec, SlidingWindowSpec
    names = [f.name for f in fields(AttentionSpec) if f.init]
    promoted = {}
    for layer, spec in kv_cache_spec.items():
        if type(spec) is SlidingWindowSpec:
            promoted[layer] = FullAttentionSpec(**{n: getattr(spec, n) for n in names},
                                                sliding_window=spec.sliding_window)
    kv_cache_spec.update(promoted)
    if promoted:
        w = sorted({s.sliding_window for s in promoted.values()})
        _log({"type": "swa_promoted", "num_layers": len(promoted), "windows": w})


def _log(rec):
    print(f"[kv_grouping] {json.dumps(rec)}", file=sys.stderr, flush=True)


def _patch(mod):
    from collections import defaultdict

    def cdiv(a, b):
        return -(-a // b)

    def grouped(kv_cache_spec):
        # Same bucketing as upstream (same spec, then mergeable specs), but group size = _G.
        if _SWA_AS_FULL:
            _promote_swa(kv_cache_spec)
        same_type_layers = defaultdict(list)
        for layer_name, layer_spec in kv_cache_spec.items():
            same_type_layers[layer_spec].append(layer_name)
        layer_buckets, spec_buckets = [], []
        for layer_spec, layer_names in same_type_layers.items():
            for names, specs in zip(layer_buckets, spec_buckets):
                try:
                    type(specs[0]).merge([*specs, layer_spec])
                except (AssertionError, ValueError):
                    continue
                names.extend(layer_names)
                specs.append(layer_spec)
                break
            else:
                layer_buckets.append(list(layer_names))
                spec_buckets.append([layer_spec])
        grouped_layers = []
        for layers in layer_buckets:
            # Upstream's padding warning (same wording, same module logger).
            num_padding_layers = _G - len(layers) % _G
            if num_padding_layers != _G:
                mod.logger.warning(
                    "Add %d padding layers, may waste at most %.2f%% KV cache memory",
                    num_padding_layers,
                    num_padding_layers / len(layers) * 100,
                )
            num_groups = cdiv(len(layers), _G)
            for i in range(num_groups):
                grouped_layers.append(layers[i::num_groups])
        _log({"type": "grouping", "group_size": _G, "swa_as_full": _SWA_AS_FULL,
              "buckets": [[type(s[0]).__name__, len(n)] for n, s in zip(layer_buckets, spec_buckets)],
              "upstream_group_size": min(len(n) for n in layer_buckets),
              "num_groups": len(grouped_layers)})
        return mod.create_kv_cache_group_specs(kv_cache_spec, grouped_layers)

    mod._get_kv_cache_groups_uniform_page_size = grouped
    _log({"type": "installed", "group_size": _G, "swa_as_full": _SWA_AS_FULL})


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
    if _SWA_AS_FULL and _G <= 0:
        # The promotion is done by grouped(), which only replaces upstream when G > 0: without G,
        # KV_SWA_AS_FULL=1 would silently do nothing.
        raise RuntimeError("[kv_grouping] KV_SWA_AS_FULL=1 needs KV_GROUP_SIZE=G>0 "
                           "(C-012 runs inside the C-011 grouping override)")
    if _G <= 0:
        return
    if _TARGET in sys.modules:
        _patch(sys.modules[_TARGET])
    elif not any(isinstance(f, _Finder) for f in sys.meta_path):
        sys.meta_path.insert(0, _Finder())


install()
