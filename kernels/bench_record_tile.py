"""C3a (R-019): tile sweep for the fused-path record kernel, inside the vLLM image.

For each batch size R (T = 9 = 1+k, Qwen3.5-4B GDN shapes) and each (BV, num_warps):
  * time record_verify (incl. upstream's gated-RMSNorm epilogue) with triton.testing.do_bench,
  * check `out` and the committed state are bitwise equal to upstream's Triton kernel.
Reference timings: upstream fused_gdn_decode_post_conv_mtp_triton, and our commit kernel.
"""
import json
import os
import sys

import torch
import triton

os.environ["GDN_RECORD_COMMIT"] = "1"
sys.path.insert(0, "/opt/patches")
import gdn_record_commit as rc  # noqa: E402
from vllm.third_party.flash_linear_attention.ops.fused_gdn_decode_post_conv_mtp import (  # noqa: E402
    fused_gdn_decode_post_conv_mtp_triton as upstream)

H, HV, K, V, T = 16, 32, 128, 128, 9


def inputs(R, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    dev = "cuda"
    n_slots = 1 + R * T + R + 4
    state = torch.randn(n_slots, HV, V, K, generator=g, device=dev) * 0.1
    perm = torch.randperm(n_slots - 1, generator=g, device=dev) + 1
    idx = perm[: R * T].view(R, T).to(torch.int32).contiguous()
    acc = torch.randint(1, T + 1, (R,), generator=g, device=dev, dtype=torch.int32)
    kw = dict(mixed_qkv=torch.randn(R * T, 2 * H * K + HV * V, generator=g, device=dev).to(torch.bfloat16),
              a=torch.randn(R * T, HV, generator=g, device=dev).to(torch.bfloat16),
              b=torch.randn(R * T, HV, generator=g, device=dev).to(torch.bfloat16),
              A_log=torch.randn(HV, generator=g, device=dev) * 0.5,
              dt_bias=torch.randn(HV, generator=g, device=dev) * 0.5,
              cu_seqlens=torch.arange(0, (R + 1) * T, T, device=dev, dtype=torch.int32),
              num_accepted_tokens=acc,
              output_gate=torch.randn(R * T, HV, V, generator=g, device=dev).to(torch.bfloat16),
              norm_weight=torch.rand(V, generator=g, device=dev).to(torch.bfloat16),
              scale=K ** -0.5, norm_eps=1e-6, output_gate_activation="silu")
    ns = torch.randint(1, T + 1, (R,), generator=g, device=dev, dtype=torch.int32)
    return state, idx, kw, ns


def main():
    res = []
    rc._SINGLE_SLOT = False
    rc._REC_TILE = "upstream"   # "default_record" below = the C-004/C-005 heuristic
    for R in (8, 32, 64, 128, 256):
        state, idx, kw, ns = inputs(R)
        st_up = state.clone()
        out_up = torch.empty(R * T, HV, V, device="cuda", dtype=torch.bfloat16)
        upstream(state=st_up, out=out_up, state_indices=idx, **kw)
        st_tmp, out_tmp = state.clone(), torch.empty_like(out_up)   # timing writes slots: keep st_up pristine
        t_up = triton.testing.do_bench(lambda: upstream(state=st_tmp, out=out_tmp, state_indices=idx, **kw),
                                       warmup=25, rep=200)
        want = idx[torch.arange(R, device="cuda"), ns.long() - 1].long()
        row = {"R": R, "upstream_us": t_up * 1e3, "configs": []}
        for bv in (16, 32, 64, 128):
            for w in (1, 2, 4, 8):
                rc._REC_BV, rc._REC_WARPS = bv, w
                rc._LAYERS.clear()
                rc._FLAGS = None
                st = state.clone()
                out = torch.empty_like(out_up)
                try:
                    rc.record_verify(state=st, out=out, state_indices=idx, **kw)
                    rc.commit_all(ns)
                    torch.cuda.synchronize()
                    ok_out = bool(torch.equal(out, out_up))
                    ok_state = all(bool(torch.equal(st[d], st_up[d])) for d in want.tolist())
                    maxerr = max((st[d] - st_up[d]).abs().max().item() for d in want.tolist())
                    t = triton.testing.do_bench(lambda: rc.record_verify(state=st, out=out, state_indices=idx, **kw),
                                                warmup=25, rep=200)
                    row["configs"].append({"BV": bv, "warps": w, "record_us": t * 1e3, "out_bitwise": ok_out,
                                           "state_bitwise": ok_state, "state_maxerr": maxerr})
                except Exception as e:  # e.g. out of resources
                    row["configs"].append({"BV": bv, "warps": w, "error": f"{type(e).__name__}: {str(e)[:120]}"})
        rc._REC_BV, rc._REC_WARPS = 0, 0
        rc._LAYERS.clear(); rc._FLAGS = None
        st = state.clone(); out = torch.empty_like(out_up)
        rc.record_verify(state=st, out=out, state_indices=idx, **kw)
        row["commit_us"] = triton.testing.do_bench(lambda: rc.commit_all(ns), warmup=25, rep=200) * 1e3
        row["default_record_us"] = triton.testing.do_bench(
            lambda: rc.record_verify(state=st, out=out, state_indices=idx, **kw), warmup=25, rep=200) * 1e3
        res.append(row)
        best = min((c for c in row["configs"] if "record_us" in c), key=lambda c: c["record_us"])
        best_bw = min((c for c in row["configs"] if c.get("out_bitwise") and c.get("state_bitwise")),
                      key=lambda c: c["record_us"], default=None)
        print(f"R={R:3} upstream={t_up*1e3:7.1f}us default_record={row['default_record_us']:7.1f}us "
              f"commit={row['commit_us']:6.1f}us | best={best['BV']}/{best['warps']} {best['record_us']:6.1f}us "
              f"bitwise={best['out_bitwise'] and best['state_bitwise']} | best_bitwise="
              f"{(best_bw['BV'], best_bw['warps'], round(best_bw['record_us'], 1)) if best_bw else None}", flush=True)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
