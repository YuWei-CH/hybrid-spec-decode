"""R-035: C-009 chunked record kernel vs the current sequential record kernel (bitwise = upstream).

Single-layer, fused pure-decode path, Qwen3.5-4B GDN shapes, T = 9, multi-slot layout (so the
committed state can be compared against what upstream's kernel writes). For each R:
  * errors of the chunk version vs upstream: out (bf16, after gated RMSNorm), rec_u, and the
    state after commit(num_sampled) -- max abs and max relative (to the tensor's max abs);
  * the same errors for the sequential record kernel (should be exactly 0: sanity check);
  * timings (CUDA events, median of 3 x 20 calls): upstream, sequential record, chunk record
    for a few (BV, num_warps).
Also one variable-length case (requests verify 1..T tokens).
"""
import json
import os
import sys

import torch

os.environ["GDN_RECORD_COMMIT"] = "1"
sys.path.insert(0, "/opt/patches")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gdn_record_commit as rc  # noqa: E402
from gdn_record_chunk import record_verify_chunk  # noqa: E402
from vllm.third_party.flash_linear_attention.ops.fused_gdn_decode_post_conv_mtp import (  # noqa: E402
    fused_gdn_decode_post_conv_mtp_triton as upstream)

H, HV, K, V, T = 16, 32, 128, 128, 9


def make(R, seed=0, varlen=False):
    g = torch.Generator(device="cuda").manual_seed(seed)
    dev = "cuda"
    n_slots = 1 + R * T + 4
    state = torch.randn(n_slots, HV, V, K, generator=g, device=dev) * 0.1
    perm = torch.randperm(n_slots - 1, generator=g, device=dev) + 1
    idx = perm[: R * T].view(R, T).to(torch.int32).contiguous()
    accepted = torch.randint(1, T + 1, (R,), generator=g, device=dev, dtype=torch.int32)
    lens = (torch.randint(1, T + 1, (R,), generator=g, device=dev, dtype=torch.int32) if varlen
            else torch.full((R,), T, device=dev, dtype=torch.int32))
    cu = torch.zeros(R + 1, device=dev, dtype=torch.int32)
    cu[1:] = torch.cumsum(lens, 0)
    NT = int(cu[-1])
    kw = dict(mixed_qkv=torch.randn(NT, 2 * H * K + HV * V, generator=g, device=dev).to(torch.bfloat16),
              a=torch.randn(NT, HV, generator=g, device=dev).to(torch.bfloat16),
              b=torch.randn(NT, HV, generator=g, device=dev).to(torch.bfloat16),
              A_log=torch.randn(HV, generator=g, device=dev) * 0.5,
              dt_bias=torch.randn(HV, generator=g, device=dev) * 0.5,
              cu_seqlens=cu, num_accepted_tokens=accepted,
              output_gate=torch.randn(NT, HV, V, generator=g, device=dev).to(torch.bfloat16),
              norm_weight=torch.rand(V, generator=g, device=dev).to(torch.bfloat16),
              scale=K ** -0.5, norm_eps=1e-6, output_gate_activation="silu")
    num_sampled = ((torch.rand(R, generator=g, device=dev) * lens).long() + 1).to(torch.int32)
    return state, idx, kw, NT, num_sampled


def err(x, ref):
    d = (x.float() - ref.float()).abs()
    m = ref.float().abs().max().item()
    return {"max_abs": d.max().item(), "max_rel": d.max().item() / max(m, 1e-30)}


def run(path, state, idx, kw, NT, num_sampled, **ck):
    rc._LAYERS.clear(); rc._FLAGS = None; rc._TABLE[0] = None; rc._SINGLE_SLOT = False
    st = state.clone()
    out = torch.empty(NT, HV, V, device="cuda", dtype=torch.bfloat16)
    if path == "seq":
        rc.record_verify(state=st, out=out, state_indices=idx, **kw)
    else:
        record_verify_chunk(rc, state=st, out=out, state_indices=idx, **kw, **ck)
    buf = next(iter(rc._LAYERS.values()))
    rec_u = buf["rec_u"].clone()
    rc.commit_all(num_sampled)
    torch.cuda.synchronize()
    return out, rec_u, st


def timed(fn, reps=3, iters=20):
    fn(); torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        s0, s1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s0.record()
        for _ in range(iters):
            fn()
        s1.record(); torch.cuda.synchronize()
        ts.append(s0.elapsed_time(s1) / iters * 1e3)
    return sorted(ts)[1]


if __name__ == "__main__":
    results = []
    # R-035b: (BV, warps, big-dot precision, small-dot precision)
    tiles = [(64, 4, "ieee", "ieee"), (64, 4, "tf32x3", "ieee"), (128, 4, "tf32x3", "ieee"),
             (128, 8, "tf32x3", "ieee"), (64, 4, "tf32x3", "tf32x3"), (64, 4, "tf32", "ieee")]
    for R, varlen in ((8, False), (64, False), (128, False), (256, False)):
        state, idx, kw, NT, ns = make(R, seed=R, varlen=varlen)
        st_up = state.clone()
        out_up = torch.empty(NT, HV, V, device="cuda", dtype=torch.bfloat16)
        upstream(state=st_up, out=out_up, state_indices=idx, **kw)
        rows = torch.arange(R, device="cuda")
        want = idx[rows, ns.long() - 1].long()
        row = {"R": R, "varlen": varlen}
        o_s, u_s, st_s = run("seq", state, idx, kw, NT, ns)
        row["seq_vs_upstream"] = {"out": err(o_s, out_up), "state": err(st_s[want], st_up[want])}
        for BV, w, bp, sp in tiles:
            o_c, u_c, st_c = run("chunk", state, idx, kw, NT, ns, BV=BV, num_warps=w, big_prec=bp, small_prec=sp)
            row[f"chunk_{BV}_{w}_{bp}_{sp}_vs_upstream"] = {"out": err(o_c, out_up), "rec_u": err(u_c, u_s),
                                                  "state": err(st_c[want], st_up[want])}
        # timings
        st_t = state.clone()
        out_t = torch.empty(NT, HV, V, device="cuda", dtype=torch.bfloat16)
        row["t_upstream_us"] = timed(lambda: upstream(state=st_t, out=out_t, state_indices=idx, **kw))
        rc._LAYERS.clear(); rc._FLAGS = None; rc._TABLE[0] = None
        row["t_seq_us"] = timed(lambda: rc.record_verify(state=st_t, out=out_t, state_indices=idx, **kw))
        for BV, w, bp, sp in tiles:
            row[f"t_chunk_{BV}_{w}_{bp}_{sp}_us"] = timed(lambda: record_verify_chunk(
                rc, state=st_t, out=out_t, state_indices=idx, **kw, BV=BV, num_warps=w,
                big_prec=bp, small_prec=sp))
        row["roofline_us"] = R * HV * V * K * 4 / 3.35e12 * 1e6
        results.append(row)
        print(json.dumps(row), flush=True)
        del state, st_up, st_t
        torch.cuda.empty_cache()
    print(json.dumps(results, indent=1))
