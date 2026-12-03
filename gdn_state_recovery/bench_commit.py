"""R-034: commit launch batching at realistic scale, inside the vLLM image.

24 GDN layers (each its own state tensor + record buffers, as in vLLM), single-slot layout,
R requests x T = 9. For each R: record all layers once (fused path), then time
  * commit_all with C-008's batched single launch (GDN_RC_COMMIT_BATCHED=1), and
  * commit_all with the per-layer loop (C-004..C-007),
plus the HBM-traffic roofline (each layer reads and writes the full state of each request once).
Also times one record_verify call per layer for reference. CUDA-event timing over repeated calls.
NB: single-slot commit is in place, so repeated commits keep evolving the state (values drift);
that does not change the memory traffic or the timing, and correctness is covered by R-028u.
"""
import json
import os
import sys

import torch

os.environ["GDN_RECORD_COMMIT"] = "1"
os.environ["GDN_RC_SINGLE_SLOT"] = "1"
sys.path.insert(0, "/opt/patches")
import gdn_record_commit as rc  # noqa: E402

H, HV, K, V, T, L = 16, 32, 128, 128, 9, 24
PEAK_TBS = 3.35


def setup(R, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    dev = "cuda"
    rc._LAYERS.clear()
    rc._FLAGS = None
    rc._TABLE[0] = None
    rc._SINGLE_SLOT = True
    cu = torch.arange(0, (R + 1) * T, T, device=dev, dtype=torch.int32)
    acc = torch.ones(R, device=dev, dtype=torch.int32)
    idx = torch.zeros(R, T, device=dev, dtype=torch.int32)
    idx[:, 0] = torch.arange(1, R + 1, device=dev, dtype=torch.int32)
    states = []
    rec_ms = []
    for layer in range(L):
        state = torch.randn(R + 1, HV, V, K, generator=g, device=dev) * 0.1
        mixed = torch.randn(R * T, 2 * H * K + HV * V, generator=g, device=dev).to(torch.bfloat16)
        a = torch.randn(R * T, HV, generator=g, device=dev).to(torch.bfloat16)
        b = torch.randn(R * T, HV, generator=g, device=dev).to(torch.bfloat16)
        kw = dict(mixed_qkv=mixed, a=a, b=b, A_log=torch.randn(HV, device=dev) * 0.5,
                  dt_bias=torch.randn(HV, device=dev) * 0.5, cu_seqlens=cu, num_accepted_tokens=acc,
                  output_gate=torch.randn(R * T, HV, V, device=dev).to(torch.bfloat16),
                  norm_weight=torch.rand(V, device=dev).to(torch.bfloat16), scale=K ** -0.5,
                  norm_eps=1e-6, output_gate_activation="silu")
        out = torch.empty(R * T, HV, V, device=dev, dtype=torch.bfloat16)
        rc._CURRENT_LAYER[0] = f"model.layers.{layer}.linear_attn"
        rc.record_verify(state=state, out=out, state_indices=idx, **kw)   # alloc + warm-up
        s0, s1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s0.record()
        for _ in range(10):
            rc.record_verify(state=state, out=out, state_indices=idx, **kw)
        s1.record()
        torch.cuda.synchronize()
        rec_ms.append(s0.elapsed_time(s1) / 10)
        states.append(state)
    rc._CURRENT_LAYER[0] = None
    num_sampled = torch.randint(1, T + 1, (R,), generator=g, device=dev, dtype=torch.int32)
    return states, num_sampled, sum(rec_ms)


def time_commit(num_sampled, batched, iters=20):
    rc._COMMIT_BATCHED = batched
    rc._COMMIT_BATCH_MAX_R = 1 << 30   # R-034 measures both paths at every R
    rc.commit_all(num_sampled)          # warm-up / JIT
    torch.cuda.synchronize()
    s0, s1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s0.record()
    for _ in range(iters):
        rc.commit_all(num_sampled)
    s1.record()
    torch.cuda.synchronize()
    return s0.elapsed_time(s1) / iters


if __name__ == "__main__":
    out = []
    for R in (1, 8, 32, 64, 128, 256):
        states, ns, rec_ms = setup(R)
        rows = {}
        for batched in (True, False, True, False):   # interleaved twice to expose drift
            rows.setdefault(batched, []).append(time_commit(ns, batched))
        bytes_ = 2 * L * R * HV * V * K * 4
        b_ms, l_ms = min(rows[True]), min(rows[False])
        r = {"R": R, "commit_batched_ms": b_ms, "commit_loop_ms": l_ms,
             "batched_over_loop": b_ms / l_ms,
             "batched_TBps": bytes_ / b_ms / 1e9, "loop_TBps": bytes_ / l_ms / 1e9,
             "roofline_ms": bytes_ / (PEAK_TBS * 1e12) * 1e3,
             "record_24_layers_ms": rec_ms,
             "record_TBps": (L * R * HV * V * K * 4) / rec_ms / 1e9}
        out.append(r)
        print(json.dumps(r), flush=True)
        del states
        torch.cuda.empty_cache()
    print(json.dumps(out, indent=1))
