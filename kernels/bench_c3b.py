"""T6 (D-030 gate 1): production-kernel timing of C3b vs today's record + commit, per step.

24 GDN layers (own state tensor + record buffers each), single slot, align mode (bs = 576, one mamba
group), R requests x T = 9 verified tokens (fused path, as pure spec-decode steps). Accepted counts
n = a + 1 are sampled from the R-065 per-position acceptance (SR-005, MT and GSM). num_computed is
spread uniformly so ~n/576 of the rows cross a block boundary (eager commit), as in serving.
  today: 24 x record_verify + commit_all (C-008b dispatch: batched below 32 rows, per-layer above)
  C3b:   24 x record_verify (with the prologue folding the previous step's pending) + c3b_postprocess
         (bookkeeping + eager commit of the crossing rows), in steady state (pending from the
         previous iteration, same n distribution).
Both timed with CUDA events over repeated steps; the ratio C3b / today is the gate (<= 0.93 GO).
"""
import json
import os
import random
import sys
from types import SimpleNamespace

import torch

os.environ["GDN_RECORD_COMMIT"] = "1"
os.environ["GDN_RC_SINGLE_SLOT"] = "1"
os.environ["GDN_RC_SINGLE_SLOT_ALIGN"] = "1"
sys.path.insert(0, "/opt/patches")
import gdn_record_commit as rc  # noqa: E402

H, HV, K, V, T, L = 16, 32, 128, 128, 9, 24
BS = 576
P_ACC = {"mtbench": [0.18, 0.21, 0.14, 0.09, 0.06, 0.05, 0.04, 0.03, 0.20],
         "gsm8k": [0.09, 0.12, 0.09, 0.07, 0.06, 0.06, 0.05, 0.05, 0.41]}


def reset(c3b, max_reqs):
    rc._LAYERS.clear()
    rc._LAYER_GROUP.clear()
    rc._TABLE[0] = None
    rc._C3B_TABLE[0] = None
    rc._GROUPS_DONE[0] = False
    rc._FLAGS = None
    rc._STATS["buffers_per_layer"] = {}
    rc._STATS["rebinds"] = 0
    rc._MAX_REQS = max_reqs
    rc._SINGLE_SLOT = rc._SINGLE_SLOT_ALIGN = True
    rc._NO_BOUNDARY = False
    rc._COMMIT_FMA = True
    rc._COMMIT_BATCHED = True
    rc._COMMIT_BATCH_MAX_R = 32
    rc._C3B = c3b
    rc._C3B_CHECK = 0
    rc._C3B_MIN_R = 0
    rc._C3B_MARGIN = 0
    rc._C3B_STATE.clear()
    rc._C3B_FLAGS.update(book_due=False, real_step=False, steps=0)


def setup(R, dist, seed=0):
    dev = "cuda"
    g = torch.Generator(device=dev).manual_seed(seed)
    rnd = random.Random(seed)
    n_slots = 2 * R + 2                                   # running blocks 1..R, checkpoint blocks R+1..2R
    states, kws = [], []
    for l in range(L):
        states.append(torch.randn(n_slots, HV, V, K, generator=g, device=dev) * 0.1)
    NT = R * T
    cu = torch.arange(0, (R + 1) * T, T, device=dev, dtype=torch.int32)
    idx = torch.zeros(R, T, device=dev, dtype=torch.int32)
    idx[:, 0] = torch.arange(1, R + 1, device=dev, dtype=torch.int32)
    acc = torch.ones(R, device=dev, dtype=torch.int32)
    for l in range(L):
        kws.append(dict(mixed_qkv=torch.randn(NT, 2 * H * K + HV * V, generator=g, device=dev).to(torch.bfloat16),
                        a=torch.randn(NT, HV, generator=g, device=dev).to(torch.bfloat16),
                        b=torch.randn(NT, HV, generator=g, device=dev).to(torch.bfloat16),
                        A_log=torch.randn(HV, generator=g, device=dev) * 0.5,
                        dt_bias=torch.randn(HV, generator=g, device=dev) * 0.5,
                        output_gate=torch.randn(NT, HV, V, generator=g, device=dev).to(torch.bfloat16),
                        norm_weight=torch.rand(V, generator=g, device=dev).to(torch.bfloat16),
                        scale=K ** -0.5, norm_eps=1e-6, output_gate_activation="silu"))
    out = torch.empty(NT, HV, V, device=dev, dtype=torch.bfloat16)
    a = torch.tensor(rnd.choices(range(9), weights=dist, k=R), device=dev, dtype=torch.int32)
    num_sampled = a + 1
    # num_computed after the step, spread so that a boundary is crossed with probability ~n/BS
    nc = torch.tensor([rnd.randint(BS, 8 * BS) for _ in range(R)], device=dev, dtype=torch.int32)
    W = 16
    bt = torch.zeros(R, W, dtype=torch.int32, device=dev)
    for r in range(R):
        bt[r, :] = R + 1 + r                              # any checkpoint column -> this request's ck block
    ctx = SimpleNamespace(is_initialized=True, block_size=BS, block_table_stride_req=W,
                          block_table_ptrs=torch.tensor([bt.data_ptr()], dtype=torch.int64, device=dev))
    idx_map = torch.arange(R, device=dev, dtype=torch.int32)
    for l in range(L):
        rc._LAYER_GROUP[f"model.layers.{l}.linear_attn"] = 0
    crossing = int(((nc - num_sampled) // BS != nc // BS).sum())
    return dict(states=states, kws=kws, cu=cu, idx=idx, acc=acc, out=out, num_sampled=num_sampled, nc=nc,
                ctx=ctx, bt=bt, idx_map=idx_map, crossing=crossing)


def record_all(s):
    for l in range(L):
        rc._CURRENT_LAYER[0] = f"model.layers.{l}.linear_attn"
        rc.record_verify(state=s["states"][l], out=s["out"], state_indices=s["idx"], cu_seqlens=s["cu"],
                         num_accepted_tokens=s["acc"], **s["kws"][l])
    rc._CURRENT_LAYER[0] = None


def step_today(s):
    if rc._FLAGS is not None:
        rc._FLAGS.zero_()
    record_all(s)
    rc.commit_all(s["num_sampled"], s["nc"], s["idx_map"], BS, s["ctx"])


def step_c3b(s, mstate):
    rc.c3b_stage(s["idx_map"], s["idx_map"].shape[0])   # C-026: the preprocess_state hook's one launch
    rc._C3B_FLAGS["book_due"] = True
    record_all(s)
    rc.c3b_postprocess(mstate, s["idx_map"], s["num_sampled"], s["nc"])


def timed(fn, iters):
    fn()
    torch.cuda.synchronize()
    best = None
    for _ in range(3):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(iters):
            fn()
        e1.record()
        torch.cuda.synchronize()
        t = e0.elapsed_time(e1) / iters
        best = t if best is None else min(best, t)
    return best


if __name__ == "__main__":
    rc._c3b_report = lambda: None      # no periodic host sync inside the timed loops (counters read at the end)
    rows = []
    for ds, dist in P_ACC.items():
        for R in (1, 2, 4, 8, 16, 32, 64, 128, 256):
            iters = 20 if R >= 64 else 50
            reset(False, R)
            s = setup(R, dist)
            t_today = timed(lambda: step_today(s), iters)
            # record-only and commit-only split of today's step
            t_rec = timed(lambda: record_all(s), iters)
            del s
            torch.cuda.empty_cache()
            reset(True, R)
            rc._c3b_alloc(R, torch.device("cuda"))
            s = setup(R, dist)
            mstate = SimpleNamespace(_mamba_ctx=s["ctx"], _align_mode=True)
            step_c3b(s, mstate)                             # creates the steady-state pending
            t_c3b = timed(lambda: step_c3b(s, mstate), iters)
            st = rc.c3b_stats()
            row = {"dataset": ds, "R": R, "today_ms": t_today, "today_record_ms": t_rec,
                   "today_commit_ms": t_today - t_rec, "c3b_ms": t_c3b, "ratio_c3b_over_today": t_c3b / t_today,
                   "crossing_rows": s["crossing"], "c3b_stats": st}
            rows.append(row)
            print(json.dumps(row), flush=True)
            del s
            torch.cuda.empty_cache()
    r256 = {r["dataset"]: r["ratio_c3b_over_today"] for r in rows if r["R"] == 256}
    gate = "GO" if all(v <= 0.93 for v in r256.values()) else (
        "CORRECTNESS_ONLY" if all(v <= 0.96 for v in r256.values()) else "STOP")
    print(json.dumps({"gate1_speed_R256": r256, "verdict": gate}), flush=True)
