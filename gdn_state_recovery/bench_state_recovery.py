"""E1 (docs/state_recovery_eval.md): kernel-level roofline of GDN state-recovery designs.

Questions (pre-registered P1-P3, plus the per-step design totals of section 2.2):
  A. Does replay time depend on the number of replayed steps n?  forward (S0 -> S_n) and
     backward (S_T -> S_n, S_{t-1} = (S_t - u_t k_t^T) / alpha_t), n up to 128.
  B. What does each extra full-state write inside verify cost?  verify-record with a checkpoint
     store every M tokens (M=0: none = ours, M=T: S_K only = D1, M=3/5: sparse = D2, M=1: all = upstream).
  C. Per-step totals of each design at a realistic per-request accepted-length mix (sampled from the
     R-065 per-position acceptance, SR-005), including C3b (commit fused into the next verify).
     Pointer swaps (D1 at a=K, D2 on a checkpoint hit) are assumed free -> optimistic for D1/D2.
  D. Calibration: production commit (gdn_record_commit.commit_all, 24 layers, R=256) vs n = 1..9.

All prototype kernels share gdn_state_recovery/gdn_recover.py's math and tiling (BV=32, 4 warps, grid (B, HV, V/BV)).
B = R requests x L layers in one launch (state tensors of different layers are independent; this
drops per-layer launch overhead, which matters only at small R).
"""
import json
import os
import sys

import torch
import triton
import triton.language as tl
from triton.testing import do_bench

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gdn_recover as g  # noqa: E402
from gdn_recover import _gates, _load_qk  # noqa: E402  (jit helpers called from the kernels below)

H, HV, K, V, BV = 16, 32, 128, 128, 32
PEAK_TBS = 3.35
STATE_B = HV * V * K * 4          # bytes of one request's state in one layer (2 MiB)

# P(a), a = accepted drafts 0..8, our base config at c=256 (R-065a2 MT, R-065b2 GSM; SR-005)
P_ACC = {"mtbench": [0.18, 0.21, 0.14, 0.09, 0.06, 0.05, 0.04, 0.03, 0.20],
         "gsm8k": [0.09, 0.12, 0.09, 0.07, 0.06, 0.06, 0.05, 0.05, 0.41]}


# ----------------------------------------------------------------------------- kernels

@triton.jit
def _fwd(src, dst, ru, rk, ra, n_ptr, T: tl.constexpr, HV: tl.constexpr, K: tl.constexpr,
         V: tl.constexpr, BV: tl.constexpr):
    bi, h, vt = tl.program_id(0).to(tl.int64), tl.program_id(1), tl.program_id(2)  # int64: ck buffers exceed 2^31 elements
    n = tl.load(n_ptr + bi)
    offs_k = tl.arange(0, K)
    offs_v = vt * BV + tl.arange(0, BV)
    s_off = ((bi * HV + h) * V + offs_v[:, None]) * K + offs_k[None, :]
    S = tl.load(src + s_off)
    for t in range(0, n):
        rec = (bi * T + t) * HV + h
        a = tl.load(ra + rec)
        u = tl.load(ru + rec * V + offs_v)
        k = tl.load(rk + rec * K + offs_k)
        S = S * a + u[:, None] * k[None, :]
    tl.store(dst + s_off, S)


@triton.jit
def _bwd(src, dst, ru, rk, ra, n_ptr, T: tl.constexpr, HV: tl.constexpr, K: tl.constexpr,
         V: tl.constexpr, BV: tl.constexpr):
    """src holds S_T (state after all T records); writes S_n to dst."""
    bi, h, vt = tl.program_id(0).to(tl.int64), tl.program_id(1), tl.program_id(2)  # int64: ck buffers exceed 2^31 elements
    n = tl.load(n_ptr + bi)
    offs_k = tl.arange(0, K)
    offs_v = vt * BV + tl.arange(0, BV)
    s_off = ((bi * HV + h) * V + offs_v[:, None]) * K + offs_k[None, :]
    S = tl.load(src + s_off)
    for i in range(0, T - n):
        rec = (bi * T + (T - 1 - i)) * HV + h
        a = tl.load(ra + rec)
        u = tl.load(ru + rec * V + offs_v)
        k = tl.load(rk + rec * K + offs_k)
        S = (S - u[:, None] * k[None, :]) / a
    tl.store(dst + s_off, S)


@triton.jit
def _verify_ck(q_ptr, k_ptr, v_ptr, a_ptr, b_ptr, A_log_ptr, dt_bias_ptr, S0_ptr, o_ptr, ck_ptr,
               rec_u_ptr, rec_k_ptr, rec_alpha_ptr,
               T: tl.constexpr, H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
               BV: tl.constexpr, M: tl.constexpr, NCK: tl.constexpr, RECORD: tl.constexpr):
    """gdn_recover._verify_kernel (RECORD mode) + a full-state store after every M-th token into
    ck[B, NCK, HV, V, K]. M=0: no store. RECORD=0 with M=1 is the upstream write-all kernel."""
    bi, h, vt = tl.program_id(0).to(tl.int64), tl.program_id(1), tl.program_id(2)  # int64: ck buffers exceed 2^31 elements
    hk = h // (HV // H)
    offs_k = tl.arange(0, K)
    offs_v = vt * BV + tl.arange(0, BV)
    S = tl.load(S0_ptr + ((bi * HV + h) * V + offs_v[:, None]) * K + offs_k[None, :])
    for t in tl.static_range(T):
        row = bi * T + t
        alpha, beta = _gates(a_ptr, b_ptr, A_log_ptr, dt_bias_ptr, row, h, HV)
        q, k = _load_qk(q_ptr, k_ptr, row, hk, offs_k, H, K)
        v = tl.load(v_ptr + (row * HV + h) * V + offs_v).to(tl.float32)
        S = S * alpha
        u = beta * (v - tl.sum(S * k[None, :], axis=1))
        S = S + u[:, None] * k[None, :]
        o = tl.sum(S * q[None, :], axis=1)
        tl.store(o_ptr + (row * HV + h) * V + offs_v, o)
        if RECORD:
            rec = (bi * T + t) * HV + h
            tl.store(rec_u_ptr + rec * V + offs_v, u)
            if vt == 0:
                tl.store(rec_k_ptr + rec * K + offs_k, k)
                tl.store(rec_alpha_ptr + rec, alpha)
        if M > 0:
            if (t + 1) % M == 0:
                c = (t + 1) // M - 1
                tl.store(ck_ptr + (((bi * NCK + c) * HV + h) * V + offs_v[:, None]) * K + offs_k[None, :], S)


@triton.jit
def _fused_c3b(q_ptr, k_ptr, v_ptr, a_ptr, b_ptr, A_log_ptr, dt_bias_ptr, S_ptr, o_ptr,
               pu_ptr, pk_ptr, pa_ptr, n_prev_ptr, rec_u_ptr, rec_k_ptr, rec_alpha_ptr,
               T: tl.constexpr, H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
               BV: tl.constexpr):
    """C3b: apply the previous step's accepted records in registers, store the committed state
    once (1R + 1W in total), then verify-record this step's T tokens without any state store."""
    bi, h, vt = tl.program_id(0).to(tl.int64), tl.program_id(1), tl.program_id(2)  # int64: ck buffers exceed 2^31 elements
    hk = h // (HV // H)
    offs_k = tl.arange(0, K)
    offs_v = vt * BV + tl.arange(0, BV)
    s_off = ((bi * HV + h) * V + offs_v[:, None]) * K + offs_k[None, :]
    S = tl.load(S_ptr + s_off)
    n = tl.load(n_prev_ptr + bi)
    for t in range(0, n):
        rec = (bi * T + t) * HV + h
        S = S * tl.load(pa_ptr + rec) + tl.load(pu_ptr + rec * V + offs_v)[:, None] * \
            tl.load(pk_ptr + rec * K + offs_k)[None, :]
    tl.store(S_ptr + s_off, S)
    for t in tl.static_range(T):
        row = bi * T + t
        alpha, beta = _gates(a_ptr, b_ptr, A_log_ptr, dt_bias_ptr, row, h, HV)
        q, k = _load_qk(q_ptr, k_ptr, row, hk, offs_k, H, K)
        v = tl.load(v_ptr + (row * HV + h) * V + offs_v).to(tl.float32)
        S = S * alpha
        u = beta * (v - tl.sum(S * k[None, :], axis=1))
        S = S + u[:, None] * k[None, :]
        tl.store(o_ptr + (row * HV + h) * V + offs_v, tl.sum(S * q[None, :], axis=1))
        rec = (bi * T + t) * HV + h
        tl.store(rec_u_ptr + rec * V + offs_v, u)
        if vt == 0:
            tl.store(rec_k_ptr + rec * K + offs_k, k)
            tl.store(rec_alpha_ptr + rec, alpha)


@triton.jit
def _recover_hybrid(s0, sT, dst, ru, rk, ra, n_ptr, T: tl.constexpr, HV: tl.constexpr,
                    K: tl.constexpr, V: tl.constexpr, BV: tl.constexpr):
    """D1: n == T -> pointer swap (no I/O); else the shorter direction (forward from S0 for n steps,
    or backward from S_T for T - n steps)."""
    bi, h, vt = tl.program_id(0).to(tl.int64), tl.program_id(1), tl.program_id(2)  # int64: ck buffers exceed 2^31 elements
    n = tl.load(n_ptr + bi)
    if n == T:
        return
    offs_k = tl.arange(0, K)
    offs_v = vt * BV + tl.arange(0, BV)
    s_off = ((bi * HV + h) * V + offs_v[:, None]) * K + offs_k[None, :]
    if n <= T - n:
        S = tl.load(s0 + s_off)
        for t in range(0, n):
            rec = (bi * T + t) * HV + h
            S = S * tl.load(ra + rec) + tl.load(ru + rec * V + offs_v)[:, None] * tl.load(rk + rec * K + offs_k)[None, :]
    else:
        S = tl.load(sT + s_off)
        for i in range(0, T - n):
            rec = (bi * T + (T - 1 - i)) * HV + h
            S = (S - tl.load(ru + rec * V + offs_v)[:, None] * tl.load(rk + rec * K + offs_k)[None, :]) / tl.load(ra + rec)
    tl.store(dst + s_off, S)


@triton.jit
def _recover_sparse(s0, ck, dst, ru, rk, ra, n_ptr, T: tl.constexpr, HV: tl.constexpr,
                    K: tl.constexpr, V: tl.constexpr, BV: tl.constexpr, M: tl.constexpr, NCK: tl.constexpr):
    """D2: n on a checkpoint -> pointer swap (no I/O); else forward from the nearest checkpoint <= n."""
    bi, h, vt = tl.program_id(0).to(tl.int64), tl.program_id(1), tl.program_id(2)  # int64: ck buffers exceed 2^31 elements
    n = tl.load(n_ptr + bi)
    if n % M == 0:
        return
    c = n // M
    offs_k = tl.arange(0, K)
    offs_v = vt * BV + tl.arange(0, BV)
    s_off = ((bi * HV + h) * V + offs_v[:, None]) * K + offs_k[None, :]
    if c == 0:
        S = tl.load(s0 + s_off)
    else:
        S = tl.load(ck + (((bi * NCK + c - 1) * HV + h) * V + offs_v[:, None]) * K + offs_k[None, :])
    for t in range(c * M, n):
        rec = (bi * T + t) * HV + h
        S = S * tl.load(ra + rec) + tl.load(ru + rec * V + offs_v)[:, None] * tl.load(rk + rec * K + offs_k)[None, :]
    tl.store(dst + s_off, S)


# ----------------------------------------------------------------------------- helpers

def grid(B):
    return (B, HV, V // BV)


def ms(fn):
    return do_bench(fn, warmup=25, rep=150)


def records(B, T, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    ru = torch.randn(B, T, HV, V, generator=gen, device="cuda") * 0.1
    rk = torch.nn.functional.normalize(torch.randn(B, T, HV, K, generator=gen, device="cuda"), dim=-1)
    ra = 0.5 + 0.5 * torch.rand(B, T, HV, generator=gen, device="cuda")      # alpha in (0.5, 1)
    return ru, rk, ra


def inputs(B, T, seed=0):
    x = g.make_inputs(B, T, seed=seed)
    x["a"] = (x["a"].float() * 0.3 - 2.0).to(torch.bfloat16)                  # keeps alpha moderate
    return x


def sample_n(B, dist, T, seed=1):
    """n = a + 1 replay steps (state after the last committed token + a accepted drafts)."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    p = torch.tensor(dist, device="cuda")
    a = torch.multinomial(p, B, replacement=True, generator=gen)
    return (a + 1).clamp(max=T).to(torch.int32)


def verify_call(x, B, T, M, ck, rec, record=True):
    ru, rk, ra = rec
    o = torch.empty(B * T, HV, V, device="cuda")
    nck = ck.shape[1] if ck is not None else 1
    _verify_ck[grid(B)](x["q"], x["k"], x["v"], x["a"], x["b"], x["A_log"], x["dt_bias"], x["S0"], o,
                        ck if ck is not None else o, ru, rk, ra,
                        T=T, H=H, HV=HV, K=K, V=V, BV=BV, M=M, NCK=nck, RECORD=record, num_warps=4)


# ----------------------------------------------------------------------------- parts

def part_a(R, L, ns=(1, 2, 4, 8, 9, 16, 32, 64, 128)):
    B = R * L
    Tmax = max(ns)
    ru, rk, ra = records(B, Tmax)
    src = torch.randn(B, HV, V, K, device="cuda") * 0.1
    dst = torch.empty_like(src)
    rows = []
    for n in ns:
        nf = torch.full((B,), n, device="cuda", dtype=torch.int32)
        nb = torch.full((B,), Tmax - n, device="cuda", dtype=torch.int32)   # backward n steps
        tf = ms(lambda: _fwd[grid(B)](src, dst, ru, rk, ra, nf, T=Tmax, HV=HV, K=K, V=V, BV=BV, num_warps=4))
        tb = ms(lambda: _bwd[grid(B)](src, dst, ru, rk, ra, nb, T=Tmax, HV=HV, K=K, V=V, BV=BV, num_warps=4))
        state_bytes = 2 * B * STATE_B
        rec_bytes = B * n * HV * (V + K + 1) * 4
        rows.append({"R": R, "L": L, "n": n,
                     "fwd_ms_per_layer": tf / L, "bwd_ms_per_layer": tb / L,
                     "fwd_TBps_state": state_bytes / tf / 1e9, "bwd_TBps_state": state_bytes / tb / 1e9,
                     "fwd_TBps_total": (state_bytes + rec_bytes) / tf / 1e9,
                     "roofline_ms_per_layer": (state_bytes + rec_bytes) / (PEAK_TBS * 1e12) * 1e3 / L,
                     "flop_per_state_byte": n / 4})
        print(json.dumps(rows[-1]), flush=True)
    del ru, rk, ra, src, dst
    torch.cuda.empty_cache()
    return rows


def part_b_c(R, L, T):
    """Verify variants and per-design step totals at T = 1 + K tokens."""
    B = R * L
    x = inputs(B, T)
    rec = tuple(torch.empty(s, device="cuda") for s in ((B, T, HV, V), (B, T, HV, K), (B, T, HV)))
    sparse_m = 3 if T == 9 else 5
    # (M, number of stored states): D1 stores S_T only; D2 stores S_M, S_2M, ... (T=9: S3,S6,S9; T=16: S5,S10,S15)
    variants = {"ours_w0": (0, None), "D1_SK_w1": (T, 1), f"D2_m{sparse_m}": (sparse_m, T // sparse_m)}
    out = {"R": R, "L": L, "T": T, "verify_ms_per_layer": {}, "state_writes": {}}
    cks = {}
    for name, (M, nck) in variants.items():
        ck = torch.empty(B, nck, HV, V, K, device="cuda") if nck else None
        t = ms(lambda: verify_call(x, B, T, M, ck, rec))
        out["verify_ms_per_layer"][name] = t / L
        out["state_writes"][name] = nck or 0
        cks[name] = ck
    # upstream-style write-all (no records)
    ck_all = torch.empty(B, T, HV, V, K, device="cuda")
    out["verify_ms_per_layer"]["upstream_writeall"] = ms(lambda: verify_call(x, B, T, 1, ck_all, rec, record=False)) / L
    out["state_writes"]["upstream_writeall"] = T
    # real records + S_T for recovery kernels
    verify_call(x, B, T, T, cks["D1_SK_w1"], rec)
    sT = cks["D1_SK_w1"][:, 0].contiguous()
    del ck_all
    torch.cuda.empty_cache()
    dst = torch.empty_like(x["S0"])
    ru, rk, ra = rec
    out["designs"] = {}
    if T != 9:
        out["note"] = "no measured acceptance mix for T != 9; per-step totals skipped"
        print(json.dumps(out), flush=True)
        return out
    for ds, dist in P_ACC.items():
        n = sample_n(B, dist, T)
        S_work = x["S0"].clone()
        t_ours_commit = ms(lambda: _fwd[grid(B)](x["S0"], dst, ru, rk, ra, n, T=T, HV=HV, K=K, V=V, BV=BV, num_warps=4))
        t_d1 = ms(lambda: _recover_hybrid[grid(B)](x["S0"], sT, dst, ru, rk, ra, n, T=T, HV=HV, K=K, V=V, BV=BV, num_warps=4))
        ck = cks[f"D2_m{sparse_m}"]
        t_d2 = ms(lambda: _recover_sparse[grid(B)](x["S0"], ck, dst, ru, rk, ra, n, T=T, HV=HV, K=K, V=V, BV=BV,
                                                   M=sparse_m, NCK=ck.shape[1], num_warps=4))
        o = torch.empty(B * T, HV, V, device="cuda")
        nr = tuple(torch.empty_like(r) for r in rec)
        t_c3b = ms(lambda: _fused_c3b[grid(B)](x["q"], x["k"], x["v"], x["a"], x["b"], x["A_log"], x["dt_bias"],
                                               S_work, o, ru, rk, ra, n, nr[0], nr[1], nr[2],
                                               T=T, H=H, HV=HV, K=K, V=V, BV=BV, num_warps=4))
        vm = out["verify_ms_per_layer"]
        d = {"ours": {"verify": vm["ours_w0"], "recover": t_ours_commit / L, "slots": 1},
             "C3b_fused": {"verify": t_c3b / L, "recover": 0.0, "slots": 1},
             "D1_hybrid": {"verify": vm["D1_SK_w1"], "recover": t_d1 / L, "slots": 2},
             f"D2_sparse_m{sparse_m}": {"verify": vm[f"D2_m{sparse_m}"], "recover": t_d2 / L, "slots": 1 + ck.shape[1]},
             "upstream_writeall": {"verify": vm["upstream_writeall"], "recover": 0.0, "slots": T}}
        for v in d.values():
            v["total_ms_per_layer"] = v["verify"] + v["recover"]
            v["total_ms_24_layers"] = 24 * v["total_ms_per_layer"]
        base = d["ours"]["total_ms_per_layer"]
        for v in d.values():
            v["vs_ours"] = v["total_ms_per_layer"] / base
        out["designs"][ds] = {"mean_n": float(n.float().mean()), "frac_full": float((n == T).float().mean()), **d}
    print(json.dumps(out), flush=True)
    return out


def part_d(R=256):
    """Production commit kernel (C-004..C-008, 24 layers) vs n, single-slot layout."""
    os.environ["GDN_RECORD_COMMIT"] = "1"
    os.environ["GDN_RC_SINGLE_SLOT"] = "1"
    sys.path.insert(0, "/opt/patches")
    import bench_commit as bc
    states, _, rec_ms = bc.setup(R)
    rows = []
    for n in range(1, 10):
        ns = torch.full((R,), n, device="cuda", dtype=torch.int32)
        t_loop = min(bc.time_commit(ns, False), bc.time_commit(ns, False))
        rows.append({"R": R, "n": n, "commit_loop_ms_24_layers": t_loop,
                     "TBps": 2 * 24 * R * STATE_B / t_loop / 1e9})
        print(json.dumps(rows[-1]), flush=True)
    out = {"rows": rows, "record_verify_ms_24_layers": rec_ms}
    del states
    torch.cuda.empty_cache()
    return out


def part_check(B=6, T=9):
    """Small correctness check of every timed kernel against upstream-style write-all states."""
    x = inputs(B, T, seed=3)
    rec = tuple(torch.empty(sh, device="cuda") for sh in ((B, T, HV, V), (B, T, HV, K), (B, T, HV)))
    ck_all = torch.empty(B, T, HV, V, K, device="cuda")
    verify_call(x, B, T, 1, ck_all, rec, record=True)          # ck_all[:, t] = S_{t+1}
    ru, rk, ra = rec
    sT = ck_all[:, T - 1].contiguous()
    ck3 = ck_all[:, 2::3].contiguous()                          # S3, S6, S9
    truth = lambda n: torch.stack([x["S0"][i] if int(n[i]) == 0 else ck_all[i, int(n[i]) - 1] for i in range(B)])  # noqa: E731
    n = torch.tensor([1, 2, 4, 5, 7, 8][:B], device="cuda", dtype=torch.int32)
    out = {}
    dst = torch.zeros_like(x["S0"])
    _fwd[grid(B)](x["S0"], dst, ru, rk, ra, n, T=T, HV=HV, K=K, V=V, BV=BV, num_warps=4)
    out["fwd_maxrel"] = ((dst - truth(n)).abs().max() / truth(n).abs().max()).item()
    _bwd[grid(B)](sT, dst, ru, rk, ra, n, T=T, HV=HV, K=K, V=V, BV=BV, num_warps=4)
    out["bwd_maxrel"] = ((dst - truth(n)).abs().max() / truth(n).abs().max()).item()
    dst.zero_()
    _recover_hybrid[grid(B)](x["S0"], sT, dst, ru, rk, ra, n, T=T, HV=HV, K=K, V=V, BV=BV, num_warps=4)
    out["hybrid_maxrel"] = ((dst - truth(n)).abs().max() / truth(n).abs().max()).item()
    dst.zero_()
    _recover_sparse[grid(B)](x["S0"], ck3, dst, ru, rk, ra, n, T=T, HV=HV, K=K, V=V, BV=BV, M=3, NCK=3, num_warps=4)
    out["sparse_maxrel"] = ((dst - truth(n)).abs().max() / truth(n).abs().max()).item()
    S = x["S0"].clone()
    o = torch.empty(B * T, HV, V, device="cuda")
    nr = tuple(torch.empty_like(r) for r in rec)
    _fused_c3b[grid(B)](x["q"], x["k"], x["v"], x["a"], x["b"], x["A_log"], x["dt_bias"], S, o,
                        ru, rk, ra, n, nr[0], nr[1], nr[2], T=T, H=H, HV=HV, K=K, V=V, BV=BV, num_warps=4)
    out["c3b_commit_maxrel"] = ((S - truth(n)).abs().max() / truth(n).abs().max()).item()
    out["alpha_range"] = [ra.min().item(), ra.max().item()]
    print("check", json.dumps(out), flush=True)
    bad = {k: v for k, v in out.items() if k.endswith("maxrel") and not v <= 1e-4}
    if bad:
        raise RuntimeError(f"bench_state_recovery: kernel check failed {bad}")
    return out


def part_check_large(R=256, L=2, T=9):
    """R-066 crash regression: write-all ck buffer > 2^31 elements; compare the last request's
    stored states with a small run on the same inputs."""
    B = R * L
    x = inputs(B, T)
    rec = tuple(torch.empty(sh, device="cuda") for sh in ((B, T, HV, V), (B, T, HV, K), (B, T, HV)))
    ck_all = torch.empty(B, T, HV, V, K, device="cuda")
    verify_call(x, B, T, 1, ck_all, rec, record=False)
    torch.cuda.synchronize()
    i = B - 1
    xs = {k: (v[i * T:(i + 1) * T] if k in ("q", "k", "v", "a", "b") else v) for k, v in x.items()}
    xs["S0"] = x["S0"][i:i + 1].contiguous()
    rs = tuple(torch.empty(sh, device="cuda") for sh in ((1, T, HV, V), (1, T, HV, K), (1, T, HV)))
    ck1 = torch.empty(1, T, HV, V, K, device="cuda")
    verify_call(xs, 1, T, 1, ck1, rs, record=False)
    err = ((ck_all[i] - ck1[0]).abs().max() / ck1.abs().max()).item()
    del ck_all
    torch.cuda.empty_cache()
    print("check_large", err, flush=True)
    if not err <= 1e-6:
        raise RuntimeError(f"bench_state_recovery: large-buffer check failed ({err})")
    return {"B": B, "elements": B * T * HV * V * K, "maxrel": err}


if __name__ == "__main__":
    res = {"gpu": torch.cuda.get_device_name(), "triton": triton.__version__, "torch": torch.__version__}
    res["check"] = part_check()
    res["check_large"] = part_check_large()
    res["A_replay_vs_n"] = part_a(256, 2) + part_a(64, 4)
    res["B_C_T9_R256"] = part_b_c(256, 2, 9)
    res["B_C_T9_R64"] = part_b_c(64, 4, 9)
    res["B_T16_R256"] = part_b_c(256, 2, 16)
    res["D_production_commit"] = part_d(256)
    print("=== JSON ===")
    print(json.dumps(res, indent=1))
