"""GDN (gated delta rule) speculative verification without per-token state writes.

Step A of D-012: a kernel-level prototype of the RecoverSSM idea for Qwen3.5's GDN layers.

Recurrence (per request, per value-head h; state S is [V, K] fp32, as in vLLM's layout):
    alpha_t = exp(-exp(A_log[h]) * softplus(a_t + dt_bias[h]))      scalar
    beta_t  = sigmoid(b_t)                                             scalar
    k_t, q_t = l2norm(k_t), l2norm(q_t) * K**-0.5                      (k/q shared by HV/H heads)
    S       = alpha_t * S
    u_t     = beta_t * (v_t - S @ k_t)                                 [V]
    S       = S + u_t k_t^T
    o_t     = S @ q_t                                                  [V]

Upstream (vLLM fused_gdn_decode_post_conv_mtp): verify T = 1+k tokens and *store S after
every token* so any accepted prefix can be resumed -> T full states written per request.

Here:
  verify_record : computes o_t, keeps S in registers, writes only (u_t, k_t, alpha_t) per token
                  (V + K + 1 floats instead of V*K) and leaves the checkpoint S_0 untouched.
  commit        : once n tokens are accepted, replays S_n = alpha_t S + u_t k_t^T for t < n
                  from S_0 in place. Same arithmetic as verify -> same state as upstream.
  verify_writeall : upstream-style baseline in the same code base (stores S after every token).
"""

import torch
import triton
import triton.language as tl


# ----------------------------------------------------------------------------- reference

def reference(q, k, v, a, b, A_log, dt_bias, S0, T):
    """Pure PyTorch, fp32. Shapes: q,k [B*T,H,K]; v [B*T,HV,V]; a,b [B*T,HV];
    S0 [B,HV,V,K]. Returns o [B*T,HV,V] and all states [B,T+1,HV,V,K] (index 0 = S0)."""
    BT, H, K = q.shape
    HV, V = v.shape[1], v.shape[2]
    B = BT // T
    g = HV // H
    q = q.float().view(B, T, H, K)
    k = k.float().view(B, T, H, K)
    v = v.float().view(B, T, HV, V)
    a = a.float().view(B, T, HV)
    b = b.float().view(B, T, HV)
    q = torch.nn.functional.normalize(q, dim=-1) * K ** -0.5
    k = torch.nn.functional.normalize(k, dim=-1)
    q = q.repeat_interleave(g, dim=2)
    k = k.repeat_interleave(g, dim=2)
    alpha = torch.exp(-torch.exp(A_log.float())[None, None] * torch.nn.functional.softplus(a + dt_bias.float()))
    beta = torch.sigmoid(b)
    S = S0.float().clone()
    states = [S.clone()]
    outs = []
    for t in range(T):
        S = alpha[:, t, :, None, None] * S
        pred = torch.einsum("bhvk,bhk->bhv", S, k[:, t])
        u = beta[:, t, :, None] * (v[:, t] - pred)
        S = S + u[..., None] * k[:, t, :, None, :]
        outs.append(torch.einsum("bhvk,bhk->bhv", S, q[:, t]))
        states.append(S.clone())
    o = torch.stack(outs, 1).reshape(BT, HV, V)
    return o, torch.stack(states, 1)


# ----------------------------------------------------------------------------- kernels

@triton.jit
def _gates(a_ptr, b_ptr, A_log_ptr, dt_bias_ptr, row, h, HV: tl.constexpr):
    a = tl.load(a_ptr + row * HV + h).to(tl.float32)
    bb = tl.load(b_ptr + row * HV + h).to(tl.float32)
    x = a + tl.load(dt_bias_ptr + h).to(tl.float32)
    softplus = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
    alpha = tl.exp(-tl.exp(tl.load(A_log_ptr + h).to(tl.float32)) * softplus)
    beta = tl.sigmoid(bb)
    return alpha, beta


@triton.jit
def _load_qk(q_ptr, k_ptr, row, hk, offs_k, H: tl.constexpr, K: tl.constexpr):
    q = tl.load(q_ptr + (row * H + hk) * K + offs_k).to(tl.float32)
    k = tl.load(k_ptr + (row * H + hk) * K + offs_k).to(tl.float32)
    q = q / tl.sqrt(tl.sum(q * q) + 1e-6) * (1.0 / tl.sqrt(K * 1.0))
    k = k / tl.sqrt(tl.sum(k * k) + 1e-6)
    return q, k


@triton.jit
def _verify_kernel(q_ptr, k_ptr, v_ptr, a_ptr, b_ptr, A_log_ptr, dt_bias_ptr,
                   S0_ptr, o_ptr,
                   states_ptr,                     # WRITE_ALL: [B, T, HV, V, K]
                   rec_u_ptr, rec_k_ptr, rec_alpha_ptr,  # RECORD: [B,T,HV,V], [B,T,HV,K], [B,T,HV]
                   T: tl.constexpr, H: tl.constexpr, HV: tl.constexpr,
                   K: tl.constexpr, V: tl.constexpr, BV: tl.constexpr,
                   WRITE_ALL: tl.constexpr):
    bi = tl.program_id(0)
    h = tl.program_id(1)
    vt = tl.program_id(2)
    hk = h // (HV // H)
    offs_k = tl.arange(0, K)
    offs_v = vt * BV + tl.arange(0, BV)
    s_off = ((bi * HV + h) * V + offs_v[:, None]) * K + offs_k[None, :]
    S = tl.load(S0_ptr + s_off)                                  # [BV, K] fp32, read once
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
        if WRITE_ALL:
            tl.store(states_ptr + (((bi * T + t) * HV + h) * V + offs_v[:, None]) * K + offs_k[None, :], S)
        else:
            rec = (bi * T + t) * HV + h
            tl.store(rec_u_ptr + rec * V + offs_v, u)
            if vt == 0:
                tl.store(rec_k_ptr + rec * K + offs_k, k)
                tl.store(rec_alpha_ptr + rec, alpha)


@triton.jit
def _commit_kernel(S_ptr, rec_u_ptr, rec_k_ptr, rec_alpha_ptr, n_acc_ptr,
                   T: tl.constexpr, HV: tl.constexpr, K: tl.constexpr, V: tl.constexpr, BV: tl.constexpr):
    bi = tl.program_id(0)
    h = tl.program_id(1)
    vt = tl.program_id(2)
    n = tl.load(n_acc_ptr + bi)
    offs_k = tl.arange(0, K)
    offs_v = vt * BV + tl.arange(0, BV)
    s_off = ((bi * HV + h) * V + offs_v[:, None]) * K + offs_k[None, :]
    S = tl.load(S_ptr + s_off)
    for t in range(0, n):
        rec = (bi * T + t) * HV + h
        alpha = tl.load(rec_alpha_ptr + rec)
        u = tl.load(rec_u_ptr + rec * V + offs_v)
        k = tl.load(rec_k_ptr + rec * K + offs_k)
        S = S * alpha + u[:, None] * k[None, :]
    tl.store(S_ptr + s_off, S)


# ----------------------------------------------------------------------------- wrappers

def _grid(B, HV, V, BV):
    return (B, HV, V // BV)


def verify_writeall(q, k, v, a, b, A_log, dt_bias, S0, T, BV=32, num_warps=4):
    BT, H, K = q.shape
    HV, V = v.shape[1:]
    B = BT // T
    o = torch.empty(BT, HV, V, device=q.device, dtype=torch.float32)
    states = torch.empty(B, T, HV, V, K, device=q.device, dtype=torch.float32)
    _verify_kernel[_grid(B, HV, V, BV)](q, k, v, a, b, A_log, dt_bias, S0, o, states, o, o, o,
                                       T=T, H=H, HV=HV, K=K, V=V, BV=BV, WRITE_ALL=True, num_warps=num_warps)
    return o, states


def verify_record(q, k, v, a, b, A_log, dt_bias, S0, T, BV=32, num_warps=4):
    BT, H, K = q.shape
    HV, V = v.shape[1:]
    B = BT // T
    o = torch.empty(BT, HV, V, device=q.device, dtype=torch.float32)
    rec_u = torch.empty(B, T, HV, V, device=q.device, dtype=torch.float32)
    rec_k = torch.empty(B, T, HV, K, device=q.device, dtype=torch.float32)
    rec_alpha = torch.empty(B, T, HV, device=q.device, dtype=torch.float32)
    _verify_kernel[_grid(B, HV, V, BV)](q, k, v, a, b, A_log, dt_bias, S0, o, o, rec_u, rec_k, rec_alpha,
                                       T=T, H=H, HV=HV, K=K, V=V, BV=BV, WRITE_ALL=False, num_warps=num_warps)
    return o, (rec_u, rec_k, rec_alpha)


def commit(S, records, n_accepted, T, BV=32, num_warps=4):
    """In place: S[b] <- state after n_accepted[b] of the verified tokens."""
    rec_u, rec_k, rec_alpha = records
    B, HV, V, K = S.shape
    _commit_kernel[_grid(B, HV, V, BV)](S, rec_u, rec_k, rec_alpha, n_accepted,
                                       T=T, HV=HV, K=K, V=V, BV=BV, num_warps=num_warps)
    return S


# ----------------------------------------------------------------------------- test + bench

def make_inputs(B, T, H=16, HV=32, K=128, V=128, device="cuda", seed=0):
    g = torch.Generator(device=device).manual_seed(seed)
    r = lambda *s, dt=torch.bfloat16: torch.randn(*s, generator=g, device=device).to(dt)  # noqa: E731
    return dict(q=r(B * T, H, K), k=r(B * T, H, K), v=r(B * T, HV, V), a=r(B * T, HV), b=r(B * T, HV),
                A_log=torch.randn(HV, generator=g, device=device) * 0.5,
                dt_bias=torch.randn(HV, generator=g, device=device) * 0.5,
                S0=torch.randn(B, HV, V, K, generator=g, device=device) * 0.1)


def check_correctness(B=4, T=9):
    x = make_inputs(B, T)
    o_ref, st_ref = reference(**x, T=T)
    o_w, st_w = verify_writeall(**x, T=T)
    o_r, rec = verify_record(**x, T=T)
    out = {"B": B, "T": T,
           "o_writeall_maxerr": (o_w - o_ref).abs().max().item(),
           "o_record_maxerr": (o_r - o_ref).abs().max().item(),
           "o_record_vs_writeall_bitwise": bool(torch.equal(o_r, o_w)),
           "states_writeall_maxerr": (st_w - st_ref[:, 1:]).abs().max().item()}
    commit_err, commit_vs_writeall = [], []
    for n in range(T + 1):                       # every possible accepted prefix length
        S = x["S0"].clone()
        commit(S, rec, torch.full((B,), n, device=S.device, dtype=torch.int32), T=T)
        commit_err.append((S - st_ref[:, n]).abs().max().item())
        if n > 0:
            commit_vs_writeall.append(bool(torch.equal(S, st_w[:, n - 1])))
    out["commit_maxerr_by_n"] = commit_err
    out["commit_bitwise_equal_writeall_by_n"] = commit_vs_writeall
    # mixed n across the batch
    n_mix = torch.randint(0, T + 1, (B,), device="cuda", dtype=torch.int32)
    S = x["S0"].clone()
    commit(S, rec, n_mix, T=T)
    out["commit_mixed_n_maxerr"] = max((S[i] - st_ref[i, int(n_mix[i])]).abs().max().item() for i in range(B))
    return out


def bench(Bs=(1, 8, 32, 64, 128), T=9, n_accept=6):
    from triton.testing import do_bench
    rows = []
    for B in Bs:
        x = make_inputs(B, T)
        S = x["S0"].clone()
        n = torch.full((B,), n_accept, device="cuda", dtype=torch.int32)
        t_w = do_bench(lambda: verify_writeall(**x, T=T), warmup=25, rep=200)
        t_v = do_bench(lambda: verify_record(**x, T=T), warmup=25, rep=200)
        _, rec = verify_record(**x, T=T)
        t_c = do_bench(lambda: commit(S, rec, n, T=T), warmup=25, rep=200)
        HV, V, K = 32, 128, 128
        state_mib = B * HV * V * K * 4 / 2**20
        rows.append({"B": B, "T": T,
                     "writeall_us": t_w * 1e3, "record_us": t_v * 1e3, "commit_us": t_c * 1e3,
                     "ours_total_us": (t_v + t_c) * 1e3, "speedup": t_w / (t_v + t_c),
                     "state_bytes_written_MiB": {"writeall": T * state_mib, "ours": state_mib},
                     "per_request_state_slots": {"writeall": T + 1, "ours": 1}})
    return rows


if __name__ == "__main__":
    import json
    print(json.dumps(check_correctness(), indent=1))
    print(json.dumps(bench(), indent=1))
