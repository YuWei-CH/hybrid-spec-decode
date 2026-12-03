"""C-009 prototype: the GDN record kernel as ONE chunk of the chunked (WY/UT) gated delta rule.

The fused-path record kernel (C-004/C-006) walks the T = 1+k verified tokens sequentially; every
token needs two full-tile reductions (S k and S q) across warps, so the kernel is latency-bound at
~0.54 TB/s (R-034, 16% of HBM). Here the T tokens of a request are processed as one chunk:

    g_t = prod_{i<=t} d_i                          (cumulative decay)
    B_t = beta_t * (v_t - g_t * S0 k_t)
    A[t,i] = beta_t * (g_t / g_i) * (k_i . k_t)    for i < t   (strictly lower triangular)
    (I + A) U = B   ->  U = (I - A)(I + A^2)(I + A^4)(I + A^8) B      (A nilpotent, T <= 16)
    o_t = g_t * S0 q_t + sum_{i<=t} (g_t / g_i) (k_i . q_t) u_t

so S0 is read once and everything is a handful of small matmuls (fp32, input_precision="ieee").
The records (u_t, k_hat_t, d_t) and the gated-RMSNorm partial sums are written exactly like the
sequential kernel, so the existing commit kernel and upstream's norm epilogue are reused unchanged.
NOT bitwise equal to upstream (different fp32 summation order); see bench_record_chunk.py.
"""
import triton
import triton.language as tl


@triton.jit
def record_chunk_kernel(mixed, b, a, A_log, dt_bias, state, state_indices, cu_seqlens,
                        num_accepted_tokens, out, sum_sq,
                        rec_u, rec_k, rec_decay, src_slot, dst_slots, valid, req_row, count, n_req,
                        stride_row, stride_b_row, stride_a_row, stride_state_slot,
                        stride_indices_row, num_indices_per_row, scale,
                        T: tl.constexpr, TP: tl.constexpr, H: tl.constexpr, HV: tl.constexpr,
                        K: tl.constexpr, V: tl.constexpr, BV: tl.constexpr,
                        SINGLE_SLOT: tl.constexpr, BIG_PREC: tl.constexpr, SMALL_PREC: tl.constexpr):
    i_v, i_n, i_hv = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    NV: tl.constexpr = V // BV
    i_h = i_hv // (HV // H)
    lead = (i_v == 0) & (i_hv == 0)
    if (i_n == 0) & lead:
        tl.store(valid, 1)
        tl.store(count, n_req)
    if lead:
        tl.store(req_row + i_n, i_n)
    bos = tl.load(cu_seqlens + i_n).to(tl.int64)
    num_tokens = tl.load(cu_seqlens + i_n + 1).to(tl.int64) - bos
    if num_tokens <= 0:
        if lead:
            tl.store(src_slot + i_n, -1)
        return
    o_t = tl.arange(0, TP)
    m_t = o_t < num_tokens
    o_k = tl.arange(0, K)
    o_v = i_v * BV + tl.arange(0, BV)
    rows = bos + o_t
    if SINGLE_SLOT:
        src = tl.load(state_indices + i_n * stride_indices_row).to(tl.int64)
    else:
        accepted = tl.load(num_accepted_tokens + i_n).to(tl.int64)
        has_src = (accepted > 0) & (accepted <= num_indices_per_row)
        src = tl.load(state_indices + i_n * stride_indices_row + accepted - 1,
                      mask=has_src, other=0).to(tl.int64)
    if lead:
        tl.store(src_slot + i_n, src)
    p_out = out + (rows[:, None] * HV + i_hv) * V + o_v[None, :]
    p_ss = sum_sq + (rows * HV + i_hv) * NV + i_v
    if src <= 0:
        tl.store(p_out, tl.zeros([TP, BV], dtype=out.dtype.element_ty), mask=m_t[:, None])
        tl.store(p_ss, tl.zeros([TP], dtype=tl.float32), mask=m_t)
        return
    # ---- per-token inputs ----
    q = tl.load(mixed + rows[:, None] * stride_row + i_h * K + o_k[None, :],
                mask=m_t[:, None], other=0.0).to(tl.float32)
    k = tl.load(mixed + rows[:, None] * stride_row + H * K + i_h * K + o_k[None, :],
                mask=m_t[:, None], other=0.0).to(tl.float32)
    v = tl.load(mixed + rows[:, None] * stride_row + 2 * H * K + i_hv * V + o_v[None, :],
                mask=m_t[:, None], other=0.0).to(tl.float32)
    neg_A = -tl.exp(tl.load(A_log + i_hv).to(tl.float32))
    x = tl.load(a + rows * stride_a_row + i_hv, mask=m_t, other=0.0).to(tl.float32) \
        + tl.load(dt_bias + i_hv).to(tl.float32)
    decay = tl.exp(neg_A * tl.where(x <= 20.0, tl.log(1 + tl.exp(x)), x))
    decay = tl.where(m_t, decay, 1.0)
    beta = tl.sigmoid(tl.load(b + rows * stride_b_row + i_hv, mask=m_t, other=0.0).to(tl.float32))
    beta = tl.where(m_t, beta, 0.0)
    q = q * tl.rsqrt(tl.sum(q * q, 1) + 1e-6)[:, None] * scale
    k = k * tl.rsqrt(tl.sum(k * k, 1) + 1e-6)[:, None]
    lg = tl.cumsum(tl.log(decay), 0)                 # log g_t
    g = tl.exp(lg)
    # ---- state: read once ----
    s0 = tl.load(state + src * stride_state_slot + i_hv * V * K + o_v[:, None] * K + o_k[None, :])
    s0 = s0.to(tl.float32)                                         # [BV, K]
    s0t = tl.trans(s0)                                             # [K, BV]
    sk = tl.dot(k, s0t, input_precision=BIG_PREC)                    # [TP, BV]  rows: S0 k_t
    sq = tl.dot(q, s0t, input_precision=BIG_PREC)                    # [TP, BV]  rows: S0 q_t
    kt = tl.trans(k)
    kk = tl.dot(k, kt, input_precision=SMALL_PREC)                     # [TP, TP]  k_t . k_i
    qk = tl.dot(q, kt, input_precision=SMALL_PREC)                     # [TP, TP]  q_t . k_i
    ratio = tl.exp(lg[:, None] - lg[None, :])                      # g_t / g_i
    lower = o_t[:, None] > o_t[None, :]
    A = tl.where(lower, beta[:, None] * ratio * kk, 0.0)
    rhs = beta[:, None] * (v - g[:, None] * sk)                    # [TP, BV]
    # (I + A)^-1 = (I - A)(I + A^2)(I + A^4)(I + A^8) for nilpotent A (TP <= 16)
    eye = tl.where(o_t[:, None] == o_t[None, :], 1.0, 0.0)
    A2 = tl.dot(A, A, input_precision=SMALL_PREC)
    A4 = tl.dot(A2, A2, input_precision=SMALL_PREC)
    A8 = tl.dot(A4, A4, input_precision=SMALL_PREC)
    M = tl.dot(eye - A, eye + A2, input_precision=SMALL_PREC)
    M = tl.dot(M, eye + A4, input_precision=SMALL_PREC)
    M = tl.dot(M, eye + A8, input_precision=SMALL_PREC)
    u = tl.dot(M, rhs, input_precision=SMALL_PREC)                     # [TP, BV]  records u_t
    att = tl.where(o_t[:, None] >= o_t[None, :], ratio * qk, 0.0)
    o = g[:, None] * sq + tl.dot(att, u, input_precision=SMALL_PREC)   # [TP, BV]
    o_lp = o.to(out.dtype.element_ty)
    tl.store(p_out, o_lp, mask=m_t[:, None])
    o_f = o_lp.to(tl.float32)
    tl.store(p_ss, tl.sum(o_f * o_f, 1), mask=m_t)
    # ---- records, same layout as the sequential kernel ----
    rec = (i_n * T + o_t) * HV + i_hv
    tl.store(rec_u + rec[:, None] * V + o_v[None, :], u, mask=m_t[:, None])
    if i_v == 0:
        tl.store(rec_k + rec[:, None] * K + o_k[None, :], k, mask=m_t[:, None])
        tl.store(rec_decay + rec, decay, mask=m_t)
    if lead:
        if SINGLE_SLOT:
            dst = tl.zeros([TP], dtype=tl.int64) + src
        else:
            dst = tl.load(state_indices + i_n * stride_indices_row + o_t, mask=m_t, other=0).to(tl.int64)
        tl.store(dst_slots + i_n * T + o_t, dst, mask=m_t)


def record_verify_chunk(rc, mixed_qkv, a, b, A_log, dt_bias, state_indices, cu_seqlens,
                        num_accepted_tokens, state, output_gate, norm_weight, out, scale, norm_eps,
                        output_gate_activation, BV=32, num_warps=4, num_stages=1,
                        big_prec="ieee", small_prec="ieee"):
    """Drop-in for rc.record_verify (fused path), using rc's record buffers."""
    import torch
    from vllm.third_party.flash_linear_attention.ops import fused_gdn_decode_post_conv_mtp as up
    HV, V = out.shape[-2:]
    K = state.shape[-1]
    H = (mixed_qkv.shape[-1] - HV * V) // (2 * K)
    R = cu_seqlens.numel() - 1
    T = state_indices.shape[1]
    TP = max(16, triton.next_power_of_2(T))
    assert TP <= 16, "nilpotent product formula covers T <= 16"
    buf = rc._buffers(state, T, HV, K, V)
    sum_sq = torch.empty((out.shape[0], HV, V // BV), dtype=torch.float32, device=out.device)
    record_chunk_kernel[(V // BV, R, HV)](
        mixed_qkv, b, a, A_log, dt_bias, state, state_indices, cu_seqlens, num_accepted_tokens,
        out, sum_sq, buf["rec_u"], buf["rec_k"], buf["rec_decay"], buf["src_slot"],
        buf["dst_slots"], buf["valid"], buf["req_row"], buf["count"], R,
        mixed_qkv.stride(0), b.stride(0), a.stride(0), state.stride(0), state_indices.stride(0),
        state_indices.shape[1], scale, T=T, TP=TP, H=H, HV=HV, K=K, V=V, BV=BV,
        SINGLE_SLOT=rc._SINGLE_SLOT, BIG_PREC=big_prec, SMALL_PREC=small_prec,
        num_warps=num_warps, num_stages=num_stages)
    up._gdn_mtp_gated_rmsnorm_kernel[(R, HV, T)](
        out, sum_sq, output_gate, norm_weight, cu_seqlens, output_gate.stride(0), norm_eps,
        HV=HV, V=V, NV=V // BV, SIGMOID_GATE=output_gate_activation == "sigmoid", num_warps=2)
    return out
