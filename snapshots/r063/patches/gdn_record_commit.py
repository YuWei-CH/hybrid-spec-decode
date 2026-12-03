"""C-004 (D-012 step B): record/commit GDN speculative verification inside vLLM.

Upstream (fused_gdn_decode_post_conv_mtp, Triton port in
vllm/third_party/flash_linear_attention/ops/fused_gdn_decode_post_conv_mtp.py):
  start from state[state_indices[n, accepted-1]], and after every verified token t store the
  full state into state[state_indices[n, t]]. The next step reads slot (num_sampled - 1).

Here (enabled by GDN_RECORD_COMMIT=1):
  * record kernel: the upstream Triton update kernel with the per-token state store replaced
    by tiny per-token records (u_t = beta*(v - S k), k_hat_t, decay_t), plus the source slot
    and this step's destination slots, all in persistent per-layer buffers (CUDA-graph safe).
    The gated-RMSNorm epilogue is upstream's, unchanged.
  * commit kernel (eager, after rejection sampling, hooked on
    MambaHybridModelState.postprocess_state, before the align-mode boundary copy): S = state[src]; replay t < num_sampled with the
    same expressions as upstream; store only into state[dst_slots[n, num_sampled-1]] -- the
    one slot the next step reads.
  * A GPU-side flag per layer says "this step used the record path"; steps that took the
    non-fused (mixed prefill) path leave it 0 and the commit kernel returns immediately.

GDN_FORCE_TRITON=1 instead forces upstream's Triton port (for an apples-to-apples baseline
against the default CUDA kernel).
"""

import importlib.abc
import importlib.util
import json
import os
import sys

_ENABLED = os.environ.get("GDN_RECORD_COMMIT") == "1"
_FORCE_TRITON = os.environ.get("GDN_FORCE_TRITON") == "1"
_MAX_REQS = int(os.environ.get("GDN_RC_MAX_REQS", "256"))
_LAYERS = {}     # (layer prefix, state.data_ptr()) -> dict of buffers
_CURRENT_LAYER = [None]  # set by the wrapped layer method right before the kernel call
# NB (R-013c): keying by state.data_ptr() alone is WRONG -- vLLM's hybrid KV cache hands several
# GDN layers views with the same data_ptr, so all 24 layers collapsed onto one record buffer
# and only one layer was ever committed (GSM8K 23%).
_FLAGS = None    # int32[64]: flag[layer] = 1 iff this step's forward used the record path
_STATS = {"commit_calls": 0}
_COMMIT_FMA = os.environ.get("GDN_RC_COMMIT_FMA", "1") == "1"
# C-005 (D-012 step C1): one GDN state slot per request instead of 1+k. Only valid with
# prefix caching off (mamba_cache_mode "none"); requires GDN_RECORD_COMMIT=1.
_SINGLE_SLOT = _ENABLED and os.environ.get("GDN_RC_SINGLE_SLOT") == "1"
# C-007 (D-012 step C2): explicit opt-in for single-slot in mamba "align" mode (prefix caching on)
_SINGLE_SLOT_ALIGN = _SINGLE_SLOT and os.environ.get("GDN_RC_SINGLE_SLOT_ALIGN") == "1"
_NO_BOUNDARY = os.environ.get("GDN_RC_NO_BOUNDARY") == "1"   # R-022d diagnosis only
_STATS["mixed_calls"] = 0
_STATS["buffers_per_layer"] = {}   # C-018: how many state views each layer was recorded through
# C3a (R-019): record-kernel tile overrides for the fused path (0 = upstream heuristic / 4 warps)
_REC_BV = int(os.environ.get("GDN_RC_BV", "0"))
_REC_WARPS = int(os.environ.get("GDN_RC_WARPS", "0"))
_REC_TILE = os.environ.get("GDN_RC_TILE", "bitwise")
# C-008 (D-018 a): one commit launch for all GDN layers (0 = the C-004..C-007 per-layer loop)
_COMMIT_BATCHED = os.environ.get("GDN_RC_COMMIT_BATCHED", "1") == "1"
# C-008b (R-034): the single launch wins while launch-bound (R=1: 8x, R=8: 1.5x) but loses 14-19%
# at R>=64 (2.2 vs 2.6 TB/s: 11 dependent table loads per program). Batch only below this R.
_COMMIT_BATCH_MAX_R = int(os.environ.get("GDN_RC_COMMIT_BATCH_MAX_R", "32"))
_TABLE = [None]   # (key, device int64 table [L, 11], uniform (T, HV, K, V), state triton dtype)


def _log(rec):
    print(f"[gdn_rc] {json.dumps(rec)}", file=sys.stderr, flush=True)
    path = os.environ.get("AV_TRACE_PATH") or os.environ.get("GDN_RC_LOG")
    if path:
        rec["pid"] = os.getpid()
        with open(path, "a") as f:
            f.write(json.dumps(rec) + "\n")


# --------------------------------------------------------------------------- kernels

def _build_kernels():
    import triton
    import triton.language as tl

    @triton.jit
    def record_kernel(q, k, v, b, a, A_log, dt_bias, state, state_indices, cu_seqlens,
                      num_accepted_tokens, out, sum_sq,
                      rec_u, rec_k, rec_decay, src_slot, dst_slots, valid,
                      row_map, req_row, count, n_req,
                      stride_q_row, stride_k_row, stride_v_row, stride_b_row, stride_a_row,
                      stride_state_slot, stride_indices_row, num_indices_per_row, scale,
                      T: tl.constexpr, H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr,
                      V: tl.constexpr, BV: tl.constexpr, WRITE_SUMSQ: tl.constexpr,
                      SINGLE_SLOT: tl.constexpr, HAS_ROW_MAP: tl.constexpr):
        # One kernel for both upstream spec-verify paths:
        #  * fused pure-decode path (fused_gdn_decode_post_conv_mtp): q/k/v are column views of
        #    the packed post-conv mixed_qkv, WRITE_SUMSQ=1 feeds upstream's gated-RMSNorm kernel;
        #  * mixed path (fused_sigmoid_gating_delta_rule_update with spec indices): separate
        #    contiguous q/k/v, raw output, WRITE_SUMSQ=0.
        # SINGLE_SLOT (C-005): each request owns ONE state slot (column 0 of state_indices);
        # read it regardless of num_accepted and let commit overwrite it in place.
        i_v, i_n, i_hv = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        NV: tl.constexpr = V // BV
        i_h = i_hv // (HV // H)
        lead = (i_v == 0) & (i_hv == 0)
        if (i_n == 0) & lead:
            tl.store(valid, 1)
            tl.store(count, n_req)       # R-016 fix: commit must ignore rows >= n_req (stale)
        if lead:
            # R-016 fix: record row i_n = i_n-th spec request; commit needs its BATCH row to
            # look up num_sampled (differs in mixed batches).
            if HAS_ROW_MAP:
                tl.store(req_row + i_n, tl.load(row_map + i_n).to(tl.int64))
            else:
                tl.store(req_row + i_n, i_n)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        num_tokens = tl.load(cu_seqlens + i_n + 1).to(tl.int64) - bos
        if num_tokens <= 0:
            if lead:
                tl.store(src_slot + i_n, -1)
            return
        o_k = tl.arange(0, K)
        o_v = i_v * BV + tl.arange(0, BV)
        p_out = out + (bos * HV + i_hv) * V + o_v
        p_sum_sq = sum_sq + (bos * HV + i_hv) * NV + i_v
        if SINGLE_SLOT:
            src = tl.load(state_indices + i_n * stride_indices_row).to(tl.int64)
        else:
            accepted = tl.load(num_accepted_tokens + i_n).to(tl.int64)
            p_src = state_indices + i_n * stride_indices_row + accepted - 1
            has_src = (accepted > 0) & (accepted <= num_indices_per_row)
            src = tl.load(p_src, mask=has_src, other=0).to(tl.int64)
        if lead:
            tl.store(src_slot + i_n, src)
        if src <= 0:
            for t in range(num_tokens):
                tl.store(p_out + t * HV * V, tl.zeros([BV], dtype=out.dtype.element_ty))
                if WRITE_SUMSQ:
                    tl.store(p_sum_sq + t * HV * NV, 0.0)
            return
        p_state = i_hv * V * K + o_v[:, None] * K + o_k[None, :]
        b_h = tl.load(state + src * stride_state_slot + p_state).to(tl.float32)
        neg_A = -tl.exp(tl.load(A_log + i_hv).to(tl.float32))
        bias = tl.load(dt_bias + i_hv).to(tl.float32)
        for t in range(num_tokens):
            row = bos + t
            b_q = tl.load(q + row * stride_q_row + i_h * K + o_k).to(tl.float32)
            b_k = tl.load(k + row * stride_k_row + i_h * K + o_k).to(tl.float32)
            b_v = tl.load(v + row * stride_v_row + i_hv * V + o_v).to(tl.float32)
            x = tl.load(a + row * stride_a_row + i_hv).to(tl.float32) + bias
            decay = tl.exp(neg_A * tl.where(x <= 20.0, tl.log(1 + tl.exp(x)), x))
            beta = tl.sigmoid(tl.load(b + row * stride_b_row + i_hv).to(tl.float32))
            b_q = b_q * tl.rsqrt(tl.sum(b_q * b_q) + 1e-6) * scale
            b_k = b_k * tl.rsqrt(tl.sum(b_k * b_k) + 1e-6)
            b_h *= decay
            b_v = (b_v - tl.sum(b_h * b_k[None, :], 1)) * beta
            b_h += b_v[:, None] * b_k[None, :]
            b_o = tl.sum(b_h * b_q[None, :], 1).to(out.dtype.element_ty)
            tl.store(p_out + t * HV * V, b_o)
            if WRITE_SUMSQ:
                b_o = b_o.to(tl.float32)
                tl.store(p_sum_sq + t * HV * NV, tl.sum(b_o * b_o))
            # --- the only change vs upstream: records instead of a full-state store ---
            rec = (i_n * T + t) * HV + i_hv
            tl.store(rec_u + rec * V + o_v, b_v)
            if i_v == 0:
                tl.store(rec_k + rec * K + o_k, b_k)
                tl.store(rec_decay + rec, decay)
            if lead:
                if SINGLE_SLOT:
                    dst = src
                else:
                    dst = tl.load(state_indices + i_n * stride_indices_row + t).to(tl.int64)
                tl.store(dst_slots + i_n * T + t, dst)

    @triton.jit
    def commit_kernel(state, rec_u, rec_k, rec_decay, src_slot, dst_slots, valid, num_sampled,
                      req_row, count, num_computed, idx_mapping, block_size,
                      bt_ptrs, bt_stride, bt_group, stride_state_slot, T: tl.constexpr, HV: tl.constexpr, K: tl.constexpr,
                      V: tl.constexpr, BV: tl.constexpr, USE_FMA: tl.constexpr,
                      ALIGN_BOUNDARY: tl.constexpr, SINGLE_ALIGN: tl.constexpr):
        i_v, i_n, i_hv = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        if tl.load(valid) == 0:
            return
        if i_n >= tl.load(count):
            return
        src = tl.load(src_slot + i_n)
        row = tl.load(req_row + i_n)
        n = tl.load(num_sampled + row).to(tl.int64)
        if (src <= 0) | (n <= 0) | (n > T):
            return
        dst = tl.load(dst_slots + i_n * T + n - 1)
        if dst <= 0:
            return
        o_k = tl.arange(0, K)
        o_v = i_v * BV + tl.arange(0, BV)
        p_state = i_hv * V * K + o_v[:, None] * K + o_k[None, :]
        b_h = tl.load(state + src * stride_state_slot + p_state).to(tl.float32)
        # R-021d/e (align mode): upstream's postprocess copies window column `bias` -- the state
        # exactly at a crossed block boundary -- into the prefix-cache checkpoint block. When
        # the boundary falls INSIDE the accepted run (bias < n-1) that column must be
        # materialised too, not only the final one.
        if ALIGN_BOUNDARY:
            req = tl.load(idx_mapping + row).to(tl.int64)
            new_computed = tl.load(num_computed + req).to(tl.int64)
            running = new_computed - n + 1
            aligned = (new_computed // block_size) * block_size
            bias = tl.where(aligned >= running, aligned - running, -1)
            if SINGLE_ALIGN:
                # C-007: one slot per request -> no window column to park the boundary state in;
                # write it straight into the checkpoint block bt[req, aligned/bs - 1] (upstream's
                # temporal boundary copy is disabled via SKIP_TEMPORAL_STATE_COPY).
                bt = tl.load(bt_ptrs + bt_group).to(tl.pointer_type(tl.int32))
                ck = tl.load(bt + req * bt_stride + tl.maximum(aligned // block_size - 1, 0)).to(tl.int64)
                bdst_single = tl.where((bias >= 0) & (ck > 0) & (ck != dst), ck, -1)
            else:
                bdst_single = -1
        else:
            bias = -1
            bdst_single = -1
        for t in range(n):
            rec = (i_n * T + t) * HV + i_hv
            decay = tl.load(rec_decay + rec)
            b_v = tl.load(rec_u + rec * V + o_v)
            b_k = tl.load(rec_k + rec * K + o_k)
            if USE_FMA:
                # upstream materialises b_h*decay (it feeds the S k reduction), then the
                # rank-1 add can contract to fma(b_v, b_k, b_h*decay): mirror that explicitly.
                b_h = tl.fma(b_v[:, None], b_k[None, :], b_h * decay)
            else:
                b_h *= decay
                b_h += b_v[:, None] * b_k[None, :]
            if SINGLE_ALIGN:
                if (t == bias) & (bdst_single > 0):
                    tl.store(state + bdst_single * stride_state_slot + p_state, b_h.to(state.dtype.element_ty))
            else:
                if (t == bias) & (t < n - 1):
                    bdst = tl.load(dst_slots + i_n * T + t)
                    if bdst > 0:
                        tl.store(state + bdst * stride_state_slot + p_state, b_h.to(state.dtype.element_ty))
        tl.store(state + dst * stride_state_slot + p_state, b_h.to(state.dtype.element_ty))

    @triton.jit
    def commit_multi_kernel(table, num_sampled, num_computed, idx_mapping, block_size, bt_ptrs, bt_stride,
                            T: tl.constexpr, HV: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
                            BV: tl.constexpr, NF: tl.constexpr, STATE_DT: tl.constexpr,
                            USE_FMA: tl.constexpr, ALIGN_BOUNDARY: tl.constexpr, SINGLE_ALIGN: tl.constexpr):
        # C-008 (D-018 a): commit_kernel for ALL GDN layers in ONE launch. program_id(2) =
        # layer * HV + head; each layer's buffers come from a device table of raw addresses
        # (row = [state, rec_u, rec_k, rec_decay, src_slot, dst_slots, valid, req_row, count,
        # stride_state_slot, group]). The math below is commit_kernel's, line for line.
        i_v, i_n, i_lh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        i_l = i_lh // HV
        i_hv = i_lh % HV
        row_p = table + i_l * NF
        valid = tl.load(row_p + 6).to(tl.pointer_type(tl.int32))
        if tl.load(valid) == 0:
            return
        count = tl.load(row_p + 8).to(tl.pointer_type(tl.int32))
        if i_n >= tl.load(count):
            return
        state = tl.load(row_p + 0).to(tl.pointer_type(STATE_DT))
        rec_u = tl.load(row_p + 1).to(tl.pointer_type(tl.float32))
        rec_k = tl.load(row_p + 2).to(tl.pointer_type(tl.float32))
        rec_decay = tl.load(row_p + 3).to(tl.pointer_type(tl.float32))
        src_slot = tl.load(row_p + 4).to(tl.pointer_type(tl.int64))
        dst_slots = tl.load(row_p + 5).to(tl.pointer_type(tl.int64))
        req_row = tl.load(row_p + 7).to(tl.pointer_type(tl.int64))
        stride_state_slot = tl.load(row_p + 9)
        bt_group = tl.load(row_p + 10)
        src = tl.load(src_slot + i_n)
        row = tl.load(req_row + i_n)
        n = tl.load(num_sampled + row).to(tl.int64)
        if (src <= 0) | (n <= 0) | (n > T):
            return
        dst = tl.load(dst_slots + i_n * T + n - 1)
        if dst <= 0:
            return
        o_k = tl.arange(0, K)
        o_v = i_v * BV + tl.arange(0, BV)
        p_state = i_hv * V * K + o_v[:, None] * K + o_k[None, :]
        b_h = tl.load(state + src * stride_state_slot + p_state).to(tl.float32)
        if ALIGN_BOUNDARY:
            req = tl.load(idx_mapping + row).to(tl.int64)
            new_computed = tl.load(num_computed + req).to(tl.int64)
            running = new_computed - n + 1
            aligned = (new_computed // block_size) * block_size
            bias = tl.where(aligned >= running, aligned - running, -1)
            if SINGLE_ALIGN:
                bt = tl.load(bt_ptrs + bt_group).to(tl.pointer_type(tl.int32))
                ck = tl.load(bt + req * bt_stride + tl.maximum(aligned // block_size - 1, 0)).to(tl.int64)
                bdst_single = tl.where((bias >= 0) & (ck > 0) & (ck != dst), ck, -1)
            else:
                bdst_single = -1
        else:
            bias = -1
            bdst_single = -1
        for t in range(n):
            rec = (i_n * T + t) * HV + i_hv
            decay = tl.load(rec_decay + rec)
            b_v = tl.load(rec_u + rec * V + o_v)
            b_k = tl.load(rec_k + rec * K + o_k)
            if USE_FMA:
                b_h = tl.fma(b_v[:, None], b_k[None, :], b_h * decay)
            else:
                b_h *= decay
                b_h += b_v[:, None] * b_k[None, :]
            if SINGLE_ALIGN:
                if (t == bias) & (bdst_single > 0):
                    tl.store(state + bdst_single * stride_state_slot + p_state, b_h.to(STATE_DT))
            else:
                if (t == bias) & (t < n - 1):
                    bdst = tl.load(dst_slots + i_n * T + t)
                    if bdst > 0:
                        tl.store(state + bdst * stride_state_slot + p_state, b_h.to(STATE_DT))
        tl.store(state + dst * stride_state_slot + p_state, b_h.to(STATE_DT))

    return record_kernel, commit_kernel, commit_multi_kernel


_KERNELS = None


def _kernels():
    global _KERNELS
    if _KERNELS is None:
        _KERNELS = _build_kernels()
    return _KERNELS


def _buffers(state, T, HV, K, V):
    import torch
    key = (_CURRENT_LAYER[0], state.data_ptr(), state.storage_offset(), tuple(state.stride()))
    buf = _LAYERS.get(key)
    if buf is None or buf["T"] != T:
        dev = state.device
        buf = {
            "T": T, "HV": HV, "K": K, "V": V, "state": state,
            "rec_u": torch.zeros(_MAX_REQS, T, HV, V, device=dev, dtype=torch.float32),
            "rec_k": torch.zeros(_MAX_REQS, T, HV, K, device=dev, dtype=torch.float32),
            "rec_decay": torch.zeros(_MAX_REQS, T, HV, device=dev, dtype=torch.float32),
            "src_slot": torch.full((_MAX_REQS,), -1, device=dev, dtype=torch.int64),
            "dst_slots": torch.zeros(_MAX_REQS, T, device=dev, dtype=torch.int64),
            "req_row": torch.zeros(_MAX_REQS, device=dev, dtype=torch.int64),
            "count": torch.zeros(1, device=dev, dtype=torch.int32),
        }
        global _FLAGS
        if _FLAGS is None:
            _FLAGS = torch.zeros(64, device=dev, dtype=torch.int32)
        layer_id = len(_LAYERS) if key not in _LAYERS else _LAYERS[key]["layer_id"]
        assert layer_id < 64
        buf["layer_id"] = layer_id
        buf["valid"] = _FLAGS[layer_id:layer_id + 1]
        # C-018 (review finding 1): a layer gets a second buffer when it is recorded through a
        # second state view (record_mixed's initial_state vs record_verify's state, i.e. the first
        # mixed prefill+spec step). _layer_groups() maps groups only once, so such a late buffer
        # used to carry no group and the align commit fell back to group 0's block table, writing
        # boundary checkpoints into another group's blocks. Resolve the group by layer name here.
        buf["group"] = _LAYER_GROUP.get(key[0])
        if buf["group"] is None and _GROUPS_DONE[0]:
            raise RuntimeError(f"gdn_rc: new record buffer for layer {key[0]!r} has no mamba group")
        if key not in _LAYERS:
            _STATS["buffers_per_layer"][str(key[0])] = _STATS["buffers_per_layer"].get(str(key[0]), 0) + 1
        _LAYERS[key] = buf
        _TABLE[0] = None          # C-008: buffer set changed -> rebuild the commit pointer table
        if len(_LAYERS) in (1, 2, 24) or len(_LAYERS) % 8 == 0:
            _log({"type": "gdn_rc_alloc", "n_layers": len(_LAYERS), "layer": str(key[0]), "T": T, "max_reqs": _MAX_REQS,
                  "bytes_per_layer": sum(v.numel() * v.element_size() for v in buf.values()
                                         if hasattr(v, "numel") and v is not state and v is not buf["valid"])})
    return buf


def record_verify(mixed_qkv, a, b, A_log, dt_bias, state_indices, cu_seqlens, num_accepted_tokens,
                  state, output_gate, norm_weight, out, scale, norm_eps, output_gate_activation):
    """Drop-in for fused_gdn_decode_post_conv_mtp(_triton): same args, same `out`."""
    import torch
    from vllm.third_party.flash_linear_attention.ops import fused_gdn_decode_post_conv_mtp as up
    from vllm.utils.platform_utils import num_compute_units
    record_kernel = _kernels()[0]
    HV, V = out.shape[-2:]
    K = state.shape[-1]
    H = (mixed_qkv.shape[-1] - HV * V) // (2 * K)
    num_requests = cu_seqlens.numel() - 1
    T = state_indices.shape[1]
    assert num_requests <= _MAX_REQS, (num_requests, _MAX_REQS)
    buf = _buffers(state, T, HV, K, V)
    heads, num_cus = num_requests * HV, num_compute_units(out.device.index)
    BV = 32 if heads < num_cus else 64 if heads <= 4 * num_cus else V   # upstream heuristic
    warps = 4
    # C3a (R-019): upstream picks BV for a store-bound kernel (9 full states per request);
    # without the stores the record kernel is register/latency-bound and BV=V (128x128 fp32
    # tile per program) is ~7x off the HBM bound.
    #   "bitwise" (default): BV=32 / 4 warps once BV would be V -> -22%, still bitwise equal to
    #                        upstream (4 warps keep the K-reduction order).
    #   "fast":              BV=16 / 1 warp -> -40%, state differs from upstream by <=1.2e-7.
    #   "upstream":          upstream heuristic, as in C-004/C-005 (A/B baseline).
    if _REC_TILE == "bitwise" and BV == V:
        BV = 32
    elif _REC_TILE == "fast":
        BV, warps = 16, 1
    if _REC_BV:
        BV = _REC_BV
    if _REC_WARPS:
        warps = _REC_WARPS
    sum_sq = torch.empty((out.shape[0], HV, V // BV), dtype=torch.float32, device=out.device)
    q, k, v = mixed_qkv, mixed_qkv[:, H * K:], mixed_qkv[:, 2 * H * K:]   # column views, no copy
    s_row = mixed_qkv.stride(0)
    record_kernel[(V // BV, num_requests, HV)](
        q, k, v, b, a, A_log, dt_bias, state, state_indices, cu_seqlens, num_accepted_tokens,
        out, sum_sq, buf["rec_u"], buf["rec_k"], buf["rec_decay"], buf["src_slot"],
        buf["dst_slots"], buf["valid"], buf["req_row"], buf["req_row"], buf["count"], num_requests,
        s_row, s_row, s_row, b.stride(0), a.stride(0), state.stride(0), state_indices.stride(0),
        state_indices.shape[1], scale, T=T, H=H, HV=HV, K=K, V=V, BV=BV,
        WRITE_SUMSQ=True, SINGLE_SLOT=_SINGLE_SLOT, HAS_ROW_MAP=False, num_warps=warps)
    up._gdn_mtp_gated_rmsnorm_kernel[(num_requests, HV, state_indices.shape[1])](
        out, sum_sq, output_gate, norm_weight, cu_seqlens, output_gate.stride(0), norm_eps,
        HV=HV, V=V, NV=V // BV, SIGMOID_GATE=output_gate_activation == "sigmoid", num_warps=2)
    return out


def record_mixed(A_log, a, b, dt_bias, q, k, v, initial_state, cu_seqlens, ssm_state_indices,
                 num_accepted_tokens, scale=None, spec_rows=None):
    """Record variant of upstream fused_sigmoid_gating_delta_rule_update for the spec rows of
    a mixed batch (spec decodes + prefills / plain decodes). Same math, BV=32 like upstream;
    returns (o [1, T, HV, V], initial_state) like upstream, but leaves the state untouched."""
    import torch
    record_kernel = _kernels()[0]
    _, n_tok, H, K = k.shape
    HV, V = v.shape[2], v.shape[3]
    if scale is None:
        scale = K ** -0.5
    num_requests = cu_seqlens.numel() - 1
    T = ssm_state_indices.shape[1]
    assert num_requests <= _MAX_REQS, (num_requests, _MAX_REQS)
    buf = _buffers(initial_state, T, HV, K, V)
    if spec_rows is None:
        spec_rows = _spec_rows(initial_state.device)
    q2, k2, v2 = (x.reshape(n_tok, -1) for x in (q, k, v))   # rearrange_mixed_qkv output is contiguous
    a2, b2 = a.contiguous(), b.contiguous()
    o = q.new_empty(1, n_tok, HV, V)
    BV = 32
    record_kernel[(V // BV, num_requests, HV)](
        q2, k2, v2, b2, a2, A_log, dt_bias, initial_state, ssm_state_indices, cu_seqlens,
        num_accepted_tokens, o, o, buf["rec_u"], buf["rec_k"], buf["rec_decay"], buf["src_slot"],
        buf["dst_slots"], buf["valid"], spec_rows, buf["req_row"], buf["count"], num_requests,
        q2.stride(0), k2.stride(0), v2.stride(0), b2.stride(0), a2.stride(0),
        initial_state.stride(0), ssm_state_indices.stride(0), T, scale,
        T=T, H=H, HV=HV, K=K, V=V, BV=BV, WRITE_SUMSQ=False, SINGLE_SLOT=_SINGLE_SLOT,
        HAS_ROW_MAP=True, num_warps=4)
    _STATS["mixed_calls"] += 1
    if _STATS["mixed_calls"] in (1, 1000):
        _log({"type": "gdn_rc_mixed", "calls": _STATS["mixed_calls"]})
    return o, initial_state


_ROWS_CACHE = [None, None]   # (mask object of this step, device tensor of spec batch rows)
_ROWS_HOST = os.environ.get("GDN_RC_ROWS_HOST") == "1"   # R-017 A/B: the R-016c (host) variant


def _spec_rows(device):
    """Batch rows of the spec-decode requests in this step, from the GDN metadata of the
    current layer (all GDN layers share it, so this runs once per step).

    Default (R-017): computed on the GPU from the device-side mask upstream already uploads
    (cumsum + scatter, no host sync). GDN_RC_ROWS_HOST=1 keeps the R-016c variant: nonzero on
    the CPU mask + a pageable H2D copy, which per CUDA semantics synchronises the stream and
    so stalls async scheduling on every mixed step (suspected c=8 regression)."""
    import torch
    from vllm.forward_context import get_forward_context
    md = get_forward_context().attn_metadata
    md = md.get(_CURRENT_LAYER[0]) if isinstance(md, dict) else md
    if _ROWS_HOST:
        mask = md.spec_sequence_masks_cpu
        if _ROWS_CACHE[0] is not mask:
            rows = torch.nonzero(mask, as_tuple=False).flatten().to(torch.int64)
            _ROWS_CACHE[0], _ROWS_CACHE[1] = mask, rows.to(device, non_blocking=True)
        return _ROWS_CACHE[1]
    mask = md.spec_sequence_masks
    if _ROWS_CACHE[0] is not mask:
        n = mask.numel()
        pos = torch.cumsum(mask.to(torch.int64), 0) - 1
        tgt = torch.where(mask, pos, torch.full_like(pos, n))     # non-spec rows -> trash slot n
        rows = torch.empty(n + 1, device=mask.device, dtype=torch.int64)
        rows.scatter_(0, tgt, torch.arange(n, device=mask.device, dtype=torch.int64))
        _ROWS_CACHE[0], _ROWS_CACHE[1] = mask, rows
    return _ROWS_CACHE[1]


_LAYER_GROUP = {}   # layer name -> index into the mamba GPU context's block_table_ptrs


def _layer_groups(ctx):
    """C-007: map each record buffer (GDN layer) to its mamba KV-cache group.

    R-022a/d: matching layers by state base address was WRONG -- all 24 GDN layers' state
    views share one data_ptr (cf. R-013c), so every layer resolved to the last group (23) and
    boundary checkpoints of 23 layers were written through group 23's block table (into layer
    23's live block whenever its checkpoint block was also its running block). The mapping now
    comes from kv_cache_config.kv_cache_groups[gid].layer_names (captured in
    MambaHybridModelState.initialize_kv_cache), keyed by layer name."""
    if _GROUPS_DONE[0] or ctx is None or not getattr(ctx, "is_initialized", False):
        return _GROUPS_DONE[0]
    missing = []
    for key, buf in _LAYERS.items():
        g = _LAYER_GROUP.get(key[0])
        if g is None:
            missing.append(str(key[0]))
        buf["group"] = g
    if missing:
        raise RuntimeError(f"gdn_rc: no mamba group for layers {missing[:3]} "
                           f"(known: {list(_LAYER_GROUP)[:3]}...)")
    _log({"type": "gdn_rc_layer_groups", "n_groups": len({b['group'] for b in _LAYERS.values()}),
          "n_layers": len(_LAYERS), "sample": {str(k[0]): b["group"] for k, b in list(_LAYERS.items())[:3]}})
    _GROUPS_DONE[0] = True
    return True


_GROUPS_DONE = [False]


def _group_of(buf):
    """C-018: never fall back to group 0 -- a missing group is a bug, not a default."""
    g = buf.get("group")
    if g is None:
        raise RuntimeError(f"gdn_rc: record buffer of layer {buf.get('layer_id')} has no mamba group")
    return int(g)


_NF = 11


def _commit_table(single_align):
    """C-008: device table of per-layer raw addresses for commit_multi_kernel (rebuilt only when
    the set of record buffers changes, i.e. a few times at startup)."""
    import torch
    import triton.language as tl
    key = (len(_LAYERS), single_align)
    if _TABLE[0] is not None and _TABLE[0][0] == key:
        return _TABLE[0][1:]
    bufs = list(_LAYERS.values())
    shape = {(b["T"], b["HV"], b["K"], b["V"]) for b in bufs}
    dts = {b["state"].dtype for b in bufs}
    assert len(shape) == 1 and len(dts) == 1, (shape, dts)
    rows = []
    for b in bufs:
        rows.append([b["state"].data_ptr(), b["rec_u"].data_ptr(), b["rec_k"].data_ptr(),
                     b["rec_decay"].data_ptr(), b["src_slot"].data_ptr(), b["dst_slots"].data_ptr(),
                     b["valid"].data_ptr(), b["req_row"].data_ptr(), b["count"].data_ptr(),
                     b["state"].stride(0), _group_of(b) if single_align else 0])
    dev = bufs[0]["state"].device
    tab = torch.tensor(rows, dtype=torch.int64).to(dev)
    sdt = {torch.bfloat16: tl.bfloat16, torch.float16: tl.float16, torch.float32: tl.float32}[dts.pop()]
    _TABLE[0] = (key, tab, shape.pop(), sdt)
    _log({"type": "gdn_rc_commit_table", "layers": len(bufs), "single_align": single_align,
          "groups": sorted({b.get("group") for b in bufs}, key=str),
          "layers_with_2_views": sum(1 for v in _STATS["buffers_per_layer"].values() if v > 1)})
    return _TABLE[0][1:]


def commit_all(num_sampled, num_computed=None, idx_mapping=None, block_size=0, ctx=None):
    """Eager, after rejection sampling: write S_{num_sampled} into the slot the next step reads."""
    if not _LAYERS:
        return
    commit_kernel, commit_multi = _kernels()[1:]
    num_reqs = num_sampled.shape[0]
    if num_reqs == 0:
        return
    align = (bool(block_size) and num_computed is not None and idx_mapping is not None
             and not _NO_BOUNDARY)
    single_align = align and _SINGLE_SLOT_ALIGN
    if single_align and not _layer_groups(ctx):
        raise RuntimeError("gdn_rc: single-slot align needs an initialised mamba GPU context")
    if _COMMIT_BATCHED and num_reqs < _COMMIT_BATCH_MAX_R:
        tab, (T, HV, K, V), sdt = _commit_table(single_align)
        commit_multi[(V // 32, num_reqs, len(_LAYERS) * HV)](
            tab, num_sampled,
            num_computed if align else num_sampled, idx_mapping if align else num_sampled,
            max(block_size, 1),
            ctx.block_table_ptrs if single_align else num_sampled,
            int(ctx.block_table_stride_req) if single_align else 0,
            T=T, HV=HV, K=K, V=V, BV=32, NF=_NF, STATE_DT=sdt, num_warps=4,
            USE_FMA=_COMMIT_FMA, ALIGN_BOUNDARY=align, SINGLE_ALIGN=single_align)
        _STATS["commit_calls"] += 1
        if _STATS["commit_calls"] in (1, 100, 1000):
            _log({"type": "gdn_rc_commit", "calls": _STATS["commit_calls"], "layers": len(_LAYERS),
                  "batched": True})
        return
    for buf in _LAYERS.values():
        state = buf["state"]
        commit_kernel[(buf["V"] // 32, num_reqs, buf["HV"])](
            state, buf["rec_u"], buf["rec_k"], buf["rec_decay"], buf["src_slot"],
            buf["dst_slots"], buf["valid"], num_sampled, buf["req_row"], buf["count"],
            num_computed if align else num_sampled, idx_mapping if align else num_sampled,
            max(block_size, 1),
            ctx.block_table_ptrs if single_align else num_sampled,
            int(ctx.block_table_stride_req) if single_align else 0,
            _group_of(buf) if single_align else 0,
            state.stride(0),
            T=buf["T"], HV=buf["HV"], K=buf["K"], V=buf["V"], BV=32, num_warps=4,
            USE_FMA=_COMMIT_FMA, ALIGN_BOUNDARY=align, SINGLE_ALIGN=single_align)
    _STATS["commit_calls"] += 1
    if _STATS["commit_calls"] in (1, 100, 1000):
        _log({"type": "gdn_rc_commit", "calls": _STATS["commit_calls"], "layers": len(_LAYERS)})


# --------------------------------------------------------------------------- install

def _with_layer(orig):
    def wrapped(self, *args, **kwargs):
        prev = _CURRENT_LAYER[0]
        _CURRENT_LAYER[0] = getattr(self, "prefix", id(self))
        try:
            return orig(self, *args, **kwargs)
        finally:
            _CURRENT_LAYER[0] = prev
    return wrapped


def _patch_qwen_gdn(mod):
    if _ENABLED:
        mod.fused_mtp_decode_impl = lambda: record_verify
        up_sigmoid = mod.fused_sigmoid_gating_delta_rule_update

        def sigmoid_gating(*args, **kwargs):
            # Only the spec rows of a mixed batch pass num_accepted_tokens + 2-D indices.
            idx = kwargs.get("ssm_state_indices")
            if (not args and kwargs.get("num_accepted_tokens") is not None and idx is not None
                    and idx.dim() == 2 and kwargs.get("inplace_final_state", True)
                    and not kwargs.get("is_kda", False)):
                return record_mixed(
                    kwargs["A_log"], kwargs["a"], kwargs["b"], kwargs["dt_bias"], kwargs["q"],
                    kwargs["k"], kwargs["v"], kwargs["initial_state"], kwargs["cu_seqlens"],
                    idx, kwargs["num_accepted_tokens"], kwargs.get("scale"))
            return up_sigmoid(*args, **kwargs)
        mod.fused_sigmoid_gating_delta_rule_update = sigmoid_gating
        cls = None
        for obj in vars(mod).values():
            if isinstance(obj, type) and hasattr(obj, "_forward_core_decode_spec_post_conv_fused_norm"):
                cls = obj
                cls._forward_core_decode_spec_post_conv_fused_norm = _with_layer(
                    cls._forward_core_decode_spec_post_conv_fused_norm)
                cls._forward_core = _with_layer(cls._forward_core)
        _log({"type": "gdn_rc_layer_hook", "patched_class": getattr(cls, "__name__", None)})
        _log({"type": "gdn_rc_installed", "mode": "record_commit", "single_slot": _SINGLE_SLOT})
    elif _FORCE_TRITON:
        mod.fused_mtp_decode_impl = lambda: mod.fused_gdn_decode_post_conv_mtp_triton
        _log({"type": "gdn_rc_installed", "mode": "force_triton"})


def reset_flags():
    """Called at the start of every execute_model (incl. dummy runs): a step only commits if
    its own forward went through the record path."""
    if _FLAGS is not None:
        _FLAGS.zero_()


def _patch_model_runner(mod):
    if not _ENABLED:
        return
    cls = mod.GPUModelRunner
    orig = cls.execute_model

    def execute_model(self, *args, **kwargs):
        reset_flags()
        return orig(self, *args, **kwargs)

    cls.execute_model = execute_model


def _patch_model_state(mod):
    """Commit at the very start of MambaHybridModelState.postprocess_state.

    R-013b/f: in mamba "align" mode (prefix caching), postprocess_state runs
    run_fused_postprocess_align, which copies the accepted running state into the new block
    when a step crosses a block boundary. Committing later (prepare_propose) let that copy
    read a stale slot (2/200 GSM8K outputs diverged, only past ~576 tokens). Kimi's
    RecoverSSM commits at this same point."""
    if not _ENABLED:
        return
    cls = mod.MambaHybridModelState
    orig = cls.postprocess_state

    def postprocess_state(self, idx_mapping, num_sampled, num_computed_tokens=None):
        if _SINGLE_SLOT and not _SINGLE_SLOT_ALIGN and getattr(self, "_align_mode", False):
            raise RuntimeError("GDN_RC_SINGLE_SLOT=1 in align mode (prefix caching on) also needs "
                               "GDN_RC_SINGLE_SLOT_ALIGN=1 (C-007), or --no-enable-prefix-caching")
        if not isinstance(num_sampled, int):
            bs = 0
            if getattr(self, "_align_mode", False) and getattr(self, "_mamba_ctx", None) is not None:
                bs = int(self._mamba_ctx.block_size)
            commit_all(num_sampled, num_computed_tokens, idx_mapping, bs,
                       getattr(self, "_mamba_ctx", None))
        return orig(self, idx_mapping, num_sampled, num_computed_tokens)

    cls.postprocess_state = postprocess_state

    if _SINGLE_SLOT_ALIGN:
        orig_init = cls.initialize_kv_cache

        def initialize_kv_cache(self, kv_cache_config, block_tables):
            orig_init(self, kv_cache_config, block_tables)
            gids = getattr(self, "_mamba_group_ids", None) or []
            for gi, gid in enumerate(gids):
                for name in kv_cache_config.kv_cache_groups[gid].layer_names:
                    _LAYER_GROUP[name] = gi
            _log({"type": "gdn_rc_group_map", "n_mamba_groups": len(gids), "n_layers": len(_LAYER_GROUP)})

        cls.initialize_kv_cache = initialize_kv_cache
    _log({"type": "gdn_rc_commit_hook", "where": "MambaHybridModelState.postprocess_state"})


def _patch_kv_manager(mod):
    """C-005: in mamba_cache_mode 'none', MambaManager allocates 1 + num_speculative_blocks
    state blocks per request (one per verified position, upstream writes them all). With
    record/commit only one is ever read or written, so allocate just that one. The block-table
    width (and every tensor shape downstream) is unchanged; columns 1..k stay NULL (0)."""
    if not _SINGLE_SLOT:
        return
    cls = mod.MambaManager
    orig = cls.__init__

    def __init__(self, kv_cache_spec, block_pool, **kwargs):
        orig(self, kv_cache_spec, block_pool, **kwargs)
        if self.num_speculative_blocks > 0 and (self.mamba_cache_mode != "align" or _SINGLE_SLOT_ALIGN):
            _log({"type": "gdn_rc_single_slot", "mode": self.mamba_cache_mode,
                  "was_num_speculative_blocks": self.num_speculative_blocks})
            self.num_speculative_blocks = 0

    cls.__init__ = __init__


class _ForceKw:
    """kernel[grid](...) proxy that forces some constexpr kwargs (C-007)."""

    def __init__(self, kernel, **force):
        self.kernel, self.force = kernel, force

    def __getitem__(self, grid):
        launch = self.kernel[grid]
        return lambda *a, **kw: launch(*a, **{**kw, **self.force})


def _patch_mamba_utils(mod):
    """C-007, align + single slot: the temporal (SSM) state lives only in the window's column 0.
      * precopy (block migration before the forward): read the temporal state at the source
        column itself, not at `src + (num_accepted - 1)` -> ZERO_TEMPORAL_TOKEN_BIAS
        (upstream's own flag, used by ReplaySSM);
      * postprocess (boundary checkpoint after acceptance): the commit kernel writes the
        boundary state straight into the checkpoint block -> SKIP_TEMPORAL_STATE_COPY.
    Conv states keep upstream's token-shift copies in both."""
    if not _SINGLE_SLOT_ALIGN:
        return
    mod.precopy_mamba_align_fused_kernel = _ForceKw(mod.precopy_mamba_align_fused_kernel,
                                                    ZERO_TEMPORAL_TOKEN_BIAS=True)
    mod.postprocess_mamba_fused_kernel = _ForceKw(mod.postprocess_mamba_fused_kernel,
                                                  SKIP_TEMPORAL_STATE_COPY=True)
    _log({"type": "gdn_rc_align_copy_flags", "precopy": "ZERO_TEMPORAL_TOKEN_BIAS",
          "postprocess": "SKIP_TEMPORAL_STATE_COPY"})


_POST_IMPORT = {
    "vllm.v1.worker.mamba_utils": _patch_mamba_utils,
    "vllm.v1.core.single_type_kv_cache_manager": _patch_kv_manager,
    "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn": _patch_qwen_gdn,
    "vllm.v1.worker.gpu.model_states.mamba_hybrid": _patch_model_state,
    "vllm.v1.worker.gpu.model_runner": _patch_model_runner,
}


class _Finder(importlib.abc.MetaPathFinder):
    """Run a patch function right after a target module finishes importing."""

    def find_spec(self, name, path, target=None):
        if name not in _POST_IMPORT:
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(name)
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return spec
        loader, fn = spec.loader, _POST_IMPORT[name]
        orig_exec = loader.exec_module

        def exec_module(module):
            orig_exec(module)
            fn(module)
        loader.exec_module = exec_module
        return spec


def install():
    if not (_ENABLED or _FORCE_TRITON):
        return
    for name, fn in _POST_IMPORT.items():
        if name in sys.modules:
            fn(sys.modules[name])
    if not any(isinstance(f, _Finder) for f in sys.meta_path):
        sys.meta_path.insert(0, _Finder())
