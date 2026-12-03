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
# Record rows per layer = vLLM's max_num_seqs (_max_reqs). GDN_RC_MAX_REQS used to be the only
# source and had to match --max-num-seqs by hand; now it is a cross-check (differs -> error).
_MAX_REQS = None
_MAX_REQS_ENV = os.environ.get("GDN_RC_MAX_REQS")
_LAYERS = {}     # GDN layer prefix -> its record buffers (one set per layer)
_CURRENT_LAYER = [None]  # set by the wrapped layer method right before the kernel call
# NB (R-013c): keying by state.data_ptr() alone is WRONG -- vLLM's hybrid KV cache hands several
# GDN layers views with the same data_ptr, so all 24 layers collapsed onto one record buffer
# and only one layer was ever committed (GSM8K 23%).
# NB (C-018): keying by the state VIEW is wrong too: extend_kv_cache rebuilds every view after
# warmup + graph capture (same bytes, new storage_offset/num_blocks), which gave 21 of 24 layers
# a second buffer set outside the sized KV budget while captured graphs kept writing the first.
# Records belong to the layer; _rebind() moves it onto a new view of the same bytes.
_KV_EPOCH = [0]  # +1 per MambaHybridModelState.initialize_kv_cache, i.e. per KV cache allocation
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
_STATS["buffers_per_layer"] = {}   # record buffer sets allocated per layer: always 1 (a T change raises)
_STATS["rebinds"] = 0              # C-018: layers moved onto another view of their state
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
# D-030 (C3b-lite, docs/c3b_plan.md): deferred commit. The next verify of a request folds its
# pending accepted records into the state in a prologue (same tl.fma expressions as the commit),
# writes the committed state back once and verifies; rows whose accepted run crosses a mamba block
# boundary still commit eagerly after sampling (so every publishable checkpoint is written in the
# step that computed it). Pending is per persistent request slot r (req_state_idx); row NR is a
# scratch row for padded / dummy / capture rows. Align single slot only (gdn_rc_boot enforces).
_C3B = _SINGLE_SLOT_ALIGN and os.environ.get("GDN_RC_C3B") == "1"
_C3B_CHECK = int(os.environ.get("GDN_RC_C3B_CHECK") or 0)     # shadow self-check every N steps (0 = off)
_C3B_MIN_R = int(os.environ.get("GDN_RC_C3B_MIN_R") or 0)     # rows < MIN_R in a step -> all eager
_C3B_MARGIN = int(os.environ.get("GDN_RC_C3B_MARGIN") or 0)   # >0: eager when within MARGIN of a boundary (upstream-like)
_C3B_M = 4               # shadow-checked request slots (0..M-1)
_C3B_EAGER_G = 1         # C-026: eager kernel programs per (tile, layer*head); each loops over the list.
                         # 16 (C-025) cost ~0.2 ms/step of near-empty programs (R-068n4)
_C3B_STATE = {}          # global device arrays (allocated with the model state, before any capture)
_C3B_FLAGS = {"book_due": False, "real_step": False, "steps": 0}
_C3B_TABLE = [None]      # like _TABLE, for the eager / shadow kernels
_C3B_STAT_NAMES = ("recorded", "deferred", "eager", "n0", "err_nonrec", "err_n", "shadow_mismatch",
                   "shadow_tiles", "eager_boundary", "pend_rows_seen")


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
                      req_key, pend_n, pend_h, recorded, rec_tokens, half_k, half_d, scratch_row,
                      T: tl.constexpr, H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr,
                      V: tl.constexpr, BV: tl.constexpr, WRITE_SUMSQ: tl.constexpr,
                      SINGLE_SLOT: tl.constexpr, HAS_ROW_MAP: tl.constexpr,
                      C3B: tl.constexpr = False, USE_FMA: tl.constexpr = True):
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
        if C3B:
            # D-030: records, pending and the source slot are keyed by the persistent request
            # slot r = req_key[batch row] (staged outside the graph each real step; -1 for padded,
            # dummy and capture rows, which write only the scratch row NR).
            if HAS_ROW_MAP:
                brow = tl.load(row_map + i_n).to(tl.int64)
            else:
                brow = i_n
            r = tl.load(req_key + brow).to(tl.int64)
            rr = tl.where(r >= 0, r, scratch_row)
            npend = tl.load(pend_n + rr)       # scratch row: never written -> 0
            hh = tl.load(pend_h + rr)          # half holding the pending records (k/decay)
            rrow = rr
        else:
            rrow = i_n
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
            if not C3B:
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
            tl.store(src_slot + rrow, src)
        if src <= 0:
            for t in range(num_tokens):
                tl.store(p_out + t * HV * V, tl.zeros([BV], dtype=out.dtype.element_ty))
                if WRITE_SUMSQ:
                    tl.store(p_sum_sq + t * HV * NV, 0.0)
            return
        p_state = i_hv * V * K + o_v[:, None] * K + o_k[None, :]
        b_h = tl.load(state + src * stride_state_slot + p_state).to(tl.float32)
        if C3B:
            # D-030 prologue: fold the previous step's accepted records (npend of them, k/decay in
            # half hh) into this tile with commit_kernel's exact expressions, write the committed
            # state back once (it is the base of this step's records), then verify from it. The
            # state is fp32 (asserted in _buffers), so the store/reload round trip is exact.
            if npend > 0:
                for t in range(npend):
                    prec = (rr * T + t) * HV + i_hv
                    p_decay = tl.load(rec_decay + hh * half_d + prec)
                    p_v = tl.load(rec_u + prec * V + o_v)
                    p_k = tl.load(rec_k + hh * half_k + prec * K + o_k)
                    if USE_FMA:
                        b_h = tl.fma(p_v[:, None], p_k[None, :], b_h * p_decay)
                    else:
                        b_h *= p_decay
                        b_h += p_v[:, None] * p_k[None, :]
                tl.store(state + src * stride_state_slot + p_state, b_h.to(state.dtype.element_ty))
            # rec_u is single-buffered: each program reads, then rewrites, only its own V slice,
            # but threads of the CTA hold different elements in the two layouts -> barrier.
            tl.debug_barrier()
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
            rec = (rrow * T + t) * HV + i_hv
            tl.store(rec_u + rec * V + o_v, b_v)
            if C3B:
                # k/decay go to the half the prologue did NOT read (per-request parity): the
                # i_v == 0 program writes them while the other V tiles may still be reading.
                if i_v == 0:
                    tl.store(rec_k + (1 - hh) * half_k + rec * K + o_k, b_k)
                    tl.store(rec_decay + (1 - hh) * half_d + rec, decay)
            else:
                if i_v == 0:
                    tl.store(rec_k + rec * K + o_k, b_k)
                    tl.store(rec_decay + rec, decay)
                if lead:
                    if SINGLE_SLOT:
                        dst = src
                    else:
                        dst = tl.load(state_indices + i_n * stride_indices_row + t).to(tl.int64)
                    tl.store(dst_slots + i_n * T + t, dst)
        if C3B:
            if lead:
                tl.store(recorded + rr, 1)
                tl.store(rec_tokens + rr, num_tokens.to(tl.int32))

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

    @triton.jit
    def c3b_book_kernel(idx_mapping, num_sampled, num_computed, recorded, rec_tokens, pend_n, pend_h,
                        elist_r, elist_n, ecount, stats, armed, block_size, margin, all_eager, n_armed,
                        armed_top):
        # D-030 bookkeeping, once per real step after sampling (grid = rows of the step).
        # recorded[r] == 1 iff this step's record kernel ran for r (its prologue already folded
        # the previous pending in and wrote the committed state back).
        b = tl.program_id(0)
        r = tl.load(idx_mapping + b).to(tl.int64)
        if r < 0:
            return
        n = tl.load(num_sampled + b).to(tl.int64)
        if tl.load(recorded + r) == 0:
            # Not recorded this step (prefill / last prefill chunk): pending must be 0 here,
            # the non-record GDN paths read the slot directly (I7).
            if (tl.load(pend_n + r) > 0) & (n > 0):
                tl.atomic_add(stats + 4, 1)
            return
        if (n_armed > 0) & (r > armed_top - n_armed):
            tl.store(armed + (armed_top - r), 0)   # shadow compare (if any) ran before this kernel
        tl.store(pend_h + r, 1 - tl.load(pend_h + r))   # this step's records are the pending half now
        tl.atomic_add(stats + 0, 1)
        if n <= 0:
            tl.store(pend_n + r, 0)             # today's commit does not replay n <= 0 either
            tl.atomic_add(stats + 3, 1)
            return
        if n > tl.load(rec_tokens + r).to(tl.int64):
            tl.store(pend_n + r, 0)
            tl.atomic_add(stats + 5, 1)
            return
        # C = num_computed after the step (post_update already added n). A boundary in (C-n, C]
        # <=> bias >= 0 in commit_kernel (aligned >= C-n+1). MARGIN > 0 widens the window to
        # (C-n-m, C+m] like upstream's deferred RecoverSSM (host margin 2(k+1)).
        C = tl.load(num_computed + r).to(tl.int64)
        lo = C - n - margin
        hi = C + margin
        cross = (lo < 0) | ((lo // block_size) != (hi // block_size))
        exact = ((C - n) // block_size) != (C // block_size)
        if exact:
            tl.atomic_add(stats + 8, 1)
        if cross | (all_eager != 0):
            pos = tl.atomic_add(ecount, 1)
            tl.store(elist_r + pos, r.to(tl.int32))
            tl.store(elist_n + pos, n.to(tl.int32))
            tl.store(pend_n + r, 0)
            tl.atomic_add(stats + 2, 1)
        else:
            tl.store(pend_n + r, n.to(tl.int32))
            tl.atomic_add(stats + 1, 1)

    @triton.jit
    def c3b_eager_kernel(table, elist_r, elist_n, ecount, pend_h, num_computed, block_size, bt_ptrs,
                         bt_stride, half_k, half_d, n_g, T: tl.constexpr, HV: tl.constexpr, K: tl.constexpr,
                         V: tl.constexpr, BV: tl.constexpr, NF: tl.constexpr,
                         STATE_DT: tl.constexpr, USE_FMA: tl.constexpr):
        # D-030 eager commit of this step's crossing (or MIN_R) rows, all layers in one launch:
        # commit_multi_kernel's SINGLE_ALIGN math with (r, n) from the eager list, records keyed
        # by r, k/decay from half pend_h[r] (flipped by the bookkeeping -> this step's records).
        i_v, i_g, i_lh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        i_l = i_lh // HV
        i_hv = i_lh % HV
        row_p = table + i_l * NF
        state = tl.load(row_p + 0).to(tl.pointer_type(STATE_DT))
        rec_u = tl.load(row_p + 1).to(tl.pointer_type(tl.float32))
        rec_k = tl.load(row_p + 2).to(tl.pointer_type(tl.float32))
        rec_decay = tl.load(row_p + 3).to(tl.pointer_type(tl.float32))
        src_slot = tl.load(row_p + 4).to(tl.pointer_type(tl.int64))
        stride_state_slot = tl.load(row_p + 5)
        bt_group = tl.load(row_p + 6)
        o_k = tl.arange(0, K)
        o_v = i_v * BV + tl.arange(0, BV)
        p_state = i_hv * V * K + o_v[:, None] * K + o_k[None, :]
        cnt = tl.load(ecount)
        for e in range(i_g, cnt, n_g):          # n_g = grid dim 1: the list is covered exactly once
            r = tl.load(elist_r + e).to(tl.int64)
            n = tl.load(elist_n + e).to(tl.int64)
            src = tl.load(src_slot + r)
            if src > 0:
                hh = tl.load(pend_h + r)
                b_h = tl.load(state + src * stride_state_slot + p_state).to(tl.float32)
                new_computed = tl.load(num_computed + r).to(tl.int64)
                running = new_computed - n + 1
                aligned = (new_computed // block_size) * block_size
                bias = tl.where(aligned >= running, aligned - running, -1)
                bt = tl.load(bt_ptrs + bt_group).to(tl.pointer_type(tl.int32))
                ck = tl.load(bt + r * bt_stride + tl.maximum(aligned // block_size - 1, 0)).to(tl.int64)
                bdst = tl.where((bias >= 0) & (ck > 0) & (ck != src), ck, -1)
                for t in range(n):
                    rec = (r * T + t) * HV + i_hv
                    decay = tl.load(rec_decay + hh * half_d + rec)
                    b_v = tl.load(rec_u + rec * V + o_v)
                    b_k = tl.load(rec_k + hh * half_k + rec * K + o_k)
                    if USE_FMA:
                        b_h = tl.fma(b_v[:, None], b_k[None, :], b_h * decay)
                    else:
                        b_h *= decay
                        b_h += b_v[:, None] * b_k[None, :]
                    if (t == bias) & (bdst > 0):
                        tl.store(state + bdst * stride_state_slot + p_state, b_h.to(STATE_DT))
                tl.store(state + src * stride_state_slot + p_state, b_h.to(STATE_DT))

    @triton.jit
    def c3b_shadow_kernel(table, recorded, armed, pend_n, pend_h, stats, half_k, half_d, armed_top,
                          T: tl.constexpr, HV: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
                          BV: tl.constexpr, NF: tl.constexpr, STATE_DT: tl.constexpr,
                          USE_FMA: tl.constexpr, ARM: tl.constexpr):
        # D-030 shadow self-check for the top M request slots r = armed_top - j (grid (V/BV, M, L*HV)):
        # vLLM hands out slots with free_indices.pop() (states.py:100), so the highest slots are the
        # ones in use at any concurrency.
        #  ARM (after bookkeeping, every GDN_RC_C3B_CHECK steps): for a deferred r, shadow[r] =
        #    the committed state the next prologue must produce (replay of its pending).
        #  COMPARE (start of the postprocess of r's next recorded step, before the bookkeeping):
        #    the state the prologue wrote back must equal shadow[r] bitwise.
        i_v, j, i_lh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        r = armed_top - j
        i_l = i_lh // HV
        i_hv = i_lh % HV
        if tl.load(recorded + r) == 0:
            return
        row_p = table + i_l * NF
        state = tl.load(row_p + 0).to(tl.pointer_type(STATE_DT))
        rec_u = tl.load(row_p + 1).to(tl.pointer_type(tl.float32))
        rec_k = tl.load(row_p + 2).to(tl.pointer_type(tl.float32))
        rec_decay = tl.load(row_p + 3).to(tl.pointer_type(tl.float32))
        src_slot = tl.load(row_p + 4).to(tl.pointer_type(tl.int64))
        stride_state_slot = tl.load(row_p + 5)
        shadow = tl.load(row_p + 7).to(tl.pointer_type(tl.float32))
        src = tl.load(src_slot + r)
        if src <= 0:
            return
        o_k = tl.arange(0, K)
        o_v = i_v * BV + tl.arange(0, BV)
        p_state = i_hv * V * K + o_v[:, None] * K + o_k[None, :]
        p_shadow = (j * HV + i_hv) * V * K + o_v[:, None] * K + o_k[None, :]
        b_h = tl.load(state + src * stride_state_slot + p_state).to(tl.float32)
        if ARM:
            n = tl.load(pend_n + r)
            if n > 0:
                hh = tl.load(pend_h + r)
                for t in range(n):
                    rec = (r * T + t) * HV + i_hv
                    decay = tl.load(rec_decay + hh * half_d + rec)
                    b_v = tl.load(rec_u + rec * V + o_v)
                    b_k = tl.load(rec_k + hh * half_k + rec * K + o_k)
                    if USE_FMA:
                        b_h = tl.fma(b_v[:, None], b_k[None, :], b_h * decay)
                    else:
                        b_h *= decay
                        b_h += b_v[:, None] * b_k[None, :]
                tl.store(shadow + p_shadow, b_h)
                tl.store(armed + j, 1)
        else:
            if tl.load(armed + j) != 0:
                sh = tl.load(shadow + p_shadow)
                bad = tl.sum(tl.sum((sh != b_h).to(tl.int64), 1), 0)
                tl.atomic_add(stats + 6, bad)
                tl.atomic_add(stats + 7, 1)

    @triton.jit
    def c3b_stage_kernel(idx_mapping, req_key, zero_buf, num_reqs, nr, nz, BLOCK: tl.constexpr):
        # C-026 (D-031): one launch per real step instead of three (req_key copy_ + fill_, and the
        # zero_ of recorded[NR+1] + the eager count): req_key[i] = idx_mapping[i] for the step's
        # rows, -1 for the rest; zero_buf (recorded | ecount) = 0.
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        vals = tl.load(idx_mapping + offs, mask=offs < num_reqs, other=-1).to(tl.int32)
        tl.store(req_key + offs, vals, mask=offs < nr)
        tl.store(zero_buf + offs, tl.zeros([BLOCK], dtype=tl.int32), mask=offs < nz)

    return (record_kernel, commit_kernel, commit_multi_kernel, c3b_book_kernel, c3b_eager_kernel,
            c3b_shadow_kernel, c3b_stage_kernel)


_KERNELS = None


def _kernels():
    global _KERNELS
    if _KERNELS is None:
        _KERNELS = _build_kernels()
    return _KERNELS


def _set_max_reqs(n, source):
    """Fix the record rows per layer once; a second, different bound is a bug (buffers are sized)."""
    global _MAX_REQS
    env = int(_MAX_REQS_ENV) if _MAX_REQS_ENV else None
    if env is not None and env != n:
        raise RuntimeError(f"gdn_rc: GDN_RC_MAX_REQS={env} contradicts {source}={n}")
    if _MAX_REQS is not None and _MAX_REQS != n:
        raise RuntimeError(f"gdn_rc: record buffers are sized for {_MAX_REQS} requests, {source}={n}")
    if _MAX_REQS is None:
        _MAX_REQS = n
        _log({"type": "gdn_rc_max_reqs", "max_reqs": n, "source": source, "env": env})


def _max_reqs():
    """Most requests one step can record = vLLM's scheduler_config.max_num_seqs, which the
    MambaHybridModelState.__init__ hook passes in before any forward. Not read via
    get_current_vllm_config(): 0.34.0 sets it only inside set_current_vllm_config() blocks (worker
    init, load_model, profile_run, extend_kv_cache), not around compile_or_warm_up_model or
    execute_model, where the first record call happens. Without a vLLM model state (kernel unit
    tests) fall back to GDN_RC_MAX_REQS, else 256."""
    if _MAX_REQS is None:
        _set_max_reqs(int(_MAX_REQS_ENV or 256),
                      "env GDN_RC_MAX_REQS" if _MAX_REQS_ENV else "default (no vLLM model state)")
    return _MAX_REQS


def _same_bytes(new, old):
    """True iff `new` addresses exactly the bytes `old` does at every slot both cover: same base
    address, dtype and per-slot geometry (all strides, shape[1:]). shape[0] (the block count) may
    differ: before extend_kv_cache a view spans the reservation's capacity, after it the
    committed prefix. storage and storage_offset may differ: views are rebuilt over per-segment
    storages. The record/commit kernels only use data_ptr + slot * stride(0)."""
    return (new.data_ptr() == old.data_ptr() and new.dtype == old.dtype and new.device == old.device
            and tuple(new.shape[1:]) == tuple(old.shape[1:]) and tuple(new.stride()) == tuple(old.stride()))


def _rebind(buf, layer, state):
    """C-018: the layer arrives with another view of its state. Within one KV cache allocation it
    must be a re-view of the same bytes (extend_kv_cache), because the record kernels captured in
    CUDA graphs keep writing this buffer for the old data_ptr; anything else would split the layer's
    records across two state tensors -> fail closed. After a new allocation (initialize_kv_cache:
    profile_cudagraph_memory's throwaway cache, then the real one) vLLM recaptures every graph, so
    the state may legitimately move."""
    old = buf["state"]
    new_kv = buf["kv_epoch"] != _KV_EPOCH[0]
    if not (new_kv or _same_bytes(state, old)):
        raise RuntimeError(
            f"gdn_rc: layer {layer!r} was recorded through a state view at {old.data_ptr():#x} "
            f"{tuple(old.shape)}/{tuple(old.stride())}/{old.dtype} and now arrives with one at "
            f"{state.data_ptr():#x} {tuple(state.shape)}/{tuple(state.stride())}/{state.dtype} "
            "that does not alias it, within the same KV cache allocation")
    _STATS["rebinds"] += 1
    if _STATS["rebinds"] in (1, 2) or _STATS["rebinds"] % 8 == 0:
        _log({"type": "gdn_rc_rebind", "rebinds": _STATS["rebinds"], "layer": str(layer),
              "new_kv_cache": new_kv, "kv_epoch": _KV_EPOCH[0],
              "storage_offset": [old.storage_offset(), state.storage_offset()],
              "num_slots": [old.shape[0], state.shape[0]]})
    buf["state"], buf["kv_epoch"] = state, _KV_EPOCH[0]
    _TABLE[0] = None   # the commit table embeds state pointers: rebuild it from the new view
    _C3B_TABLE[0] = None


def _kv_cache_initialized():
    """A new KV cache allocation: bindings and the layer -> group map belong to the old one. The
    record buffers stay with their layers; each one's next record call rebinds it (_rebind) and
    the group map is rebuilt from the new kv_cache_config (initialize_kv_cache hook)."""
    _KV_EPOCH[0] += 1
    _LAYER_GROUP.clear()
    _GROUPS_DONE[0] = False
    _TABLE[0] = None
    _C3B_TABLE[0] = None
    if _C3B and _C3B_STATE:
        c3b_reset()


def _buffers(state, T, HV, K, V):
    """The current layer's record buffers (allocated on its first record call), bound to `state`."""
    import torch
    layer = _CURRENT_LAYER[0]
    buf = _LAYERS.get(layer)
    if buf is not None:
        # T = 1 + num_speculative_blocks on both record paths, fixed per server. A second set for
        # another T would free this one while captured graphs keep writing it: fail closed.
        if buf["T"] != T:
            raise RuntimeError(f"gdn_rc: layer {layer!r} recorded with T={buf['T']}, now T={T}; "
                               "captured graphs still write the old record buffers")
        if buf["state"] is not state:
            _rebind(buf, layer, state)
        return buf
    n = _max_reqs()
    dev = state.device
    if _C3B:
        # D-030: rows keyed by request slot r (+ scratch row n); k/decay in two halves
        # [h * rows + r] (per-request parity), u single (per-tile read-then-write + barrier).
        # The prologue's write-back is exact only for an fp32 state.
        if state.dtype != torch.float32:
            raise RuntimeError(f"gdn_rc c3b: needs an fp32 GDN state, got {state.dtype}")
        if not _C3B_STATE:
            raise RuntimeError("gdn_rc c3b: global arrays not allocated (model state hook missing)")
        rows, halves, ndst = n + 1, 2, 1
    else:
        rows, halves, ndst = n, 1, n
    buf = {
        "T": T, "HV": HV, "K": K, "V": V, "state": state, "kv_epoch": _KV_EPOCH[0],
        "rec_u": torch.zeros(rows, T, HV, V, device=dev, dtype=torch.float32),
        "rec_k": torch.zeros(halves * rows, T, HV, K, device=dev, dtype=torch.float32),
        "rec_decay": torch.zeros(halves * rows, T, HV, device=dev, dtype=torch.float32),
        "src_slot": torch.full((rows,), -1, device=dev, dtype=torch.int64),
        "dst_slots": torch.zeros(ndst, T, device=dev, dtype=torch.int64),
        "req_row": torch.zeros(ndst, device=dev, dtype=torch.int64),
        "count": torch.zeros(1, device=dev, dtype=torch.int32),
    }
    if _C3B and _C3B_CHECK:
        buf["shadow"] = torch.zeros(_C3B_M, HV, V, K, device=dev, dtype=torch.float32)
    global _FLAGS
    if _FLAGS is None:
        _FLAGS = torch.zeros(64, device=dev, dtype=torch.int32)
    layer_id = len(_LAYERS)
    assert layer_id < 64
    buf["layer_id"] = layer_id
    buf["valid"] = _FLAGS[layer_id:layer_id + 1]
    # C-018 (review finding 1): never fall back to group 0. A buffer created after _layer_groups()
    # ran resolves its group by layer name here; an unknown layer is a bug.
    buf["group"] = _LAYER_GROUP.get(layer)
    if buf["group"] is None and _GROUPS_DONE[0]:
        raise RuntimeError(f"gdn_rc: new record buffer for layer {layer!r} has no mamba group")
    _STATS["buffers_per_layer"][str(layer)] = _STATS["buffers_per_layer"].get(str(layer), 0) + 1
    _LAYERS[layer] = buf
    _TABLE[0] = None          # C-008: buffer set changed -> rebuild the commit pointer table
    _C3B_TABLE[0] = None
    if len(_LAYERS) in (1, 2, 24) or len(_LAYERS) % 8 == 0:
        _log({"type": "gdn_rc_alloc", "n_layers": len(_LAYERS), "layer": str(layer), "T": T, "max_reqs": n,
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
    assert num_requests <= _max_reqs(), (num_requests, _MAX_REQS)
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
        state_indices.shape[1], scale, *_c3b_args(buf), T=T, H=H, HV=HV, K=K, V=V, BV=BV,
        WRITE_SUMSQ=True, SINGLE_SLOT=_SINGLE_SLOT, HAS_ROW_MAP=False,
        C3B=_C3B, USE_FMA=_COMMIT_FMA, num_warps=warps)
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
    assert num_requests <= _max_reqs(), (num_requests, _MAX_REQS)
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
        initial_state.stride(0), ssm_state_indices.stride(0), T, scale, *_c3b_args(buf),
        T=T, H=H, HV=HV, K=K, V=V, BV=BV, WRITE_SUMSQ=False, SINGLE_SLOT=_SINGLE_SLOT,
        HAS_ROW_MAP=True, C3B=_C3B, USE_FMA=_COMMIT_FMA, num_warps=4)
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
    for layer, buf in _LAYERS.items():
        g = _LAYER_GROUP.get(layer)
        if g is None:
            missing.append(str(layer))
        buf["group"] = g
    if missing:
        raise RuntimeError(f"gdn_rc: no mamba group for layers {missing[:3]} "
                           f"(known: {list(_LAYER_GROUP)[:3]}...)")
    _log({"type": "gdn_rc_layer_groups", "n_groups": len({b['group'] for b in _LAYERS.values()}),
          "n_layers": len(_LAYERS), "sample": {str(k): b["group"] for k, b in list(_LAYERS.items())[:3]}})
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
    """C-008: device table of per-layer raw addresses for commit_multi_kernel (rebuilt only when a
    record buffer is allocated or rebound: a few times at startup, once after extend_kv_cache)."""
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
    # No "layers_with_2_views" any more: one set per layer is structural now (rebinds reuse it, a T
    # change raises), so that count could not be anything but 0.
    _log({"type": "gdn_rc_commit_table", "layers": len(bufs), "single_align": single_align,
          "groups": sorted({b.get("group") for b in bufs}, key=str), "rebinds": _STATS["rebinds"]})
    return _TABLE[0][1:]


# R-067 (E2, docs/state_recovery_eval.md): diagnostic only, never in a delivered config. Every
# GDN_RC_DUMP_EVERY-th commit, before the kernel runs, copy for the first GDN_RC_DUMP_REQS spec
# requests of every recorded layer: S0 (the slot commit reads), the T records (u, k, decay) and
# num_sampled, to GDN_RC_DUMP_DIR/dump_<i>.pt; stop after GDN_RC_DUMP_MAX dumps. Read-only (it syncs).
_DUMP_DIR = os.environ.get("GDN_RC_DUMP_DIR") or None
_DUMP_EVERY = int(os.environ.get("GDN_RC_DUMP_EVERY") or 50)
_DUMP_REQS = int(os.environ.get("GDN_RC_DUMP_REQS") or 2)
_DUMP_MAX = int(os.environ.get("GDN_RC_DUMP_MAX") or 30)
_DUMP = {"calls": 0, "saved": 0}


def _maybe_dump(num_sampled):
    _DUMP["calls"] += 1
    if _DUMP["saved"] >= _DUMP_MAX or _DUMP["calls"] % max(_DUMP_EVERY, 1):
        return
    import torch
    layers = {}
    for name, buf in _LAYERS.items():
        if int(buf["valid"].item()) != 1:
            continue
        m = min(int(buf["count"].item()), _DUMP_REQS)
        src = buf["src_slot"][:m]
        keep = (src > 0).nonzero().flatten()
        if keep.numel() == 0:
            continue
        src = src[keep]
        rows = buf["req_row"][:m][keep]
        layers[str(name)] = {
            "S0": buf["state"][src].float().cpu(),            # [m, HV, V, K]
            "u": buf["rec_u"][keep].cpu(), "k": buf["rec_k"][keep].cpu(), "decay": buf["rec_decay"][keep].cpu(),
            "num_sampled": num_sampled[rows].to(torch.int64).cpu(), "src_slot": src.cpu()}
    if not layers:
        return
    os.makedirs(_DUMP_DIR, exist_ok=True)
    torch.save({"call": _DUMP["calls"], "layers": layers},
               os.path.join(_DUMP_DIR, f"dump_{_DUMP['saved']:03d}.pt"))
    _DUMP["saved"] += 1
    if _DUMP["saved"] in (1, _DUMP_MAX):
        _log({"type": "gdn_rc_dump", "saved": _DUMP["saved"], "call": _DUMP["calls"], "layers": len(layers)})


def commit_all(num_sampled, num_computed=None, idx_mapping=None, block_size=0, ctx=None):
    """Eager, after rejection sampling: write S_{num_sampled} into the slot the next step reads."""
    if not _LAYERS:
        return
    if _DUMP_DIR is not None and num_sampled.shape[0]:
        _maybe_dump(num_sampled)
    commit_kernel, commit_multi = _kernels()[1:3]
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


# --------------------------------------------------------------------------- C3b (D-030)

def _c3b_args(buf):
    """The record kernel's C3b arguments (dummies when C3b is off: the constexpr branch is dead)."""
    if not _C3B:
        d = buf["count"]
        return (d, d, d, d, d, 0, 0, 0)
    st = _C3B_STATE
    rows = buf["rec_u"].shape[0]
    return (st["req_key"], st["pend_n"], st["pend_h"], st["recorded"], st["rec_tokens"],
            rows * buf["T"] * buf["HV"] * buf["K"], rows * buf["T"] * buf["HV"], rows - 1)


def _c3b_check_config(model_state):
    """D-030 fail-closed list: only the tested deployment shape (one GPU, align mode, FCFS, no KV
    connector / replay SSM). Each excluded feature reads or reorders mamba state outside the
    lifecycle C3b's safety argument covers (docs/c3b_plan.md 2.5, red-team lifecycle #2/#4)."""
    vc = model_state.vllm_config
    pc, sc, cc = vc.parallel_config, vc.scheduler_config, vc.cache_config
    problems = []
    if not getattr(model_state, "_align_mode", False):
        problems.append("mamba_cache_mode must be 'align' (prefix caching on)")
    if (getattr(vc, "num_speculative_tokens", 0) or 0) <= 0:
        problems.append("speculative decoding must be on")
    for name in ("pipeline_parallel_size", "data_parallel_size", "tensor_parallel_size"):
        if (getattr(pc, name, 1) or 1) > 1:
            problems.append(f"{name} > 1")
    if getattr(pc, "enable_dbo", False):
        problems.append("DBO")
    if getattr(vc, "kv_transfer_config", None) is not None:
        problems.append("kv_transfer_config (KV connector)")
    if getattr(sc, "policy", "fcfs") != "fcfs":
        problems.append(f"scheduler policy {sc.policy!r} (only fcfs)")
    if getattr(cc, "use_replayssm", False) or getattr(model_state, "_use_flashinfer_replayssm", False):
        problems.append("ReplaySSM")
    if getattr(cc, "use_kda_recoverssm", False):
        problems.append("KDA RecoverSSM")
    # P0 model finding (gdn_state_recovery/c3b_ref.py): with a verify window longer than the mamba block one
    # step can cross two boundaries and only the last checkpoint gets written (today's commit too).
    mbs = getattr(cc, "mamba_block_size", None)
    k = getattr(vc, "num_speculative_tokens", 0) or 0
    if mbs is not None and mbs < 1 + k:
        problems.append(f"mamba_block_size {mbs} < 1 + num_speculative_tokens ({1 + k})")
    if problems:
        raise RuntimeError("gdn_rc c3b (GDN_RC_C3B=1) is unsupported here: " + "; ".join(problems))


def _c3b_alloc(nr, device):
    """Global C3b arrays, sized by max_num_seqs, allocated once with the model state (before the
    memory profile, KV sizing and any graph capture, so captured kernels see fixed addresses)."""
    import torch
    if _C3B_STATE:
        if _C3B_STATE["nr"] != nr:
            raise RuntimeError(f"gdn_rc c3b: arrays sized for {_C3B_STATE['nr']} requests, now {nr}")
        return
    zero = torch.zeros(nr + 2, dtype=torch.int32, device=device)   # recorded[nr+1] | ecount[1]
    _C3B_STATE.update(
        nr=nr,
        req_key=torch.full((nr,), -1, dtype=torch.int32, device=device),
        pend_n=torch.zeros(nr + 1, dtype=torch.int32, device=device),
        pend_h=torch.zeros(nr + 1, dtype=torch.int32, device=device),
        zero=zero, recorded=zero[:nr + 1], ecount=zero[nr + 1:nr + 2],
        rec_tokens=torch.zeros(nr + 1, dtype=torch.int32, device=device),
        elist_r=torch.zeros(nr, dtype=torch.int32, device=device),
        elist_n=torch.zeros(nr, dtype=torch.int32, device=device),
        stats=torch.zeros(16, dtype=torch.int64, device=device),
        armed=torch.zeros(_C3B_M, dtype=torch.int32, device=device))
    _log({"type": "gdn_rc_c3b_alloc", "max_reqs": nr, "check": _C3B_CHECK, "min_r": _C3B_MIN_R,
          "margin": _C3B_MARGIN})


def c3b_stage(idx_mapping, num_reqs):
    """C-026: stage req_key for a real step and zero recorded + the eager count, one launch."""
    import triton
    st = _C3B_STATE
    nr, nz = st["nr"], st["zero"].numel()
    stage = _kernels()[6]
    stage[(triton.cdiv(max(nr, nz), 1024),)](idx_mapping, st["req_key"], st["zero"], num_reqs, nr, nz,
                                             BLOCK=1024, num_warps=4)


def c3b_reset():
    """New KV cache allocation: no request owns any state; drop all pending (I3)."""
    st = _C3B_STATE
    st["pend_n"].zero_()
    st["pend_h"].zero_()
    st["armed"].zero_()
    st["zero"].zero_()
    st["req_key"].fill_(-1)
    _C3B_FLAGS["book_due"] = False
    _C3B_FLAGS["real_step"] = False


def _c3b_table():
    """Per-layer raw addresses for the eager / shadow kernels: [state, rec_u, rec_k, rec_decay,
    src_slot, stride_state_slot, group, shadow]. Invalidated wherever _TABLE is."""
    import torch
    import triton.language as tl
    key = len(_LAYERS)
    if _C3B_TABLE[0] is not None and _C3B_TABLE[0][0] == key:
        return _C3B_TABLE[0][1:]
    bufs = list(_LAYERS.values())
    shape = {(b["T"], b["HV"], b["K"], b["V"], b["rec_u"].shape[0]) for b in bufs}
    dts = {b["state"].dtype for b in bufs}
    assert len(shape) == 1 and len(dts) == 1, (shape, dts)
    rows = [[b["state"].data_ptr(), b["rec_u"].data_ptr(), b["rec_k"].data_ptr(), b["rec_decay"].data_ptr(),
             b["src_slot"].data_ptr(), b["state"].stride(0), _group_of(b),
             b["shadow"].data_ptr() if "shadow" in b else 0] for b in bufs]
    tab = torch.tensor(rows, dtype=torch.int64).to(bufs[0]["state"].device)
    sdt = {torch.bfloat16: tl.bfloat16, torch.float16: tl.float16, torch.float32: tl.float32}[dts.pop()]
    _C3B_TABLE[0] = (key, tab, shape.pop(), sdt)
    _log({"type": "gdn_rc_c3b_table", "layers": len(bufs), "groups": sorted({b.get("group") for b in bufs}, key=str)})
    return _C3B_TABLE[0][1:]


def c3b_stats():
    """Host copy of the C3b counters (syncs)."""
    vals = _C3B_STATE["stats"].tolist()
    return dict(zip(_C3B_STAT_NAMES, vals[:len(_C3B_STAT_NAMES)]))


def _c3b_report():
    s = c3b_stats()
    rec = max(s["recorded"], 1)
    _log({"type": "gdn_rc_c3b_stats", "steps": _C3B_FLAGS["steps"], **s,
          "eager_frac": round(s["eager"] / rec, 5), "eager_boundary_frac": round(s["eager_boundary"] / rec, 5)})
    bad = {k: s[k] for k in ("err_nonrec", "err_n", "shadow_mismatch") if s[k]}
    if bad:
        raise RuntimeError(f"gdn_rc c3b: invariant violation {bad} (see gdn_rc_c3b_stats)")


def c3b_postprocess(model_state, idx_mapping, num_sampled, num_computed):
    """D-030, replaces commit_all: shadow compare -> bookkeeping -> eager commit of crossing rows
    -> shadow arm. Runs once per real step after sampling (post_update already advanced
    num_computed), before upstream's postprocess (num_accepted scatter, conv-only align copy)."""
    if isinstance(num_sampled, int):
        raise RuntimeError("gdn_rc c3b: integer num_sampled (pipeline parallel) is unsupported")
    R = idx_mapping.shape[0]
    if R == 0 or not _LAYERS:
        _C3B_FLAGS["book_due"] = False
        return
    ctx = getattr(model_state, "_mamba_ctx", None)
    if not _layer_groups(ctx):
        raise RuntimeError("gdn_rc c3b: needs an initialised mamba GPU context (align mode)")
    book, eager, shadow = _kernels()[3:6]
    st = _C3B_STATE
    tab, (T, HV, K, V, rows), sdt = _c3b_table()
    half_k, half_d = rows * T * HV * K, rows * T * HV
    L = len(_LAYERS)
    bs = int(ctx.block_size)
    top = st["nr"] - 1                                    # shadow-checked slots: top, top-1, ..., top-M+1
    if _C3B_CHECK:
        shadow[(V // 32, _C3B_M, L * HV)](
            tab, st["recorded"], st["armed"], st["pend_n"], st["pend_h"], st["stats"], half_k, half_d, top,
            T=T, HV=HV, K=K, V=V, BV=32, NF=8, STATE_DT=sdt, USE_FMA=_COMMIT_FMA, ARM=False, num_warps=4)
    book[(R,)](idx_mapping, num_sampled, num_computed, st["recorded"], st["rec_tokens"], st["pend_n"],
               st["pend_h"], st["elist_r"], st["elist_n"], st["ecount"], st["stats"], st["armed"],
               bs, _C3B_MARGIN, 1 if R < _C3B_MIN_R else 0, _C3B_M if _C3B_CHECK else 0, top)
    g = min(R, _C3B_EAGER_G)
    eager[(V // 32, g, L * HV)](
        tab, st["elist_r"], st["elist_n"], st["ecount"], st["pend_h"], num_computed, bs,
        ctx.block_table_ptrs, int(ctx.block_table_stride_req), half_k, half_d, g,
        T=T, HV=HV, K=K, V=V, BV=32, NF=8, STATE_DT=sdt, USE_FMA=_COMMIT_FMA, num_warps=4)
    if _C3B_CHECK and _C3B_FLAGS["steps"] % _C3B_CHECK == 0:
        shadow[(V // 32, _C3B_M, L * HV)](
            tab, st["recorded"], st["armed"], st["pend_n"], st["pend_h"], st["stats"], half_k, half_d, top,
            T=T, HV=HV, K=K, V=V, BV=32, NF=8, STATE_DT=sdt, USE_FMA=_COMMIT_FMA, ARM=True, num_warps=4)
    _C3B_FLAGS["book_due"] = False
    _C3B_FLAGS["steps"] += 1
    s = _C3B_FLAGS["steps"]
    if s in (1, 100) or s % 250 == 0:
        _c3b_report()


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
        if _C3B and _C3B_STATE:
            if _C3B_FLAGS["book_due"]:
                # R-069h4: surface what the guard would mask. A pending asynchronous CUDA error (e.g.
                # from a kernel of the previous step) only appears at a sync; the previous
                # sample_tokens' own exception was logged by the sample_tokens wrapper below.
                import torch
                try:
                    torch.cuda.synchronize()
                    pending = None
                except BaseException as e:  # noqa: BLE001 - diagnostic, re-raised below
                    pending = repr(e)[:2000]
                _log({"type": "gdn_rc_c3b_guard", "pending_cuda_error": pending,
                      "last_sample_tokens_exception": _C3B_FLAGS.get("last_sample_exc"),
                      "steps": _C3B_FLAGS["steps"]})
                # I4: the prologue's write-back is not idempotent; a forward whose bookkeeping
                # never ran would apply the same pending twice.
                # Seen in R-068n2: under async scheduling the engine submits execute_model(t+1) before
                # it waits on sample_tokens(t)'s future, so an exception inside sample_tokens(t)
                # (e.g. the lm_head-logits OOM of R-068n1) surfaces here first and masks the original.
                raise RuntimeError("gdn_rc c3b: the previous real forward's bookkeeping did not run "
                                   "(postprocess_state was skipped: most likely sample_tokens of the previous "
                                   "step raised, e.g. an OOM, and the engine has not reported it yet)")
            # C-026: recorded[] and the eager count are zeroed by c3b_stage in preprocess_state (real
            # steps only); dummy / capture forwards write only the scratch row (req_key = -1).
        return orig(self, *args, **kwargs)

    cls.execute_model = execute_model

    if _C3B:
        orig_sample = cls.sample_tokens

        def sample_tokens(self, *args, **kwargs):
            # Diagnostic (R-069h4): under async scheduling this exception is stored in a future and
            # the next execute_model (our book_due guard) raises first, masking it. Log, re-raise.
            try:
                return orig_sample(self, *args, **kwargs)
            except BaseException as e:
                import traceback
                _C3B_FLAGS["last_sample_exc"] = repr(e)[:2000]
                _log({"type": "gdn_rc_sample_tokens_exception", "error": repr(e)[:2000],
                      "traceback": traceback.format_exc()[-4000:]})
                raise

        cls.sample_tokens = sample_tokens

        orig_add_reqs = cls.add_requests

        def add_requests(self, scheduler_output):
            # Streaming-input re-add removes and re-adds a LIVE request (model_runner.py:1284-1291):
            # its running block holds S0 + pending, which the re-add would drop. Fail closed.
            for nrd in scheduler_output.scheduled_new_reqs:
                if nrd.req_id in self.req_states.req_id_to_index:
                    raise RuntimeError(f"gdn_rc c3b: streaming re-add of live request {nrd.req_id!r} "
                                       "is unsupported")
            return orig_add_reqs(self, scheduler_output)

        cls.add_requests = add_requests


def _patch_model_state(mod):
    """Commit at the very start of MambaHybridModelState.postprocess_state.

    R-013b/f: in mamba "align" mode (prefix caching), postprocess_state runs
    run_fused_postprocess_align, which copies the accepted running state into the new block
    when a step crosses a block boundary. Committing later (prepare_propose) let that copy
    read a stale slot (2/200 GSM8K outputs diverged, only past ~576 tokens). Kimi's
    RecoverSSM commits at this same point.

    Also hooked: __init__ fixes the record rows (max_num_seqs); initialize_kv_cache starts a new
    KV cache epoch (C-018) and, in align mode, maps layers to mamba groups (C-007)."""
    if not _ENABLED:
        return
    cls = mod.MambaHybridModelState
    orig = cls.postprocess_state

    def postprocess_state(self, idx_mapping, num_sampled, num_computed_tokens=None):
        if _SINGLE_SLOT and not _SINGLE_SLOT_ALIGN and getattr(self, "_align_mode", False):
            raise RuntimeError("GDN_RC_SINGLE_SLOT=1 in align mode (prefix caching on) also needs "
                               "GDN_RC_SINGLE_SLOT_ALIGN=1 (C-007), or --no-enable-prefix-caching")
        if _C3B:
            c3b_postprocess(self, idx_mapping, num_sampled, num_computed_tokens)
        elif not isinstance(num_sampled, int):
            bs = 0
            if getattr(self, "_align_mode", False) and getattr(self, "_mamba_ctx", None) is not None:
                bs = int(self._mamba_ctx.block_size)
            commit_all(num_sampled, num_computed_tokens, idx_mapping, bs,
                       getattr(self, "_mamba_ctx", None))
        return orig(self, idx_mapping, num_sampled, num_computed_tokens)

    cls.postprocess_state = postprocess_state

    orig_state_init = cls.__init__

    def __init__(self, *args, **kwargs):
        orig_state_init(self, *args, **kwargs)
        # ModelState.__init__: max_num_reqs = scheduler_config.max_num_seqs, the batch bound every
        # per-request buffer of the runner is sized with; it bounds the record rows too.
        _set_max_reqs(int(self.max_num_reqs), "scheduler_config.max_num_seqs")
        if _C3B:
            _c3b_check_config(self)
            _c3b_alloc(int(self.max_num_reqs), self.device)

    cls.__init__ = __init__

    if _C3B:
        orig_add = cls.add_request

        def add_request(self, req_index, new_req_data):
            orig_add(self, req_index, new_req_data)
            # I3: a (re)assigned slot starts from a committed state (prefill / resumed prefix
            # hit); any pending of its previous owner is dropped. GPU ops in stream order before
            # this step's forward (upstream resets num_accepted the same way).
            _C3B_STATE["pend_n"][req_index].fill_(0)
            nr = _C3B_STATE["nr"]
            if req_index >= nr - _C3B_M:                   # a shadow-checked slot (the top M)
                _C3B_STATE["armed"][nr - 1 - req_index].fill_(0)

        cls.add_request = add_request

        orig_pre = cls.preprocess_state

        def preprocess_state(self, input_batch, block_tables, kv_cache_config, num_computed_tokens):
            # Real batches only (model_runner.py:1918-1937), before prepare_attn and the forward:
            # stage batch row -> request slot where the captured record kernels read it.
            c3b_stage(input_batch.idx_mapping, input_batch.num_reqs)   # C-026: also zeroes recorded
            _C3B_FLAGS["real_step"] = True
            _C3B_FLAGS["book_due"] = True
            return orig_pre(self, input_batch, block_tables, kv_cache_config, num_computed_tokens)

        cls.preprocess_state = preprocess_state

        orig_prep_attn = cls.prepare_attn

        def prepare_attn(self, *args, **kwargs):
            for_capture = kwargs.get("for_capture", args[6] if len(args) > 6 else False)
            if _C3B_FLAGS["real_step"] and not for_capture:
                _C3B_FLAGS["real_step"] = False
            else:
                # Capture, warmup / profile dummies (InputBatch.make_dummy's idx_mapping is an
                # arange over REAL slots): no row owns a request -> prologue off, scratch row.
                _C3B_FLAGS["real_step"] = False
                _C3B_STATE["req_key"].fill_(-1)
            return orig_prep_attn(self, *args, **kwargs)

        cls.prepare_attn = prepare_attn

    orig_init = cls.initialize_kv_cache

    def initialize_kv_cache(self, kv_cache_config, block_tables):
        orig_init(self, kv_cache_config, block_tables)
        _kv_cache_initialized()
        if _SINGLE_SLOT_ALIGN:
            gids = getattr(self, "_mamba_group_ids", None) or []
            for gi, gid in enumerate(gids):
                for name in kv_cache_config.kv_cache_groups[gid].layer_names:
                    _LAYER_GROUP[name] = gi
            _log({"type": "gdn_rc_group_map", "n_mamba_groups": len(gids), "n_layers": len(_LAYER_GROUP),
                  "kv_epoch": _KV_EPOCH[0]})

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
