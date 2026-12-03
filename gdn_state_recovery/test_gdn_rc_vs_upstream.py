"""C-004/C-005 unit test inside the vLLM image: record+commit vs upstream Triton GDN kernels.

Paths:  "fused" = fused_gdn_decode_post_conv_mtp_triton (pure-decode spec steps),
        "mixed" = fused_sigmoid_gating_delta_rule_update with spec indices (mixed batches).
Modes:  multi-slot (C-004: 1+k slots per request, upstream layout) and
        single-slot (C-005: one slot per request = column 0, columns 1.. are NULL; commit in place).

Realistic layout: state [slots, HV, V, K]; each request has T = 1+k slots in state_indices,
reads its start state from slot state_indices[n, accepted-1] and (upstream) writes the state
after token t into state_indices[n, t]. We check, for random per-request accept counts:
  * `out` (post gated-RMSNorm, bf16) is bitwise equal to upstream,
  * after commit(num_sampled), slot state_indices[n, num_sampled-1] is bitwise equal to what
    upstream wrote there, and
  * every slot we were not supposed to touch is unchanged.
"""
import json
import os
import sys

import torch

os.environ["GDN_RECORD_COMMIT"] = "1"
sys.path.insert(0, "/opt/patches")
import gdn_record_commit as rc  # noqa: E402
from vllm.third_party.flash_linear_attention.ops.fused_gdn_decode_post_conv_mtp import (  # noqa: E402
    fused_gdn_decode_post_conv_mtp_triton as upstream)
from vllm.third_party.flash_linear_attention.ops.fused_sigmoid_gating import (  # noqa: E402
    fused_sigmoid_gating_delta_rule_update as upstream_mixed)


def case(R=6, T=9, H=16, HV=32, K=128, V=128, seed=0, path="fused", single=False, extra=0,
         boundary=False, varlen=False):
    """extra > 0 (R-016 regression): the batch has `extra` non-spec rows interleaved with the R
    spec rows (num_sampled covers all R+extra rows), and the record buffers hold STALE rows from
    an earlier, larger step that point at live slots. Commit must touch only the R owners."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    dev = "cuda"
    n_slots = 1 + (R + extra) * T + R + 4  # upstream slots + R fresh single-slot slots (+ stale room)
    state = (torch.randn(n_slots, HV, V, K, generator=g, device=dev) * 0.1)
    perm = torch.randperm(n_slots - 1, generator=g, device=dev) + 1   # slot 0 = null
    state_indices = perm[: R * T].view(R, T).to(torch.int32).contiguous()
    own = perm[R * T: R * T + R].to(torch.int32)                      # single-slot owners
    accepted = torch.randint(1, T + 1, (R,), generator=g, device=dev, dtype=torch.int32)
    if varlen:
        lens = torch.randint(1, T + 1, (R,), generator=g, device=dev, dtype=torch.int32)
    else:
        lens = torch.full((R,), T, device=dev, dtype=torch.int32)
    cu = torch.zeros(R + 1, device=dev, dtype=torch.int32)
    cu[1:] = torch.cumsum(lens, 0)
    NT = int(cu[-1])
    mixed = torch.randn(NT, 2 * H * K + HV * V, generator=g, device=dev).to(torch.bfloat16)
    a = torch.randn(NT, HV, generator=g, device=dev).to(torch.bfloat16)
    b = torch.randn(NT, HV, generator=g, device=dev).to(torch.bfloat16)
    A_log = torch.randn(HV, generator=g, device=dev) * 0.5
    dt_bias = torch.randn(HV, generator=g, device=dev) * 0.5
    gate = torch.randn(NT, HV, V, generator=g, device=dev).to(torch.bfloat16)
    w = torch.rand(V, generator=g, device=dev).to(torch.bfloat16)
    rows = torch.arange(R, device=dev)

    # ---- upstream reference (always the multi-slot layout) ----
    st_up = state.clone()
    if path == "fused":
        kw = dict(mixed_qkv=mixed, a=a, b=b, A_log=A_log, dt_bias=dt_bias,
                  cu_seqlens=cu, num_accepted_tokens=accepted, output_gate=gate, norm_weight=w,
                  scale=K ** -0.5, norm_eps=1e-6, output_gate_activation="silu")
        out_up = torch.empty(NT, HV, V, device=dev, dtype=torch.bfloat16)
        upstream(state=st_up, out=out_up, state_indices=state_indices, **kw)
    else:
        q, k, v = (x.reshape(1, NT, -1, d).contiguous() for x, d in zip(
            torch.split(mixed, [H * K, H * K, HV * V], dim=-1), (K, K, V)))
        kw = dict(A_log=A_log, a=a, b=b, dt_bias=dt_bias, q=q, k=k, v=v, cu_seqlens=cu,
                  num_accepted_tokens=accepted)
        out_up, _ = upstream_mixed(initial_state=st_up, inplace_final_state=True,
                                   ssm_state_indices=state_indices, use_qk_l2norm_in_kernel=True, **kw)

    # ---- ours ----
    st_rc = state.clone()
    if single:
        idx = torch.zeros_like(state_indices)
        idx[:, 0] = own
        st_rc[own.long()] = state[state_indices[rows, accepted.long() - 1].long()]   # "the" slot
    else:
        idx = state_indices
    rc._LAYERS.clear()
    rc._FLAGS = None
    rc._SINGLE_SLOT = single
    spec_rows = torch.arange(R, device=dev)
    if extra:
        # stale step: R+extra requests whose slots are live slots of THIS test
        Rs = R + extra
        live = torch.randperm(n_slots - 1, generator=g, device=dev)[: Rs * T] + 1
        if Rs * T > n_slots - 1:
            raise ValueError("too few slots")
        idx_s = live.view(Rs, T).to(torch.int32)
        cu_s = torch.arange(0, (Rs + 1) * T, T, device=dev, dtype=torch.int32)
        mk = lambda d: torch.randn(1, Rs * T, d[0], d[1], generator=g, device=dev).to(torch.bfloat16)
        rc.record_mixed(A_log=A_log, a=torch.randn(Rs * T, HV, generator=g, device=dev).to(torch.bfloat16),
                        b=torch.randn(Rs * T, HV, generator=g, device=dev).to(torch.bfloat16), dt_bias=dt_bias,
                        q=mk((H, K)), k=mk((H, K)), v=mk((HV, V)), initial_state=st_rc, cu_seqlens=cu_s,
                        ssm_state_indices=idx_s, num_accepted_tokens=torch.ones(Rs, device=dev, dtype=torch.int32),
                        spec_rows=torch.arange(Rs, device=dev))
        spec_rows = torch.randperm(R + extra, generator=g, device=dev)[:R].sort().values
    before = st_rc.clone()
    if path == "fused":
        out_rc = torch.empty_like(out_up)
        rc.record_verify(state=st_rc, out=out_rc, state_indices=idx, **kw)
    else:
        out_rc, _ = rc.record_mixed(initial_state=st_rc, ssm_state_indices=idx, spec_rows=spec_rows, **kw)
    unchanged_after_record = bool(torch.equal(st_rc, before))
    num_sampled = torch.randint(1, T + 1, (R,), generator=g, device=dev, dtype=torch.int32)
    if varlen:
        num_sampled = ((torch.rand(R, generator=g, device=dev) * lens).long() + 1).to(torch.int32)
    if boundary:   # R-021e: align-mode block boundary inside the accepted run
        bs = 64
        num_sampled = torch.randint(2, T + 1, (R,), generator=g, device=dev, dtype=torch.int32)
        bias_t = (torch.rand(R, generator=g, device=dev) * (num_sampled - 1).float()).long()  # [0, n-2]
        aligned = 64 * torch.randint(1, 50, (R,), generator=g, device=dev)
        new_computed = (aligned - bias_t + num_sampled.long() - 1).to(torch.int32)
        idx_map = torch.randperm(R, generator=g, device=dev).to(torch.int32)    # batch row -> req slot
        nc = torch.zeros(R, device=dev, dtype=torch.int32)
        nc[idx_map.long()] = new_computed
        rc.commit_all(num_sampled, nc, idx_map, bs)
        torch.cuda.synchronize()
        bcol = state_indices[rows, bias_t].long()
        b_ok = [bool(torch.equal(st_rc[d], st_up[d])) for d in bcol.tolist()]
    elif extra:   # batch-ordered num_sampled; non-spec rows get junk values (1..T)
        full = torch.randint(1, T + 1, (R + extra,), generator=g, device=dev, dtype=torch.int32)
        full[spec_rows] = num_sampled
        rc.commit_all(full)
    else:
        rc.commit_all(num_sampled)
    torch.cuda.synchronize()
    want = state_indices[rows, num_sampled.long() - 1].long()      # where upstream put S_n
    got = own.long() if single else want
    dst_equal = [bool(torch.equal(st_rc[d], st_up[u])) for d, u in zip(got.tolist(), want.tolist())]
    dst_maxerr = max((st_rc[d] - st_up[u]).abs().max().item() for d, u in zip(got.tolist(), want.tolist()))
    touched = set(got.tolist()) | (set(bcol.tolist()) if boundary else set())
    others = [i for i in range(n_slots) if i not in touched]
    return {"path": path, "single_slot": single, "R": R, "T": T, "extra": extra, "varlen": varlen,
            "out_bitwise_equal": bool(torch.equal(out_rc, out_up)),
            "out_maxerr": (out_rc.float() - out_up.float()).abs().max().item(),
            "state_untouched_by_record": unchanged_after_record,
            "committed_slot_bitwise_equal": dst_equal + (b_ok if boundary else []),
            "committed_slot_maxerr": dst_maxerr,
            "other_slots_untouched": bool(torch.equal(st_rc[others], before[others]))}


def case_layers(L=3, R=6, T=9, H=16, HV=32, K=128, V=128, seed=0, path="fused", single=False,
                varlen=False, batched=True):
    """C-008: L GDN layers (distinct state tensors + record buffers, keyed by layer name), each
    recorded in turn as in one vLLM step, then ONE commit_all. Checks every layer against
    upstream and that no other slot of any layer moved."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    dev = "cuda"
    rc._LAYERS.clear()
    rc._FLAGS = None
    rc._TABLE[0] = None
    rc._SINGLE_SLOT = single
    rc._COMMIT_BATCHED = batched
    rc._COMMIT_BATCH_MAX_R = 1 << 30   # C-008b: exercise the batched kernel at every R
    n_slots = 1 + R * T + R + 4
    perm = torch.randperm(n_slots - 1, generator=g, device=dev) + 1
    state_indices = perm[: R * T].view(R, T).to(torch.int32).contiguous()
    own = perm[R * T: R * T + R].to(torch.int32)
    accepted = torch.randint(1, T + 1, (R,), generator=g, device=dev, dtype=torch.int32)
    lens = (torch.randint(1, T + 1, (R,), generator=g, device=dev, dtype=torch.int32) if varlen
            else torch.full((R,), T, device=dev, dtype=torch.int32))
    cu = torch.zeros(R + 1, device=dev, dtype=torch.int32)
    cu[1:] = torch.cumsum(lens, 0)
    NT = int(cu[-1])
    rows = torch.arange(R, device=dev)
    idx = state_indices
    if single:
        idx = torch.zeros_like(state_indices)
        idx[:, 0] = own
    per = []
    for l in range(L):
        state = torch.randn(n_slots, HV, V, K, generator=g, device=dev) * 0.1
        mixed = torch.randn(NT, 2 * H * K + HV * V, generator=g, device=dev).to(torch.bfloat16)
        a = torch.randn(NT, HV, generator=g, device=dev).to(torch.bfloat16)
        b = torch.randn(NT, HV, generator=g, device=dev).to(torch.bfloat16)
        A_log = torch.randn(HV, generator=g, device=dev) * 0.5
        dt_bias = torch.randn(HV, generator=g, device=dev) * 0.5
        st_up = state.clone()
        st_rc = state.clone()
        if single:
            st_rc[own.long()] = state[state_indices[rows, accepted.long() - 1].long()]
        rc._CURRENT_LAYER[0] = f"layers.{l}.linear_attn"
        if path == "fused":
            gate = torch.randn(NT, HV, V, generator=g, device=dev).to(torch.bfloat16)
            w = torch.rand(V, generator=g, device=dev).to(torch.bfloat16)
            kw = dict(mixed_qkv=mixed, a=a, b=b, A_log=A_log, dt_bias=dt_bias, cu_seqlens=cu,
                      num_accepted_tokens=accepted, output_gate=gate, norm_weight=w,
                      scale=K ** -0.5, norm_eps=1e-6, output_gate_activation="silu")
            out_up = torch.empty(NT, HV, V, device=dev, dtype=torch.bfloat16)
            upstream(state=st_up, out=out_up, state_indices=state_indices, **kw)
            before = st_rc.clone()
            out_rc = torch.empty_like(out_up)
            rc.record_verify(state=st_rc, out=out_rc, state_indices=idx, **kw)
        else:
            q, k, v = (x.reshape(1, NT, -1, d).contiguous() for x, d in zip(
                torch.split(mixed, [H * K, H * K, HV * V], dim=-1), (K, K, V)))
            kw = dict(A_log=A_log, a=a, b=b, dt_bias=dt_bias, q=q, k=k, v=v, cu_seqlens=cu,
                      num_accepted_tokens=accepted)
            out_up, _ = upstream_mixed(initial_state=st_up, inplace_final_state=True,
                                       ssm_state_indices=state_indices, use_qk_l2norm_in_kernel=True, **kw)
            before = st_rc.clone()
            out_rc, _ = rc.record_mixed(initial_state=st_rc, ssm_state_indices=idx, spec_rows=rows, **kw)
        per.append((st_up, st_rc, before, bool(torch.equal(out_rc, out_up))))
    rc._CURRENT_LAYER[0] = None
    num_sampled = ((torch.rand(R, generator=g, device=dev) * lens).long() + 1).to(torch.int32)
    rc.commit_all(num_sampled)
    torch.cuda.synchronize()
    want = state_indices[rows, num_sampled.long() - 1].long()
    got = own.long() if single else want
    others = [i for i in range(n_slots) if i not in set(got.tolist())]
    ok_dst, ok_other, ok_out = [], [], []
    for st_up, st_rc, before, out_eq in per:
        ok_out.append(out_eq)
        ok_dst.append(all(bool(torch.equal(st_rc[d], st_up[u])) for d, u in zip(got.tolist(), want.tolist())))
        ok_other.append(bool(torch.equal(st_rc[others], before[others])))
    return {"layers": L, "path": path, "single_slot": single, "varlen": varlen, "batched": batched,
            "R": R, "T": T, "n_buffers": len(rc._LAYERS), "out_bitwise_equal": all(ok_out),
            "committed_all_bitwise": all(ok_dst), "other_slots_untouched": all(ok_other)}


if __name__ == "__main__":
    out = {}
    ok = True
    for fma in (True, False):
        rc._COMMIT_FMA = fma
        rows = []
        for path in ("fused", "mixed"):
            for single in (False, True):
                cases = [(6, 9, 0, 0), (33, 9, 1, 0), (3, 17, 2, 0), (200, 9, 3, 0)]
                if path == "mixed":
                    cases += [(6, 9, 4, 5), (40, 9, 5, 24), (3, 17, 6, 7)]
                cases = [(R, T, sd, ex, False, False) for R, T, sd, ex in cases]
                if not single:     # align mode is multi-slot only (C-004 layout)
                    cases += [(6, 9, 7, 0, True, False), (64, 9, 8, 0, True, False), (5, 17, 9, 0, True, False)]
                # R-027: variable verify length per request (adaptive verification)
                cases += [(7, 9, 10, 0, False, True), (128, 9, 11, 0, False, True), (4, 17, 12, 0, False, True)]
                for R, T, seed, extra, bnd, vl in cases:
                    r = case(R=R, T=T, seed=seed, path=path, single=single, extra=extra, boundary=bnd, varlen=vl)
                    row = {"boundary": bnd}
                    row.update({k: r[k] for k in ("path", "single_slot", "R", "T", "extra", "varlen", "out_bitwise_equal",
                                             "state_untouched_by_record", "other_slots_untouched",
                                             "committed_slot_maxerr")})
                    row["committed_all_bitwise"] = all(r["committed_slot_bitwise_equal"])
                    rows.append(row)
                    if fma:
                        ok &= all(row[k] for k in ("out_bitwise_equal", "state_untouched_by_record",
                                                   "other_slots_untouched", "committed_all_bitwise"))
        out[f"commit_fma={fma}"] = rows
    out["ALL_PASS_fma"] = ok
    # C-008: multi-layer, one commit launch (batched) vs the per-layer loop
    rc._COMMIT_FMA = True
    ml = []
    for batched in (True, False):
        for path in ("fused", "mixed"):
            for single in (False, True):
                for L, R, T, seed, vl in ((3, 6, 9, 20, False), (5, 64, 9, 21, True), (2, 3, 17, 22, True)):
                    r = case_layers(L=L, R=R, T=T, seed=seed, path=path, single=single, varlen=vl, batched=batched)
                    ml.append(r)
                    ok &= r["out_bitwise_equal"] and r["committed_all_bitwise"] and r["other_slots_untouched"]
    out["multi_layer"] = ml
    out["ALL_PASS"] = ok
    print(json.dumps(out, indent=1))
    if not (ok and out["ALL_PASS_fma"]):   # review finding 3: a failure must fail the process
        raise SystemExit(f"FAIL: ALL_PASS={ok} ALL_PASS_fma={out['ALL_PASS_fma']}")
