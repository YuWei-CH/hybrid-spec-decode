"""P1-B (self_review OM-7): bitwise test of the single-slot + align-mode commit (C-007), the path
every delivered rc1 config takes, against upstream's per-token GDN states.

Gaps of test_gdn_rc_vs_upstream.py / test_c018_align_groups.py covered here:
  * the SINGLE_ALIGN commit (commit_all with a mamba ctx): boundary state straight into the
    checkpoint block bt[req, aligned/bs - 1], final state into the running block;
  * every boundary bias b in [-1, n-1] for every accepted count n, incl. a verified window ending
    exactly on a block boundary (b = n-1), both when the running block is the checkpoint block
    (ck == dst) and when the scheduled window reaches into the next block (ck != dst);
  * 3 KV groups with their own block tables (2 layers share one), and a NULL checkpoint block;
  * varlen verification (scheduled_len < T), mixed batches with residual non-spec rows, stale
    record rows of an earlier larger step, CUDA-graph padding rows;
  * production-like state views: ssm state inside a padded page (stride(0) != HV*V*K);
  * C-018: record kernels captured in a CUDA graph through the pre-extension view, the first eager
    step after extend_kv_cache arriving with a rebuilt view of the same bytes (new storage,
    storage_offset and block count) -> both must use the layer's one record buffer;
  * C-018 across a NEW KV cache allocation (initialize_kv_cache -> _kv_cache_initialized): a step
    recorded and committed through other bytes under another layer -> group map (which builds the
    commit table and resolves the groups), then the real step through the new state -> the layer
    rebinds its one record buffer, the commit writes the new state through the new groups, and the
    old bytes stay untouched (a stale commit table or group would write them instead).
dst and ck are not sampled: they follow from (num_computed, scheduled_len, n, block_size) through
upstream's formulas -- running column (seq_len - 1) // bs (mamba_get_block_table_tensor), boundary
aligned = (new_computed // bs) * bs, bias = aligned - (new_computed - n + 1), checkpoint column
aligned // bs - 1 (mamba_state_copy_boundary) -- and every check is torch.equal on whole tensors.
Run (a new run id: gdn_rc_unit_test writes <run id>/manifest.json and unit_test.txt):
  modal run infra/modal_app.py::gdn_rc_unit_test --run-id <new id> --script test_gdn_rc_single_align.py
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
from vllm.third_party.flash_linear_attention.ops.fused_gdn_decode_post_conv_mtp import (  # noqa: E402
    fused_gdn_decode_post_conv_mtp_triton as upstream)
from vllm.third_party.flash_linear_attention.ops.fused_sigmoid_gating import (  # noqa: E402
    fused_sigmoid_gating_delta_rule_update as upstream_mixed)

H, HV, K, V = 16, 32, 128, 128           # Qwen3.5-4B GDN layer
PAGE_OFF = 12288                         # ssm state offset in a page (the conv state comes first)
PAGE = PAGE_OFF + HV * V * K + 1024      # padded page -> state.stride(0) != HV*V*K, as in vLLM
GROUPS = (0, 1, 2, 1)                    # layer -> mamba group; layers 1 and 3 share group 1
NULL_CK_GROUP = 1
MAX_REQS = 64
COVER = dict.fromkeys(("bias_none", "bias_inside", "bias_last_ck_ne_dst", "ck_eq_dst", "ck_null",
                       "varlen_rows", "residual_rows", "stale_rows", "pad_rows", "rebinds", "new_kv_rebinds"), 0)


def boundary(C, L, n, bs):
    """Upstream formulas for a request with C computed tokens, L scheduled (verified) tokens and
    n sampled ones: running-block column, boundary bias (-1 = none) and checkpoint column."""
    dcol = max((C + L - 1) // bs, 0)
    new_computed = C + n
    running = new_computed - n + 1
    aligned = (new_computed // bs) * bs
    bias = aligned - running if aligned >= running else -1
    return dcol, bias, max(aligned // bs - 1, 0)


def plan_rows(pairs, T, bs, varlen, rnd):
    """One spec row per (n, b): pick L and C so that upstream's formulas yield bias == b."""
    rows = []
    for j, (n, b) in enumerate(pairs):
        L = (n if j % 2 == 0 else rnd.randint(n, T)) if varlen else T
        if b >= 0:
            C = rnd.randint(1, 6) * bs - 1 - b                       # C + 1 + b is a boundary
        else:
            C = rnd.randint(0, 6) * bs + rnd.randint(0, bs - 1 - n)  # none in [C + 1, C + n]
        dcol, bias, ccol = boundary(C, L, n, bs)
        assert bias == b and dcol - 2 <= ccol <= dcol, (C, L, n, b, bs, dcol, bias, ccol)
        rows.append({"L": L, "n": n, "b": b, "C": C, "dcol": dcol, "ccol": ccol})
    return rows


def block_tables(rows, req_of_row, res, n_req_slots, W, n_groups):
    """Per group a [n_req_slots, W] block table: each request owns unique non-NULL blocks in
    columns [dcol-2, dcol] (ids disjoint across groups: one block pool), later columns are NULL
    (not allocated, as with single slot). In NULL_CK_GROUP every 4th row whose checkpoint block is
    not its running block has that block NULL: no checkpoint may be written for it."""
    tabs, nxt = [], 1
    for g in range(n_groups):
        bt = [[0] * W for _ in range(n_req_slots)]
        for j, (r, q) in enumerate(zip(rows, req_of_row)):
            for col in range(max(0, r["dcol"] - 2), r["dcol"] + 1):
                if g == NULL_CK_GROUP and r["b"] >= 0 and col == r["ccol"] != r["dcol"] and j % 4 == 0:
                    continue
                bt[q][col], nxt = nxt, nxt + 1
        for q, dcol in res:
            for col in range(max(0, dcol - 2), dcol + 1):
                bt[q][col], nxt = nxt, nxt + 1
        tabs.append(bt)
    return tabs, nxt


def reset(batched):
    rc._LAYERS.clear()
    rc._LAYER_GROUP.clear()
    rc._TABLE[0] = None
    rc._GROUPS_DONE[0] = False
    rc._FLAGS = None
    rc._STATS["buffers_per_layer"] = {}
    rc._STATS["rebinds"] = 0
    rc._MAX_REQS = MAX_REQS
    rc._SINGLE_SLOT = rc._SINGLE_SLOT_ALIGN = True
    rc._NO_BOUNDARY = False
    rc._COMMIT_FMA = True
    rc._COMMIT_BATCHED = batched
    rc._COMMIT_BATCH_MAX_R = 1 << 30 if batched else 32


def slots(raw, n):
    """[n, HV, V, K] ssm-state view over a page buffer, like MambaBase.bind_kv_cache builds."""
    return raw.as_strided((n, HV, V, K), (PAGE, V * K, K, 1), PAGE_OFF)


def inputs(NT, g, dev):
    mixed = torch.randn(NT, 2 * H * K + HV * V, generator=g, device=dev).to(torch.bfloat16)
    common = dict(a=torch.randn(NT, HV, generator=g, device=dev).to(torch.bfloat16),
                  b=torch.randn(NT, HV, generator=g, device=dev).to(torch.bfloat16),
                  A_log=torch.randn(HV, generator=g, device=dev) * 0.5,
                  dt_bias=torch.randn(HV, generator=g, device=dev) * 0.5)
    fused = dict(mixed_qkv=mixed, output_gate=torch.randn(NT, HV, V, generator=g, device=dev).to(torch.bfloat16),
                 norm_weight=torch.rand(V, generator=g, device=dev).to(torch.bfloat16),
                 scale=K ** -0.5, norm_eps=1e-6, output_gate_activation="silu", **common)
    q, k, v = (x.reshape(1, NT, -1, d).contiguous() for x, d in zip(
        torch.split(mixed, [H * K, H * K, HV * V], dim=-1), (K, K, V)))
    return fused, dict(q=q, k=k, v=v, **common)


def record(path, state, idx, cu, acc, fkw, mkw, out=None, spec_rows=None):
    if path == "fused":
        rc.record_verify(state=state, out=out, state_indices=idx, cu_seqlens=cu, num_accepted_tokens=acc, **fkw)
        return out
    return rc.record_mixed(initial_state=state, ssm_state_indices=idx, cu_seqlens=cu, num_accepted_tokens=acc,
                           spec_rows=spec_rows, **mkw)[0]


def case(path, T, bs, pairs, seed, varlen, batched, n_res=0, n_pad=0, graph=False, new_kv=False):
    """One step of len(GROUPS) GDN layers: [stale record step], record, ONE commit_all, compare.
    new_kv: first a step on a previous KV cache allocation (see the module docstring)."""
    assert not (graph and new_kv)
    dev = "cuda"
    rnd = random.Random(seed)
    g = torch.Generator(device=dev).manual_seed(seed)
    reset(batched)
    rows = plan_rows(pairs, T, bs, varlen, rnd)
    R, nb = len(rows), len(rows) + n_res
    spec_brows = sorted(rnd.sample(range(nb), R))                 # batch rows of the spec requests
    res_brows = [x for x in range(nb) if x not in set(spec_brows)]
    n_req_slots = nb + 5
    req_of_batch = rnd.sample(range(n_req_slots), nb)             # idx_mapping: batch row -> req slot
    req_of_row = [req_of_batch[x] for x in spec_brows]
    res = [(req_of_batch[x], rnd.randint(0, 6)) for x in res_brows]
    W = max([r["dcol"] for r in rows] + [c for _, c in res]) + T + 1
    tabs, n_ids = block_tables(rows, req_of_row, res, n_req_slots, W, max(GROUPS) + 1)
    n_slots = n_ids + 4                                           # + blocks nobody references
    n_cap = n_slots + 3                                           # reservation > committed prefix
    bt_gpu = [torch.tensor(t, dtype=torch.int32, device=dev) for t in tabs]
    ctx = SimpleNamespace(is_initialized=True, block_table_stride_req=W, block_table_ptrs=torch.tensor(
        [t.data_ptr() for t in bt_gpu], dtype=torch.int64, device=dev))
    for r in rows:
        COVER["bias_none" if r["b"] < 0 else "bias_inside" if r["b"] < r["n"] - 1 else
              "ck_eq_dst" if r["ccol"] == r["dcol"] else "bias_last_ck_ne_dst"] += 1
        COVER["varlen_rows"] += r["L"] < T
    COVER["residual_rows"] += n_res
    COVER["pad_rows"] += n_pad

    lens = torch.tensor([r["L"] for r in rows], dtype=torch.int32, device=dev)
    cu = torch.zeros(R + 1, dtype=torch.int32, device=dev)
    cu[1:] = torch.cumsum(lens, 0)
    NT = int(cu[-1])
    acc = torch.randint(1, T + 1, (R,), generator=g, device=dev, dtype=torch.int32)
    n_t = torch.tensor([r["n"] for r in rows], dtype=torch.int64, device=dev)
    rows_t = torch.arange(R, device=dev)
    # the padded tail of a CUDA-graph batch: zero-length requests at PAD_SLOT_ID (-1)
    cu_rc = torch.cat([cu, cu[-1:].repeat(n_pad)])
    acc_rc = torch.cat([acc, torch.ones(n_pad, dtype=torch.int32, device=dev)])
    Rs = nb + n_pad + 4                                           # earlier, larger step
    COVER["stale_rows"] += Rs - R
    assert Rs <= MAX_REQS

    layers = []
    for l, grp in enumerate(GROUPS):
        name = f"model.layers.{l}.linear_attn"
        rc._LAYER_GROUP[name] = grp
        dst = [tabs[grp][q][r["dcol"]] for q, r in zip(req_of_row, rows)]
        ck = [tabs[grp][q][r["ccol"]] for q, r in zip(req_of_row, rows)]
        for r, d, c in zip(rows, dst, ck):
            assert d > 0
            if r["b"] >= 0 and c == d:   # what the kernel's (ck != dst) skip relies on
                assert r["b"] == r["n"] - 1 and r["L"] == r["n"], r
            COVER["ck_null"] += grp == NULL_CK_GROUP and r["b"] >= 0 and c == 0
        idx = torch.tensor([tabs[grp][q][r["dcol"]:r["dcol"] + T] for q, r in zip(req_of_row, rows)],
                           dtype=torch.int32, device=dev)
        assert bool(idx[:, 1:].eq(0).all())                       # only column 0 is allocated
        idx_rc = torch.cat([idx, torch.full((n_pad, T), -1, dtype=torch.int32, device=dev)])
        # upstream reference in its own multi-slot layout: state after token t -> sidx[i, t]
        n_up = 1 + R * T
        sidx = (torch.randperm(n_up - 1, generator=g, device=dev)[: R * T] + 1).view(R, T).to(torch.int32)
        st_up = torch.randn(n_up, HV, V, K, generator=g, device=dev) * 0.1
        raw = torch.randn(n_cap * PAGE, generator=g, device=dev) * 0.1
        dst_t = torch.tensor(dst, dtype=torch.int64, device=dev)
        slots(raw, n_slots)[dst_t] = st_up[sidx[rows_t, acc.long() - 1].long()]   # same start state
        fkw, mkw = inputs(NT, g, dev)
        if path == "fused":
            out_up = torch.empty(NT, HV, V, device=dev, dtype=torch.bfloat16)
            upstream(state=st_up, out=out_up, state_indices=sidx, cu_seqlens=cu, num_accepted_tokens=acc, **fkw)
        else:
            out_up, _ = upstream_mixed(initial_state=st_up, inplace_final_state=True, ssm_state_indices=sidx,
                                       cu_seqlens=cu, num_accepted_tokens=acc, use_qk_l2norm_in_kernel=True, **mkw)
        live = [x for row in tabs[grp] for x in row if x > 0]
        idx_s = torch.zeros(Rs, T, dtype=torch.int32, device=dev)
        idx_s[:, 0] = torch.tensor(rnd.choices(live, k=Rs), dtype=torch.int32, device=dev)
        lens_s = torch.randint(1, T + 1, (Rs,), generator=g, device=dev, dtype=torch.int32)
        cu_s = torch.zeros(Rs + 1, dtype=torch.int32, device=dev)
        cu_s[1:] = torch.cumsum(lens_s, 0)
        stale = dict(idx=idx_s, cu=cu_s, acc=torch.ones(Rs, dtype=torch.int32, device=dev),
                     kw=inputs(int(cu_s[-1]), g, dev))
        layers.append(dict(name=name, grp=grp, dst=dst, ck=ck, idx=idx, idx_rc=idx_rc, sidx=sidx, st_up=st_up,
                           raw=raw, before=raw.clone(), out_up=out_up, fkw=fkw, mkw=mkw, stale=stale))

    spec_rows = torch.tensor(spec_brows, dtype=torch.int64, device=dev)

    def stale_step(L_, state, how):
        s = L_["stale"]
        out_s = torch.empty(int(s["cu"][-1]), HV, V, device=dev, dtype=torch.bfloat16)
        record(how, state, s["idx"], s["cu"], s["acc"], s["kw"][0], s["kw"][1], out=out_s,
               spec_rows=torch.arange(Rs, device=dev))

    emu = old_written = None
    if not graph:
        def eager_step(raw_of):   # [stale record step] + this step's record, through raw_of(layer)'s slots
            for L_ in layers:
                rc._CURRENT_LAYER[0] = L_["name"]
                view = L_["view"] = slots(raw_of(L_), n_slots)
                stale_step(L_, view, path)
                out = torch.empty_like(L_["out_up"]) if path == "fused" else None
                L_["out_rc"] = record(path, view, L_["idx_rc"] if path == "fused" else L_["idx"],
                                      cu_rc if path == "fused" else cu, acc_rc if path == "fused" else acc,
                                      L_["fkw"], L_["mkw"], out=out, spec_rows=spec_rows)
            rc._CURRENT_LAYER[0] = None

        if new_kv:
            # The previous allocation: other bytes, every layer in another group. Its step allocates the
            # record buffers, builds the commit table (old pointers) and resolves the groups (n = 1).
            for L_ in layers:
                rc._LAYER_GROUP[L_["name"]] = (L_["grp"] + 1) % (max(GROUPS) + 1)
                L_["old"] = torch.randn(n_cap * PAGE, generator=g, device=dev) * 0.1
            eager_step(lambda L_: L_["old"])
            dst_of = [torch.tensor(L_["dst"], device=dev) for L_ in layers]
            dst_old = [slots(L_["old"], n_slots)[d] for L_, d in zip(layers, dst_of)]
            ns_old = torch.zeros(nb, dtype=torch.int32, device=dev)
            ns_old[spec_rows] = 1
            rc.commit_all(ns_old, torch.zeros(n_req_slots, dtype=torch.int32, device=dev),
                          torch.tensor(req_of_batch, dtype=torch.int32, device=dev), bs, ctx)
            torch.cuda.synchronize()
            old_written = [not torch.equal(slots(L_["old"], n_slots)[d], b)
                           for L_, d, b in zip(layers, dst_of, dst_old)]
            for L_ in layers:
                L_["old_after"] = L_["old"].clone()
            rc._kv_cache_initialized()          # MambaHybridModelState.initialize_kv_cache: epoch + 1,
            for L_ in layers:                   # then the group map of the new kv_cache_config
                rc._LAYER_GROUP[L_["name"]] = L_["grp"]
        eager_step(lambda L_: L_["raw"])
    else:
        # warmup + capture through the reservation view A (num_blocks = capacity); extend_kv_cache
        # then rebuilds B over the same bytes: other storage, storage_offset 0, committed blocks only
        assert path == "fused"
        for L_ in layers:
            L_["A"] = slots(L_["raw"], n_cap)
            L_["B"] = torch.from_dlpack(L_["A"][:n_slots])
            L_["out_rc"] = torch.empty_like(L_["out_up"])
        A0, B0 = layers[0]["A"], layers[0]["B"]
        emu = {"same_ptr": B0.data_ptr() == A0.data_ptr(), "same_stride": B0.stride() == A0.stride(),
               "storage_offset": [A0.storage_offset(), B0.storage_offset()], "num_blocks": [A0.shape[0], B0.shape[0]]}
        assert emu["same_ptr"] and emu["same_stride"] and A0.storage_offset() != B0.storage_offset(), emu

        def real_step():
            for L_ in layers:
                rc._CURRENT_LAYER[0] = L_["name"]
                record("fused", L_["A"], L_["idx_rc"], cu_rc, acc_rc, L_["fkw"], L_["mkw"], out=L_["out_rc"])

        real_step()                                               # eager warmup: allocates, JITs
        torch.cuda.synchronize()
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg):
            real_step()
        for L_ in layers:                                         # first eager (mixed) step after it
            rc._CURRENT_LAYER[0] = L_["name"]
            stale_step(L_, L_["B"], "mixed")
        cg.replay()
    rc._CURRENT_LAYER[0] = None
    torch.cuda.synchronize()
    untouched_by_record = all(bool(torch.equal(L_["raw"], L_["before"])) for L_ in layers)

    # commit: batch-ordered num_sampled / idx_mapping, num_computed (post-step C + n) per req slot
    num_sampled = torch.randint(0, T + 1, (nb,), generator=g, device=dev, dtype=torch.int32)  # residual: junk
    num_sampled[spec_rows] = n_t.to(torch.int32)
    nc = torch.randint(0, 6 * bs, (n_req_slots,), generator=g, device=dev, dtype=torch.int32)
    nc[torch.tensor(req_of_row, device=dev)] = torch.tensor([r["C"] + r["n"] for r in rows], dtype=torch.int32,
                                                             device=dev)
    idx_map = torch.tensor(req_of_batch, dtype=torch.int32, device=dev)
    rc.commit_all(num_sampled, nc, idx_map, bs, ctx)
    torch.cuda.synchronize()

    res_l, ok = [], untouched_by_record
    for L_ in layers:
        exp = L_["before"]
        ev = slots(exp, n_slots)
        sidx, st_up = L_["sidx"], L_["st_up"]
        ev[torch.tensor(L_["dst"], device=dev)] = st_up[sidx[rows_t, n_t - 1].long()]
        sel = [j for j, r in enumerate(rows) if r["b"] >= 0 and L_["ck"][j] > 0]
        if sel:
            sel_t = torch.tensor(sel, device=dev)
            b_t = torch.tensor([rows[j]["b"] for j in sel], device=dev)
            ev[torch.tensor([L_["ck"][j] for j in sel], device=dev)] = st_up[sidx[sel_t, b_t].long()]
        state_eq = bool(torch.equal(L_["raw"], exp))
        out_eq = bool(torch.equal(L_["out_rc"], L_["out_up"]))
        r_ = {"layer": L_["name"].split(".")[2], "group": L_["grp"], "state_equal": state_eq, "out_equal": out_eq}
        if not state_eq:   # which slots differ: running / checkpoint / any other
            diff = (L_["raw"].view(n_cap, PAGE) != exp.view(n_cap, PAGE)).any(1).nonzero().flatten().tolist()
            ckset = {L_["ck"][j] for j in sel}
            r_["bad_slots"] = {"running": sum(s in set(L_["dst"]) for s in diff),
                               "checkpoint": sum(s in ckset for s in diff),
                               "other": [s for s in diff if s not in set(L_["dst"]) | ckset][:8]}
        ok &= state_eq and out_eq
        res_l.append(r_)
    info = {"path": path, "T": T, "bs": bs, "R": R, "varlen": varlen, "batched": batched, "residual": n_res,
            "pad": n_pad, "graph": graph, "untouched_by_record": untouched_by_record,
            "n_buffers": len(rc._LAYERS), "buffers_per_layer": sorted(set(rc._STATS["buffers_per_layer"].values())),
            "rebinds": rc._STATS["rebinds"]}
    ok &= info["n_buffers"] == len(GROUPS) and info["buffers_per_layer"] == [1]
    if new_kv:
        COVER["new_kv_rebinds"] += rc._STATS["rebinds"]
        info["new_kv"] = nk = {
            "old_written_by_its_commit": old_written,
            "old_untouched_after": [bool(torch.equal(L_["old"], L_["old_after"])) for L_ in layers],
            "rebound": [rc._LAYERS[L_["name"]]["state"] is L_["view"] for L_ in layers],
            "groups": [rc._LAYERS[L_["name"]]["group"] for L_ in layers]}
        ok &= (all(nk["old_written_by_its_commit"]) and all(nk["old_untouched_after"]) and all(nk["rebound"])
               and nk["groups"] == list(GROUPS) and rc._STATS["rebinds"] == len(GROUPS))
    if graph:
        COVER["rebinds"] += rc._STATS["rebinds"]
        info["emulated_extend"] = emu
        ok &= rc._STATS["rebinds"] == len(GROUPS) and all(rc._LAYERS[L_["name"]]["state"] is L_["B"] for L_ in layers)
        # fail closed: a non-aliasing view of a layer's state (other tensor / other slot stride)
        L0 = layers[0]
        rc._CURRENT_LAYER[0] = L0["name"]
        raised = []
        for bad in (torch.zeros(2, HV, V, K, device=dev),
                    L0["raw"].as_strided((n_slots, HV, V, K), (PAGE + 64, V * K, K, 1), PAGE_OFF)):
            try:
                rc._buffers(bad, T, HV, K, V)
                raised.append(False)
            except RuntimeError:
                raised.append(rc._LAYERS[L0["name"]]["state"] is L0["B"])
        rc._CURRENT_LAYER[0] = None
        info["non_alias_raises"] = raised
        ok &= all(raised)
        del cg
    info["pass"] = bool(ok)
    if not ok:
        info["layers"] = res_l
    return info


if __name__ == "__main__":
    rnd = random.Random(20261129)
    pairs9 = [(n, b) for n in range(1, 10) for b in range(-1, n)]      # k=8: all 54 (n, bias) pairs
    cases = []
    for path in ("fused", "mixed"):
        extra = dict(n_pad=3) if path == "fused" else dict(n_res=7)
        for varlen in (False, True):
            order = rnd.sample(pairs9, len(pairs9))
            for chunk, bs in ((order[:27], 16), (order[27:], 576)):
                for batched in (True, False):
                    cases.append(dict(path=path, T=9, bs=bs, pairs=chunk, varlen=varlen, batched=batched, **extra))
    pairs17 = [(n, b) for n in range(1, 18) for b in range(-1, n)]     # k=16: sample 27 of 170
    for path, extra in (("fused", dict(n_pad=3)), ("mixed", dict(n_res=7))):
        cases.append(dict(path=path, T=17, bs=32, pairs=rnd.sample(pairs17, 27), varlen=True, batched=True, **extra))
    for batched in (True, False):                                      # C-018 rebind across a graph
        cases.append(dict(path="fused", T=9, bs=16, pairs=rnd.sample(pairs9, 27), varlen=True, batched=batched,
                          n_pad=3, graph=True))
    # C-018 rebind across a new KV cache allocation: both record paths, both commit paths. Appended
    # last, so the cases above keep their parameters and seeds.
    for path, extra, batched in (("fused", dict(n_pad=3), True), ("mixed", dict(n_res=7), False)):
        cases.append(dict(path=path, T=9, bs=16, pairs=rnd.sample(pairs9, 27), varlen=True, batched=batched,
                          new_kv=True, **extra))
    ok = True
    for i, kw in enumerate(cases):
        info = case(seed=100 + i, **kw)
        print(json.dumps(info), flush=True)
        ok &= info["pass"]
        torch.cuda.empty_cache()
    missing = [k for k, v in COVER.items() if v == 0]
    print(json.dumps({"coverage": COVER, "missing": missing}), flush=True)
    if not ok or missing:
        raise SystemExit(f"P1-B FAILED: all_pass={ok} coverage_missing={missing}")
    print(f"P1-B: {len(cases)} cases, all torch.equal")
