"""T3/T4 (D-030 gate 1): multi-step differential test of C3b-lite against today's record+commit.

World A = today's single-slot align path (record kernel + commit_all after every step), bitwise
equal to upstream per test_gdn_rc_single_align.py. World B = C3b (GDN_RC_C3B): pending accepted
records folded in by the next verify's prologue, crossing rows committed eagerly. Both worlds get
identical inputs and identical lifecycle events, each with its own state pages and record buffers
(the patch module's globals are swapped per world). After EVERY step we check, bitwise:
  * every record output (o) of every layer;
  * every live request's logical state: B's running block + its pending records (materialised
    with the prologue's exact tl.fma expressions) == A's running block;
  * every fully computed (= publishable) block of live requests, and every block kept in the
    simulated prefix cache after its request finished, A == B (and again when a hit reads it);
  * never-allocated blocks still hold their poison (no stray writes);
and the C3b counters: no errors, every eager row a crossing row (unless MIN_R), shadow mismatches 0.
Lifecycle per step (random): new requests (prefill rows -> a mixed step; fresh state or a prefix hit
copying a cached block, preferring blocks published in the previous step), finished requests (slot
back to the LIFO free list, as vllm/v1/worker/gpu/states.py:99-100,127-134), skipped requests,
varlen windows (1..T tokens: AV / static table), accepted n in 1..L (rarely 0), block migration in
both directions (upstream precopy: copy the temporal state from the previous running column's block
to the new one whenever the column changes, vllm/v1/worker/mamba_utils.py:545-557, 617-621), padded
rows, fused (pure spec) steps optionally replayed from captured CUDA graphs with req_key re-staged,
and dummy replays (req_key = -1) between real steps. Negative controls (B broken on purpose) must be
detected. Run: modal run infra/modal_app.py::gdn_rc_unit_test --run-id <id> --script test_c3b.py
"""
import json
import os
import random
import sys
from types import SimpleNamespace

import torch
import triton
import triton.language as tl

os.environ["GDN_RECORD_COMMIT"] = "1"
os.environ["GDN_RC_SINGLE_SLOT"] = "1"
os.environ["GDN_RC_SINGLE_SLOT_ALIGN"] = "1"
sys.path.insert(0, "/opt/patches")
import gdn_record_commit as rc  # noqa: E402

H, HV, K, V = 16, 32, 128, 128
PAGE_OFF = 12288
PAGE = PAGE_OFF + HV * V * K + 1024      # padded page: state.stride(0) != HV*V*K, as in vLLM
GROUPS = (0, 1, 2, 1)                    # layer -> mamba group (layers 1 and 3 share group 1)
NG = max(GROUPS) + 1
MAX_REQS = 64
T = 9
N_BLOCKS = 1400
POISON = 7.25
NMAX, TMAX = 24, 24 * 9                  # captured graph: rows / tokens
COVER = dict.fromkeys((
    "steps", "fused_steps", "mixed_steps", "graph_replays", "dummy_replays", "deferred", "eager",
    "eager_boundary", "migr_fwd", "migr_back", "skips", "reuse_with_pending", "prefix_hits",
    "hits_on_prev_step_block", "pad_rows", "n0_rows", "varlen_rows", "finished", "shadow_tiles"), 0)


@triton.jit
def materialize_kernel(state, srcs, rs, out, rec_u, rec_k, rec_decay, pend_n, pend_h, half_k, half_d,
                       stride_state_slot, T: tl.constexpr, HV: tl.constexpr, K: tl.constexpr,
                       V: tl.constexpr, BV: tl.constexpr):
    """B's logical state of request rs[i]: its running block (srcs[i]) with its pending records
    folded in, with the prologue's exact expressions (tl.fma(u, k, S*decay))."""
    i_v, i, i_hv = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    r = tl.load(rs + i).to(tl.int64)
    src = tl.load(srcs + i).to(tl.int64)
    o_k = tl.arange(0, K)
    o_v = i_v * BV + tl.arange(0, BV)
    p_state = i_hv * V * K + o_v[:, None] * K + o_k[None, :]
    b_h = tl.load(state + src * stride_state_slot + p_state).to(tl.float32)
    n = tl.load(pend_n + r)
    hh = tl.load(pend_h + r)
    for t in range(n):
        rec = (r * T + t) * HV + i_hv
        decay = tl.load(rec_decay + hh * half_d + rec)
        b_v = tl.load(rec_u + rec * V + o_v)
        b_k = tl.load(rec_k + hh * half_k + rec * K + o_k)
        b_h = tl.fma(b_v[:, None], b_k[None, :], b_h * decay)
    tl.store(out + (i * HV + i_hv) * V * K + o_v[:, None] * K + o_k[None, :], b_h)


def slots(raw, n):
    return raw.as_strided((n, HV, V, K), (PAGE, V * K, K, 1), PAGE_OFF)


class World:
    """One world's patch-module globals + state pages (one page buffer per layer)."""

    def __init__(self, name, c3b, dev):
        self.name, self.c3b = name, c3b
        self.layers, self.layer_group = {}, {}
        self.table, self.c3b_table, self.groups_done = [None], [None], [False]
        self.flags = None
        self.c3b_state, self.c3b_flags = {}, {"book_due": False, "real_step": False, "steps": 0}
        self.pages = [torch.full((N_BLOCKS * PAGE,), POISON, device=dev) for _ in GROUPS]
        self.views = [slots(p, N_BLOCKS) for p in self.pages]      # one view object per layer
        self.names = [f"{name}.layers.{l}.linear_attn" for l in range(len(GROUPS))]
        for nm, gi in zip(self.names, GROUPS):
            self.layer_group[nm] = gi

    def enter(self):
        rc._LAYERS = self.layers
        rc._LAYER_GROUP = self.layer_group
        rc._TABLE = self.table
        rc._C3B_TABLE = self.c3b_table
        rc._FLAGS = self.flags
        rc._GROUPS_DONE = self.groups_done
        rc._C3B = self.c3b
        rc._C3B_STATE = self.c3b_state
        rc._C3B_FLAGS = self.c3b_flags

    def leave(self):
        self.flags = rc._FLAGS


def reset_module(min_r, check):
    rc._MAX_REQS = MAX_REQS
    rc._SINGLE_SLOT = rc._SINGLE_SLOT_ALIGN = True
    rc._NO_BOUNDARY = False
    rc._COMMIT_FMA = True
    rc._COMMIT_BATCHED = True
    rc._COMMIT_BATCH_MAX_R = 32
    rc._C3B_CHECK = check
    rc._C3B_MIN_R = min_r
    rc._C3B_MARGIN = 0
    rc._STATS["buffers_per_layer"] = {}
    rc._STATS["rebinds"] = 0
    rc._KV_EPOCH[0] = 0


def cleanup_module():
    """Drop every reference the patch module holds to a finished trajectory's worlds (layers ->
    state pages, C3b arrays, pointer tables), so the next trajectory starts with free memory."""
    import gc
    rc._LAYERS, rc._LAYER_GROUP, rc._TABLE, rc._C3B_TABLE = {}, {}, [None], [None]
    rc._FLAGS, rc._GROUPS_DONE, rc._C3B_STATE = None, [False], {}
    rc._C3B_FLAGS = {"book_due": False, "real_step": False, "steps": 0}
    rc._CURRENT_LAYER[0] = None
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


def trajectory(**kw):
    """Runs _trajectory with cleanup. Only a C3b fail-closed raise (message 'gdn_rc c3b') counts as a
    detection for a negative control; any other exception (OOM, harness bug) is a harness FAILURE."""
    try:
        return _trajectory(**kw)
    except RuntimeError as e:
        msg = repr(e)
        c3b_raise = "gdn_rc c3b" in msg
        detected = kw.get("neg") is not None and c3b_raise
        return {"kw": kw, "exception": msg[:400], "c3b_raise": c3b_raise, "pass": detected}, detected
    finally:
        cleanup_module()


def _trajectory(seed, bs, n_steps, graph, min_r=0, check=0, neg=None, max_live=20):
    """One random trajectory. neg: None | 'no_reset' | 'global_parity' (B broken on purpose; the
    checks must then FAIL). Returns (info, ok)."""
    dev = "cuda"
    rnd = random.Random(seed)
    g = torch.Generator(device=dev).manual_seed(seed)
    reset_module(min_r, check)
    A, B = World("A", False, dev), World("B", True, dev)
    B.enter()
    rc._c3b_alloc(MAX_REQS, torch.device(dev))
    B.leave()
    A_log = [torch.randn(HV, generator=g, device=dev) * 0.5 for _ in GROUPS]
    dt_bias = [torch.randn(HV, generator=g, device=dev) * 0.5 for _ in GROUPS]
    norm_w = torch.rand(V, generator=g, device=dev).to(torch.bfloat16)
    Wc = 64                                                 # block-table columns per request slot
    bt = [torch.zeros(MAX_REQS, Wc, dtype=torch.int32, device=dev) for _ in range(NG)]
    ctx = SimpleNamespace(is_initialized=True, block_size=bs, block_table_stride_req=Wc,
                          block_table_ptrs=torch.tensor([t.data_ptr() for t in bt], dtype=torch.int64, device=dev))
    mstate = SimpleNamespace(_mamba_ctx=ctx, _align_mode=True)
    free_slots = list(range(MAX_REQS))                     # states.py: pop() from the end (LIFO)
    free_blocks = list(range(N_BLOCKS - 1, 0, -1))         # block 0 = NULL
    refs = {}                                              # block -> holders (live request tables + cache entries)
    pristine = set(range(1, N_BLOCKS))
    live = {}                                              # slot r -> request
    cache = {}                                             # key -> (per-group ids, publish step, boundary)
    nc = torch.zeros(MAX_REQS, dtype=torch.int32, device=dev)
    fail = []
    graphs = {}

    def alloc_block():
        b = free_blocks.pop()
        assert refs.get(b, 0) == 0, f"harness: block {b} allocated while held"
        refs[b] = 1                                        # held by the allocating request
        pristine.discard(b)
        return b

    def release(b):
        refs[b] -= 1
        assert refs[b] >= 0, f"harness: block {b} released too often"
        if refs[b] == 0:
            free_blocks.append(b)

    def ensure_cols(req, col):
        for c in range(len(req["cols"]), col + 1):
            ids = [alloc_block() for _ in range(NG)]
            req["cols"].append(ids)
            for gi in range(NG):
                bt[gi][req["r"], c] = ids[gi]

    def publish(ids, step, boundary):
        key = (ids[0], boundary)
        if key in cache:
            return
        cache[key] = (ids, step, boundary)
        for b in ids:
            refs[b] += 1                                   # the prefix cache holds it too
        if len(cache) > 48:                                # evict the oldest entry
            old_key = min(cache, key=lambda k_: cache[k_][1])
            for b in cache.pop(old_key)[0]:
                release(b)

    def write_both(ids, tensors):
        for w in (A, B):
            for l, gi in enumerate(GROUPS):
                w.views[l][ids[gi]] = tensors[l]

    def new_request(step):
        r = free_slots.pop()
        if int(B.c3b_state["pend_n"][r]) > 0:
            COVER["reuse_with_pending"] += 1               # its previous owner left pending
        req = {"r": r, "cols": [], "C": 0, "col": -1}
        hit = None
        if cache and rnd.random() < 0.5:
            prev = [v_ for v_ in cache.values() if v_[1] == step - 1]
            pool = prev if prev and rnd.random() < 0.7 else list(cache.values())
            hit = pool[rnd.randrange(len(pool))]
        if hit is not None:
            ids, pstep, boundary = hit
            COVER["prefix_hits"] += 1
            COVER["hits_on_prev_step_block"] += pstep == step - 1
            for l, gi in enumerate(GROUPS):                # what the hit reads must agree
                if not torch.equal(A.views[l][ids[gi]], B.views[l][ids[gi]]):
                    fail.append(f"step {step}: cached block {ids[gi]} (layer {l}) differs at hit time")
            C = boundary + rnd.randint(1, bs - 1)
            src = [A.views[l][ids[gi]].clone() * 0.5 + 0.01 * l for l, gi in enumerate(GROUPS)]
        else:
            C = rnd.randint(1, 3 * bs)
            src = [torch.randn(HV, V, K, generator=g, device=dev) * 0.1 for _ in GROUPS]
        req["C"], req["col"] = C, (C - 1) // bs
        ensure_cols(req, req["col"])
        for c in range(req["col"]):                        # prefill's boundary checkpoints
            write_both(req["cols"][c], [s * (0.9 + 0.01 * c) for s in src])
        write_both(req["cols"][req["col"]], src)
        live[r] = req
        nc[r] = C
        if neg != "no_reset":                              # the add_request hook (I3)
            B.c3b_state["pend_n"][r].fill_(0)
            if r >= MAX_REQS - rc._C3B_M:
                B.c3b_state["armed"][MAX_REQS - 1 - r].fill_(0)
        return r

    def finish(r, step):
        req = live.pop(r)
        free_slots.append(r)
        COVER["finished"] += 1
        for c, ids in enumerate(req["cols"]):
            if (c + 1) * bs <= req["C"] and rnd.random() < 0.6:
                publish(ids, step, (c + 1) * bs)           # stays readable by prefix hits
        for ids in req["cols"]:
            for b in ids:
                release(b)
        for gi in range(NG):
            bt[gi][r].zero_()

    def record_fused_graph(w, l, mixed, a_, b_, gate, cu, idx, R, NT):
        key = (w.name, l)
        if key not in graphs:
            st = dict(mixed=torch.zeros(TMAX, mixed.shape[1], device=dev, dtype=mixed.dtype),
                      a=torch.zeros(TMAX, HV, device=dev, dtype=a_.dtype),
                      b=torch.zeros(TMAX, HV, device=dev, dtype=b_.dtype),
                      gate=torch.zeros(TMAX, HV, V, device=dev, dtype=gate.dtype),
                      cu=torch.zeros(NMAX + 1, dtype=torch.int32, device=dev),
                      idx=torch.full((NMAX, T), -1, dtype=torch.int32, device=dev),
                      acc=torch.ones(NMAX, dtype=torch.int32, device=dev),
                      out=torch.zeros(TMAX, HV, V, device=dev, dtype=torch.bfloat16))

            def call():
                rc.record_verify(mixed_qkv=st["mixed"], a=st["a"], b=st["b"], A_log=A_log[l], dt_bias=dt_bias[l],
                                 state_indices=st["idx"], cu_seqlens=st["cu"], num_accepted_tokens=st["acc"],
                                 state=w.views[l], output_gate=st["gate"], norm_weight=norm_w, out=st["out"],
                                 scale=K ** -0.5, norm_eps=1e-6, output_gate_activation="silu")
            saved = None
            if w.c3b:                                      # capture: no row owns a request
                saved = rc._C3B_STATE["req_key"].clone()
                rc._C3B_STATE["req_key"].fill_(-1)
            call()
            torch.cuda.synchronize()
            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg):
                call()
            torch.cuda.synchronize()
            if w.c3b:
                rc._C3B_STATE["req_key"].copy_(saved)
            graphs[key] = (cg, st)
        cg, st = graphs[key]
        assert R <= NMAX and NT <= TMAX
        st["mixed"][:NT] = mixed
        st["a"][:NT] = a_
        st["b"][:NT] = b_
        st["gate"][:NT] = gate
        st["cu"].fill_(NT)
        st["cu"][:R + 1] = cu
        st["idx"].fill_(-1)
        st["idx"][:R] = idx
        cg.replay()
        COVER["graph_replays"] += 1
        return st["out"][:NT].clone()

    def run_world(w, rows, spec_brows, Ls, inputs, path, n_pad, use_graph, idx_map, num_sampled):
        w.enter()
        if w.c3b:                                          # preprocess_state hook (C-026: one stage launch)
            rc.c3b_stage(idx_map, len(rows))
            rc._C3B_FLAGS["book_due"] = True
        elif rc._FLAGS is not None:
            rc._FLAGS.zero_()                              # reset_flags() at execute_model entry
        R = len(spec_brows)
        cu = torch.zeros(R + 1, dtype=torch.int32, device=dev)
        cu[1:] = torch.cumsum(torch.tensor(Ls, dtype=torch.int32, device=dev), 0)
        NT = int(cu[-1])
        mixed, a_, b_, gate = inputs
        outs = []
        for l, gi in enumerate(GROUPS):
            rc._CURRENT_LAYER[0] = w.names[l]
            idx = torch.zeros(R, T, dtype=torch.int32, device=dev)
            for i, b in enumerate(spec_brows):
                q_ = live[rows[b]]
                idx[i, 0] = q_["cols"][q_["col_new"]][gi]
            acc = torch.ones(R, dtype=torch.int32, device=dev)
            if path == "fused" and use_graph:
                out = record_fused_graph(w, l, mixed, a_, b_, gate, cu, idx, R, NT)
            elif path == "fused":
                cu_p = torch.cat([cu, cu[-1:].repeat(n_pad)])
                idx_p = torch.cat([idx, torch.full((n_pad, T), -1, dtype=torch.int32, device=dev)])
                acc_p = torch.cat([acc, torch.ones(n_pad, dtype=torch.int32, device=dev)])
                out = torch.empty(NT, HV, V, device=dev, dtype=torch.bfloat16)
                rc.record_verify(mixed_qkv=mixed, a=a_, b=b_, A_log=A_log[l], dt_bias=dt_bias[l], state_indices=idx_p,
                                 cu_seqlens=cu_p, num_accepted_tokens=acc_p, state=w.views[l], output_gate=gate,
                                 norm_weight=norm_w, out=out, scale=K ** -0.5, norm_eps=1e-6,
                                 output_gate_activation="silu")
            else:
                q, k, v = (x.reshape(1, NT, -1, d).contiguous() for x, d in zip(
                    torch.split(mixed, [H * K, H * K, HV * V], dim=-1), (K, K, V)))
                out = rc.record_mixed(A_log=A_log[l], a=a_, b=b_, dt_bias=dt_bias[l], q=q, k=k, v=v,
                                      initial_state=w.views[l], cu_seqlens=cu, ssm_state_indices=idx,
                                      num_accepted_tokens=acc,
                                      spec_rows=torch.tensor(spec_brows, dtype=torch.int64, device=dev))[0]
            outs.append(out)
        rc._CURRENT_LAYER[0] = None
        if w.c3b:
            rc.c3b_postprocess(mstate, idx_map, num_sampled, nc)
        else:
            rc.commit_all(num_sampled, nc, idx_map, bs, ctx)
        w.leave()
        return outs

    step = -1
    for step in range(n_steps):
        COVER["steps"] += 1
        for r in list(live):                               # finish (also requests grown too long)
            if rnd.random() < 0.08 or live[r]["C"] > 40 * min(bs, 32):
                finish(r, step)
        new = []
        if len(live) < max_live and free_slots and rnd.random() < 0.5:
            for _ in range(rnd.randint(1, 3)):
                if len(live) < max_live and free_slots and len(free_blocks) > 200:
                    new.append(new_request(step))
        decode = [r for r in live if r not in new]
        sched = [r for r in decode if rnd.random() > 0.15]
        COVER["skips"] += len(decode) - len(sched)
        if not sched:
            continue
        path = "mixed" if new else "fused"
        COVER[path + "_steps"] += 1
        rows = sched + new
        rnd.shuffle(rows)                                  # the batch order changes every step
        spec_brows = [b for b, r in enumerate(rows) if r in sched]
        Ls, ns = [], []
        for b in spec_brows:
            q_ = live[rows[b]]
            L = T if rnd.random() < 0.5 else rnd.randint(1, T)
            n = 0 if rnd.random() < 0.03 else rnd.randint(1, L)
            COVER["varlen_rows"] += L < T
            COVER["n0_rows"] += n == 0
            Ls.append(L)
            ns.append(n)
            col_new = (q_["C"] + L - 1) // bs
            ensure_cols(q_, col_new)
            q_["col_new"] = col_new
            if col_new != q_["col"]:                       # upstream precopy, both worlds, either direction
                COVER["migr_fwd" if col_new > q_["col"] else "migr_back"] += 1
                for w in (A, B):
                    for l, gi in enumerate(GROUPS):
                        w.views[l][q_["cols"][col_new][gi]] = w.views[l][q_["cols"][q_["col"]][gi]]
        n_pad = rnd.randint(0, 3) if path == "fused" else 0
        COVER["pad_rows"] += n_pad
        use_graph = graph and path == "fused"
        idx_map = torch.tensor(rows, dtype=torch.int32, device=dev)
        num_sampled = torch.ones(len(rows), dtype=torch.int32, device=dev)   # prefill rows: last chunk -> 1
        for b, n in zip(spec_brows, ns):
            num_sampled[b] = n
            nc[rows[b]] = live[rows[b]]["C"] + n           # post_update before postprocess_state
        NT = sum(Ls)
        inputs = (torch.randn(NT, 2 * H * K + HV * V, generator=g, device=dev).to(torch.bfloat16),
                  torch.randn(NT, HV, generator=g, device=dev).to(torch.bfloat16),
                  torch.randn(NT, HV, generator=g, device=dev).to(torch.bfloat16),
                  torch.randn(NT, HV, V, generator=g, device=dev).to(torch.bfloat16))
        outs_a = run_world(A, rows, spec_brows, Ls, inputs, path, n_pad, use_graph, idx_map, num_sampled)
        if neg == "global_parity":                         # one parity bit for everybody
            ph = B.c3b_state["pend_h"]
            ph[:MAX_REQS] = ph[:MAX_REQS].max()
        outs_b = run_world(B, rows, spec_brows, Ls, inputs, path, n_pad, use_graph, idx_map, num_sampled)
        if use_graph and rnd.random() < 0.3:               # a dummy replay: no row owns a request
            B.enter()
            rc._C3B_STATE["req_key"].fill_(-1)
            for l in range(len(GROUPS)):
                graphs[("B", l)][0].replay()
            B.leave()
            COVER["dummy_replays"] += 1
        torch.cuda.synchronize()
        for l, (oa, ob) in enumerate(zip(outs_a, outs_b)):
            if not torch.equal(oa, ob):
                fail.append(f"step {step} layer {l}: record output differs")
        for b, n in zip(spec_brows, ns):
            q_ = live[rows[b]]
            C0 = q_["C"]
            q_["C"], q_["col"] = C0 + n, q_["col_new"]
            if n > 0 and C0 // bs != (C0 + n) // bs:
                COVER["eager_boundary"] += 1
                c = (C0 + n) // bs - 1
                publish(q_["cols"][c], step, (c + 1) * bs)
        # ---- checks
        st = B.c3b_state
        rs = sorted(live)
        for l, gi in enumerate(GROUPS):
            if not rs:
                break
            srcs = torch.tensor([live[r]["cols"][live[r]["col"]][gi] for r in rs], dtype=torch.int64, device=dev)
            buf = B.layers[B.names[l]]
            rows_b = buf["rec_u"].shape[0]
            mat = torch.empty(len(rs), HV, V, K, device=dev)
            materialize_kernel[(V // 32, len(rs), HV)](
                B.views[l], srcs, torch.tensor(rs, dtype=torch.int32, device=dev), mat, buf["rec_u"], buf["rec_k"],
                buf["rec_decay"], st["pend_n"], st["pend_h"], rows_b * T * HV * K, rows_b * T * HV,
                B.views[l].stride(0), T=T, HV=HV, K=K, V=V, BV=32, num_warps=4)
            ref = A.views[l][srcs]
            if not torch.equal(mat, ref):
                bad = [rs[i] for i in range(len(rs)) if not torch.equal(mat[i], ref[i])]
                fail.append(f"step {step} layer {l}: logical state differs for slots {bad[:6]} "
                            f"(pend {[int(st['pend_n'][r]) for r in bad[:6]]})")
            blk = {ids[gi] for r in rs for c, ids in enumerate(live[r]["cols"]) if (c + 1) * bs <= live[r]["C"]}
            blk |= {v_[0][gi] for v_ in cache.values()}
            if blk:
                bl = torch.tensor(sorted(blk), dtype=torch.int64, device=dev)
                if not torch.equal(A.views[l][bl], B.views[l][bl]):
                    bad = [int(x) for x in bl if not torch.equal(A.views[l][int(x)], B.views[l][int(x)])]
                    fail.append(f"step {step} layer {l}: publishable blocks differ {bad[:6]}")
            if pristine and step % 5 == 0:
                pr = torch.tensor(sorted(pristine)[:64], dtype=torch.int64, device=dev)
                if not (bool((B.views[l][pr] == POISON).all()) and bool((A.views[l][pr] == POISON).all())):
                    fail.append(f"step {step} layer {l}: stray write into a never-allocated block")
        if fail:
            break
    B.enter()
    try:
        s = rc.c3b_stats()
    finally:
        B.leave()
    COVER["deferred"] += s["deferred"]
    COVER["eager"] += s["eager"]
    COVER["shadow_tiles"] += s["shadow_tiles"]
    info = {"seed": seed, "bs": bs, "graph": graph, "min_r": min_r, "check": check, "neg": neg,
            "steps_run": step + 1, "c3b_stats": s, "fail": fail[:5]}
    if neg is None:
        ok = (not fail and s["err_nonrec"] == 0 and s["err_n"] == 0 and s["shadow_mismatch"] == 0
              and s["deferred"] > 0)
        if min_r == 0:
            ok &= s["eager"] == s["eager_boundary"]        # eager rows are exactly the crossing rows
        if check:
            ok &= s["shadow_tiles"] > 0
    else:
        ok = bool(fail) or s["err_nonrec"] > 0             # a broken B must be caught
    info["pass"] = bool(ok)
    for key in list(graphs):
        del graphs[key]
    return info, ok


if __name__ == "__main__":
    plan = [dict(seed=1000, bs=16, n_steps=60, graph=False),
            dict(seed=1001, bs=16, n_steps=60, graph=True),
            dict(seed=1002, bs=576, n_steps=50, graph=False),
            dict(seed=1003, bs=32, n_steps=60, graph=True),
            dict(seed=1004, bs=16, n_steps=60, graph=False, check=1),     # shadow self-check on
            dict(seed=1005, bs=16, n_steps=60, graph=True, check=3),
            dict(seed=1100, bs=16, n_steps=40, graph=False, min_r=8)]     # MIN_R: small steps all eager
    negs = [dict(seed=1200, bs=16, n_steps=60, graph=False, neg="no_reset"),
            dict(seed=1201, bs=16, n_steps=60, graph=False, neg="global_parity")]
    ok_all, neg_res = True, {}
    for kw in plan:
        info, ok = trajectory(**kw)
        info["mem_gib_after"] = round(torch.cuda.memory_allocated() / 2**30, 2)
        print(json.dumps(info), flush=True)
        ok_all &= ok
    for kw in negs:
        info, ok = trajectory(**kw)
        info["mem_gib_after"] = round(torch.cuda.memory_allocated() / 2**30, 2)
        print(json.dumps(info), flush=True)
        neg_res[kw["neg"]] = ok
    missing = [k for k, v in COVER.items() if v == 0]
    print(json.dumps({"coverage": COVER, "missing": missing, "negative_controls_detected": neg_res}), flush=True)
    if not ok_all or missing or not all(neg_res.values()):
        raise SystemExit(f"C3B T3/T4 FAILED: all_pass={ok_all} missing={missing} negatives={neg_res}")
    print(f"C3B T3/T4: {len(plan)} trajectories bitwise equal, {len(negs)} negative controls detected")
