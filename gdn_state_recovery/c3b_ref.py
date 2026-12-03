#!/usr/bin/env python3
"""P0 of D-030 (docs/decisions.md): pure-Python randomized lifecycle model of C3b-lite.

World A = today's single-slot align path: record kernel + commit after every step
          (infra/patches/gdn_record_commit.py:86-174 record_kernel, :176-241 commit_kernel with
          ALIGN_BOUNDARY and SINGLE_ALIGN).
World B = C3b-lite exactly as specified in D-030: req_key staging, pend_n/pend_h per persistent
          request slot r, records keyed by slot (u single cell, k/decay in two halves selected by a
          per-request parity bit), prologue in the record kernel, bookkeeping + eager commit after
          sampling, add_request reset, book_due guard, MIN_R.

Both worlds see the same scheduler and worker lifecycle (vLLM 0.34.0 V2 runner semantics, cited
inline as vllm/<path>:<line>); only the GDN temporal state contents and the record buffers differ.

Abstract state. A GDN temporal state is represented exactly: the interned id of the token
sequence folded into it since a fresh prefill (a trie node; interning is injective, so equality is
exact). There is one independent state per lane = (layer, V-tile): the record kernel's grid is
(V // BV, rows, HV) (gdn_record_commit.py:485), each V-tile owns its slice of the state and of u,
while k/decay are written by tile 0 only (:166-168) and read by every tile (:223-225); tiles are
separate CTAs, so tl.debug_barrier() orders nothing across them. A record is
u = (w, base, token) per lane plus kd = w per layer (w = id of the verify write at that position).
Replaying a record onto S yields S + token iff the u and kd come from the same write and
S == base (the state the verify loop computed that record from); anything else is POISON (a
fresh negative id that never equals a real state). So replaying stale, foreign, double-applied or
misaligned records, reading the wrong parity half, or committing from the wrong base all show up
as an exact mismatch.

Checks (World B; World A is checked against ground truth too as a model sanity check):
  1. every step, every live request: B's running block + its pending records == A's running block
     == ground truth (all tokens accepted so far); also every verify's start state, B (after the
     prologue) == A (I8), and I2 (no block boundary inside a pending run).
  2. every published checkpoint block: A == B == ground truth at publication, after every later
     step while cached, and when a prefix hit reads it (lookup and the precopy that copies it).
  3. no write lands in another request's slot rows or blocks: every state write is checked against
     the block's owner and publication status; record-row writes against the slot owner; req_key=-1
     rows (padding, dummy) may only touch the scratch row NR.
  4. pending is applied exactly once: every deferral is a token whose application is counted per
     lane; a prologue applying it twice, a bookkeeping finding it applied != once, an eager row
     committed twice, or the book_due guard firing are violations.
Plus a brute-force check of the boundary predicate and negative controls (B broken on purpose)
that must each be detected.

Scope. Lifecycle events per step (random): new requests (fresh, shared system prefix, multi-turn
continuation, exact 1-token tails) with/without prefix hits, chunked prefill (intermediate chunk ends
block aligned; every boundary inside a chunk gets its checkpoint), skips, finishes, random and forced
(out of blocks) preemption, resume over all known tokens with a hit on its own published blocks,
decode rows verifying T in [1, min(9, bs)] tokens with n in [1, T] (rarely 0), scheduled width >=
verified width (AV), mixed and fused steps, CUDA-graph padding rows, dummy runs with real block ids,
LIFO slot reuse in the same execute_model, block freeing (remove_skipped_blocks) and LRU eviction,
MIN_R, 2 layers x 2 V-tiles with every tile interleaving, bs in {4, 8, 16, 576}, NR in 1..8.
Publication: at the end of the step that computed the boundary, hits allowed from the very next
step (the earliest GPU-stream position any real publication path reaches, sync or async), including
when the publishing request is skipped, preempted or finished in that step.
Preconditions / not modeled: T <= bs (at most one boundary per step, true in production with
bs = 576; with T > bs today's commit itself publishes stale intermediate checkpoints); one mamba
group (the eager kernel must take ck from the layer's group block table, as commit_kernel does);
n = 0 only as a decode-row n0 with C unchanged (a chunked-prefill spec row with n = 0 and C advancing
is today's R18 gap, which B mirrors); partial-tail CoW (needs hash block < mamba block, not our
config); KV-cache re-init reset; intra-CTA thread races (the prologue/verify barrier on rec_u);
PP/DP/DBO/KV connector/priority/streaming (fail closed by D-030).

Run:  python3 -I gdn_state_recovery/c3b_ref.py  (from the repo root)
      options: --n 10000 --workers 12 --control-budget 3000 --seed0 0 --repro SEED [--control X]
Prints one JSON summary; exit status 1 if any check fails, a control goes undetected, a required
coverage counter is zero, or the predicate check fails.
"""
import argparse
import json
import os
import random
import sys
import time
from collections import deque

NULL = 0           # vLLM NULL_BLOCK_ID; padded GDN rows get it (vllm/v1/attention/backends/gdn_attn.py:639)
NL, NT = 2, 2      # layers, V-tiles per layer
NLANE = NL * NT
T_REC = 9          # record rows per request = state_indices.shape[1] = 1 + k (k = 8), gdn_record_commit.py:461
# All interleavings of two tiles' (prologue, verify) phases: tiles are different CTAs.
INTERLEAVE = (
    ((0, 0), (1, 0), (0, 1), (1, 1)),
    ((0, 0), (0, 1), (1, 0), (1, 1)),
    ((0, 0), (0, 1), (1, 1), (1, 0)),
    ((0, 1), (0, 0), (1, 0), (1, 1)),
    ((0, 1), (0, 0), (1, 1), (1, 0)),
    ((0, 1), (1, 1), (0, 0), (1, 0)),
)

CONTROLS = {
    # the six required by the task
    "a_no_pend_reset": "add_request does not reset pend_n (I3)",
    "b_never_eager": "boundary-crossing rows are deferred too (no eager commit; I2)",
    "c_global_parity": "one global parity bit instead of per-request pend_h (I5)",
    "d_rows_by_batch_row": "records keyed by batch row instead of slot (rows reorder between steps)",
    "e1_book_skipped_once": "bookkeeping + eager skipped in one step, book_due still cleared (I4)",
    "e2_book_twice": "bookkeeping run twice in one step (I4)",
    "e3_book_skipped_guard": "postprocess hook skipped in one step; the book_due guard must raise",
    "f_pad_to_row0": "req_key=-1 rows (padding, dummy) write slot row 0 instead of scratch row NR (I6)",
    # extra controls
    "g_dummy_stale_req_key": "dummy run reads the previous real step's req_key (no -1 fill)",
    "h_prologue_clears_pend": "prologue zeroes pend_n after applying (breaks the other tiles/layers)",
    "i_single_kd_buffer": "k/decay single-buffered: tile 0's record write races other tiles' prologue",
}

COVER_KEYS = (
    "steps", "real_steps", "dummy_steps", "fused_steps", "mixed_steps", "rows_spec", "rows_prefill",
    "rows_pad", "dummy_rows", "tail_spec_rows", "deferred", "eager_cross", "eager_minR", "cross_rows",
    "crossings_deferred", "ck_eq_dst", "ck_ne_dst", "ck_null", "n0", "prologue_applied",
    "migr_fwd", "migr_back", "migr_fwd_pending", "migr_back_pending", "skips", "skips_with_pending",
    "pending_survived_skip", "slot_reuse", "slot_reuse_same_step", "slot_reuse_with_pending",
    "prefix_hits", "hits_prev_step_block", "hits_prev_step_owner_absent", "hits_on_decode_ckpt",
    "redteam_skip_cross_hit", "redteam_skip_cross_preempt_resume_hit", "preempt", "preempt_with_pending",
    "forced_preempt", "resume", "resume_hit_own", "finish", "finish_with_pending", "publications",
    "pub_by_decode", "evictions", "minR_steps", "hits_on_owner_running_block",
    "first_step_spec_in_reused_pending_slot", "dummy_with_pending_live",
)


# violation type -> which of the four checks (or the spec's own runtime counters) caught it
CHECK_OF = {
    "I1_logical_state_wrong": "check1_state", "verify_start_state_mismatch": "check1_state",
    "I2_boundary_in_pending_run": "check1_state", "running_block_missing": "check1_state",
    "B_published_wrong": "check2_published", "B_cached_block_wrong": "check2_published",
    "cache_index_corrupt": "check2_published",
    "write_null_block": "check3_writes", "write_by_unowned_row": "check3_writes",
    "write_foreign_block": "check3_writes", "write_published_block": "check3_writes",
    "record_row_foreign_write": "check3_writes", "dummy_changed_state_B": "check3_writes",
    "precopy_from_null": "check3_writes",
    "pending_applied_twice": "check4_once", "pending_not_applied_once": "check4_once",
    "prologue_applied_no_live_deferral": "check4_once", "prologue_applied_foreign_deferral": "check4_once",
    "prologue_in_dummy_step": "check4_once", "eager_twice": "check4_once", "book_due_guard": "check4_once",
    "err_nonrec": "spec_runtime_counters", "err_n": "spec_runtime_counters",
    "pending_on_nonrecord_row": "spec_runtime_counters",
}


class GuardRaise(Exception):
    """The book_due guard at execute_model entry (D-030 step 1) fired."""


class Req:
    __slots__ = ("uid", "rid", "seq", "C", "L", "max_len", "slot", "bt", "pub_m", "tr", "status",
                 "hit_blk", "hit_m", "last_run", "last_skip", "pend_skips", "row", "kind",
                 "preempted_after_cross", "cross_after_skip_step")

    def __init__(self, uid, seq, max_len, kind):
        self.uid, self.rid = uid, "r%07d" % uid
        self.seq, self.C, self.L, self.max_len = seq, 0, len(seq), max_len
        self.slot, self.bt, self.pub_m, self.tr = -1, [], 0, None
        self.status, self.hit_blk, self.hit_m = "new", NULL, 0
        self.last_run, self.last_skip, self.pend_skips = -1, -10, 0
        self.row, self.kind = None, kind
        self.preempted_after_cross = False
        self.cross_after_skip_step = -10


class Traj:
    """One random trajectory; run() returns a result dict."""

    def __init__(self, seed, control=None, log=False):
        self.seed, self.control = seed, control
        self.rnd = rnd = random.Random(1_000_003 * seed + 12345)
        self.logs = [] if log else None
        # ---- configuration --------------------------------------------------------------
        self.bs = bs = rnd.choices((4, 8, 16, 576), weights=(3, 2, 3, 2))[0]
        # Verify width T <= bs, so a step crosses at most one block boundary, as in production
        # (bs = 576 >= T = 9). With T > bs the commit (gdn_record_commit.py:203-241) writes only the
        # last crossed boundary and upstream would publish a stale intermediate block, in BOTH worlds.
        self.Tmax = min(T_REC, bs)
        self.NR = NR = rnd.choice((1, 2, 3, 4, 5, 6, 8))     # max_num_seqs (1 = the c=1 fingerprint case)
        self.SCR = NR                                    # scratch row (D-030: row NR)
        self.MIN_R = 0 if rnd.random() < 0.6 else rnd.choice((1, 2, 3, NR, NR + 1))
        if control == "b_never_eager":
            self.MIN_R = 0
        self.n_steps = rnd.randint(25, 60)
        self.vocab = rnd.choice((2, 3, 5, 8))
        self.p_skip = rnd.choice((0.0, 0.1, 0.25, 0.4))
        self.p_dummy = rnd.choice((0.0, 0.05, 0.15))
        self.p_pad = rnd.choice((0.0, 0.5, 0.9))
        self.p_preempt = rnd.choice((0.0, 0.02, 0.06))
        self.p_finish = rnd.choice((0.01, 0.04))
        self.p_new = rnd.choice((0.3, 0.6, 0.9))
        self.p_n0 = rnd.choice((0.0, 0.03))
        # KV (mamba) blocks, ids 1..pool; a quarter of the trajectories run tight (forced preemption)
        self.pool = NR * 3 + rnd.randint(2, 5 * NR) if rnd.random() < 0.75 else NR + rnd.randint(2, NR + 3)
        big = bs == 576
        if big:   # long shared system prompt so the 576 boundary is crossed in decode and prefill
            base = [rnd.randrange(self.vocab) for _ in range(rnd.randint(520, 575))]
            self.prefixes = [base + [rnd.randrange(self.vocab) for _ in range(rnd.randint(0, 30))]
                             for _ in range(3)]
        else:
            self.prefixes = [[rnd.randrange(self.vocab) for _ in range(rnd.randint(1, 3 * bs))]
                             for _ in range(3)]
        # e1/e2/e3: the step where the bookkeeping fault happens (first eligible step >= this one)
        self.fault_from = rnd.randint(1, max(1, self.n_steps // 2))
        self.fault_done = False
        # ---- abstract states -----------------------------------------------------------
        self.ST = {}                     # (parent, token) -> id; roots are 1..NLANE
        self.next_id = NLANE + 1
        self.npois = 0
        self.wctr = 0
        # ---- scheduler side ---------------------------------------------------------------
        self.reqs_live = []              # admitted, holding a slot (admission order)
        self.preempted = []              # waiting to resume
        self.done = []                   # finished (prompts for multi-turn children)
        self.uid_ctr = 0
        P = self.pool
        self.free_q = deque(range(1, P + 1))   # BlockPool free queue (LRU: pop front, free to back)
        self.blk_ref = [0] * (P + 1)
        self.blk_owner = [-1] * (P + 1)  # uid of the request that allocated it (the only writer)
        self.blk_key = [None] * (P + 1)  # prefix-cache key once published
        self.blk_truth = [None] * (P + 1)
        self.blk_pub_step = [-10] * (P + 1)
        self.blk_pub_uid = [-1] * (P + 1)
        self.blk_pub_decode = [False] * (P + 1)
        self.cache = {}                  # key -> [block ids]
        # ---- worker side, shared metadata (vllm/v1/worker/gpu/states.py) ----------------
        self.free_indices = list(range(NR))    # states.py:30
        self.slot_req = [None] * NR
        self.state_idx = [-1] * NR             # MambaHybridModelState._mamba_state_idx_gpu
        # ---- World A buffers (gdn_record_commit.py:418-427): rows = spec-row index i_n ------
        RA = NR + 8
        self.contA = [[0] * (P + 1) for _ in range(NLANE)]
        self.A_u = [[[None] * T_REC for _ in range(RA)] for _ in range(NLANE)]
        self.A_kd = [[[None] * T_REC for _ in range(RA)] for _ in range(NL)]
        self.A_src = [[-1] * RA for _ in range(NL)]
        self.A_rrow = [[0] * RA for _ in range(NL)]
        self.A_count = [0] * NL
        self.A_valid = [0] * NL
        # ---- World B buffers (D-030 spec) -----------------------------------------------------
        self.contB = [[0] * (P + 1) for _ in range(NLANE)]
        RB = 2 * NR + 8                  # rows 0..NR-1 = slots, NR = scratch, NR+1.. = control d
        self.B_u = [[[None] * T_REC for _ in range(RB)] for _ in range(NLANE)]        # rec_u, single cell
        self.B_kd = [[[[None] * T_REC for _ in range(RB)] for _ in range(2)] for _ in range(NL)]  # rec_k/decay[2]
        self.B_src = [[-1] * RB for _ in range(NL)]          # src_slot[NR+1] per layer, by r
        self.pend_n = [0] * (NR + 1)
        self.pend_h = [0] * (NR + 1)
        self.recorded = [0] * RB
        self.rec_tokens = [0] * RB
        self.req_key = [-1] * (NR + 8)
        self.book_due = False
        self.G = 0                       # control c: the single global parity bit
        self.rec_row = list(range(NR + 1))   # control d: where slot r's records were last written
        self.ptok = [None] * (NR + 1)    # check 4: live deferral token per slot
        self.ptok_serial = 0
        self.eager_done = None
        # ---- results --------------------------------------------------------------------------
        self.cov = dict.fromkeys(COVER_KEYS, 0)
        self.viol = []                   # World B (spec) violations
        self.violA = []                  # World A vs ground truth (model sanity)
        self.u = 0

    # ------------------------------------------------------------------------- abstract states
    def adv(self, S, tok):
        if S < 0:
            return S
        k = (S, tok)
        v = self.ST.get(k)
        if v is None:
            v = self.ST[k] = self.next_id
            self.next_id += 1
        return v

    def poison(self):
        self.npois -= 1
        return self.npois

    def apply(self, S, u, kd):
        """Replay one record (tl.fma(u, k, S*decay), gdn_record_commit.py:226-229) abstractly."""
        if S < 0:
            return S
        if u is None or kd is None or u[0] != kd or u[1] != S:
            return self.poison()
        return self.adv(S, u[2])

    def truth(self, X, lane, c):
        tr = X.tr[lane]
        if len(tr) <= c:
            seq, adv = X.seq, self.adv
            S = tr[-1]
            for i in range(len(tr) - 1, c):
                S = adv(S, seq[i])
                tr.append(S)
        return tr[c]

    # ------------------------------------------------------------------------- reporting
    def v(self, kind, **kw):
        if len(self.viol) < 50:
            kw.update(type=kind, step=self.u, seed=self.seed)
            self.viol.append(kw)
        else:
            self.viol.append({"type": kind})
        if self.logs is not None:
            self.logs.append("VIOLATION %s %s" % (kind, kw))

    def vA(self, kind, **kw):
        kw.update(type=kind, step=self.u, seed=self.seed)
        self.violA.append(kw)

    def lg(self, msg):
        if self.logs is not None:
            self.logs.append("u=%d %s" % (self.u, msg))

    # ------------------------------------------------------------------------- writes (check 3)
    def wr(self, cont, lane, blk, val, writer, what):
        """Every GDN state write goes through here: it must target a real block owned by the writing
        request and not yet published (published blocks are shared, read-only prefix-cache entries)."""
        if blk <= NULL:
            self.v("write_null_block", what=what)
            return
        if writer is None:
            self.v("write_by_unowned_row", what=what, blk=blk)
        elif self.blk_owner[blk] != writer or self.blk_ref[blk] < 1:
            self.v("write_foreign_block", what=what, blk=blk, writer=writer, owner=self.blk_owner[blk])
        elif self.blk_key[blk] is not None:
            self.v("write_published_block", what=what, blk=blk)
        cont[lane][blk] = val

    def row_ok(self, rr, writer, what):
        """Record-row writes: row rr must be the writer's own slot row or the scratch row (I6)."""
        if rr == self.SCR or (rr > self.SCR and self.control == "d_rows_by_batch_row" and writer is not None):
            return
        owner = self.slot_req[rr] if rr < self.NR else None
        if writer is None or owner is None or owner.uid != writer:
            self.v("record_row_foreign_write", what=what, row=rr, writer=writer,
                   owner=None if owner is None else owner.uid)

    # ------------------------------------------------------------------------- block pool
    def alloc(self, X):
        """BlockPool.get_new_blocks: pop the LRU free block, evicting its prefix-cache entry."""
        if not self.free_q:
            return None
        b = self.free_q.popleft()
        k = self.blk_key[b]
        if k is not None:
            lst = self.cache[k]
            lst.remove(b)
            if not lst:
                del self.cache[k]
            self.blk_key[b] = None
            self.blk_truth[b] = None
            self.cov["evictions"] += 1
        self.blk_ref[b] = 1
        self.blk_owner[b] = X.uid
        p = self.poison()   # a reused block holds garbage until written
        for lane in range(NLANE):
            self.contA[lane][b] = p
            self.contB[lane][b] = p
        return b

    def release(self, b):
        if b <= NULL:
            return
        self.blk_ref[b] -= 1
        if self.blk_ref[b] == 0:
            self.free_q.append(b)

    def touch(self, b):
        if self.blk_ref[b] == 0:
            self.free_q.remove(b)
        self.blk_ref[b] += 1

    def free_all(self, X):
        # KVCacheManager.free: reverse order, so tail blocks are evicted first
        for b in reversed(X.bt):
            self.release(b)
        X.bt = []

    def remove_skipped_blocks(self, X):
        """MambaManager.remove_skipped_blocks (single_type_kv_cache_manager.py:1634-1662 and the base
        :687-720 with get_num_skipped_tokens = num_computed - 1): free every column below
        cdiv(processed, bs) - 1 = (processed - 1) // bs. Here processed = C, the most eager choice
        (async scheduling frees on processed tokens, later: vllm/v1/core/kv_cache_manager.py:577-588)."""
        if X.C < 1:
            return
        lim = min((X.C - 1) // self.bs, len(X.bt))
        for c in range(lim):
            if X.bt[c] != NULL:
                self.release(X.bt[c])
                X.bt[c] = NULL

    def blocks_needed(self, X, last_col):
        return max(0, last_col + 1 - len(X.bt))

    def grow(self, X, last_col):
        """Allocate columns len(bt)..last_col (MambaManager.allocate_new_blocks, :1802-1928, with
        num_speculative_blocks = 0 under GDN_RC_SINGLE_SLOT: decode adds at most one column per step;
        a prefill chunk gets a real block at every boundary column it computes)."""
        while len(X.bt) <= last_col:
            b = self.alloc(X)
            assert b is not None
            X.bt.append(b)

    # ------------------------------------------------------------------------- prompts
    def new_prompt(self):
        """New request prompt: fresh, shared system prefix + tail, or multi-turn continuation of a
        live/finished conversation (preferring ones that published a block in the previous step, so
        hits land on blocks published by the eager / today's commit one step earlier)."""
        rnd, bs, V = self.rnd, self.bs, self.vocab
        tail = lambda a, b: [rnd.randrange(V) for _ in range(rnd.randint(a, b))]
        x = rnd.random()
        srcs = [X for X in self.reqs_live + self.done[-8:] if X.C >= bs]
        if srcs and x < 0.55:
            recent = [X for X in srcs if X.bt and X.pub_m and X.last_run == self.u - 1]
            Y = rnd.choice(recent) if recent and rnd.random() < 0.7 else rnd.choice(srcs)
            if rnd.random() < 0.3 and Y.pub_m > 0:
                # exactly one token past a published boundary: full hit + 1-token tail, which runs
                # as a spec row (model_runner.py:1426-1438, prefill_runs_as_decode)
                m = rnd.randint(1, Y.pub_m)
                return Y.seq[:m * bs] + tail(1, 1), "multiturn_tail1"
            return Y.seq[:Y.C + 1] + tail(0, 3), "multiturn"
        if x < 0.85:
            return rnd.choice(self.prefixes) + tail(1, bs + 2 if bs < 576 else 24), "shared"
        if bs == 576:
            return rnd.choice(self.prefixes)[:520] + tail(30, 70), "fresh"
        return tail(1, 3 * bs), "fresh"

    # ------------------------------------------------------------------------- scheduling
    def plan_row(self, X):
        """Row for request X this step: ('prefill', E) or ('spec', T, drafts, n)."""
        rnd, bs, Tmax = self.rnd, self.bs, self.Tmax
        if X.C < X.L:
            rem = X.L - X.C
            if rem == 1 and X.C > 0:
                # one prompt token over existing context runs as a decode row, possibly padded with
                # placeholder drafts (model_runner.py:1426-1438)
                T = 1 if rnd.random() < 0.5 else rnd.randint(1, Tmax)
                n = 1 if rnd.random() < 0.6 else rnd.randint(1, T)
                return ("spec", T, [rnd.randrange(self.vocab) for _ in range(T - 1)], n, True, T)
            # intermediate chunk ends are block aligned (vllm/v1/core/sched/scheduler.py:620-635);
            # starts are aligned too (0 or a hit length), so a non-final chunk is >= 1 whole block
            E = min(X.L, (X.C // bs + rnd.randint(1, 3)) * bs)
            return ("prefill", E)
        T = Tmax if rnd.random() < 0.4 else rnd.randint(1, Tmax)    # AV / static table widths
        # the scheduler allocates for 1 + k tokens, AV trims the verified width afterwards
        # (model_runner.py:1415-1424), so the block table may hold a column past the running one
        Ts = T if rnd.random() < 0.6 else rnd.randint(T, Tmax)
        if rnd.random() < self.p_n0:
            n = 0       # num_sampled = 0 on a spec row: today's commit replays nothing
        elif rnd.random() < 0.3:
            n = T
        else:
            n = rnd.randint(1, T)
        return ("spec", T, [rnd.randrange(self.vocab) for _ in range(T - 1)], n, False, Ts)

    def row_last_col(self, X, plan):
        """Last block column the scheduler allocates for this row (KVCacheManager.allocate_slots with
        num_tokens_main_model = computed + scheduled, :571-631)."""
        if plan[0] == "prefill":
            return (plan[1] - 1) // self.bs
        return (X.C + plan[5] - 1) // self.bs

    def lookup_hit(self, X):
        """MambaManager.find_longest_cache_hit (:1525-1552): right to left over block boundaries
        m*bs <= L - 1, first (= deepest) cached block wins."""
        bs = self.bs
        for m in range((X.L - 1) // bs, 0, -1):
            key = self.truth(X, 0, m * bs)
            blks = self.cache.get(key)
            if blks:
                return m, self.rnd.choice(blks)
        return 0, NULL

    def preempt(self, X, forced):
        """Scheduler._preempt_request (V1 recompute): blocks freed (published ones stay cached),
        slot freed by the worker this step (preempted_req_ids, model_runner.py:1262-1269)."""
        self.cov["preempt"] += 1
        self.cov["forced_preempt"] += forced
        if X.slot >= 0 and self.pend_n[X.slot] > 0:
            self.cov["preempt_with_pending"] += 1
        X.preempted_after_cross = X.cross_after_skip_step >= self.u - 2
        self.free_all(X)
        self.reqs_live.remove(X)
        X.status = "preempted"
        self.preempted.append(X)
        self.lg("preempt %s slot=%d C=%d forced=%d" % (X.rid, X.slot, X.C, forced))

    # ------------------------------------------------------------------------- one real step
    def step(self):
        rnd, bs, NR = self.rnd, self.bs, self.NR
        u = self.u
        cov = self.cov
        if rnd.random() < self.p_dummy:
            self.dummy_step()
        cov["steps"] += 1
        cov["real_steps"] += 1
        # ---- scheduler: finished (update_from_output of the previous step) + aborts ----------
        gone = []                       # finished ∪ preempted this step: slots freed by the worker
        for X in list(self.reqs_live):
            if (X.C >= X.L and X.C >= X.max_len) or rnd.random() < self.p_finish:
                cov["finish"] += 1
                if self.pend_n[X.slot] > 0:
                    cov["finish_with_pending"] += 1
                self.free_all(X)
                self.reqs_live.remove(X)
                X.status = "done"
                self.done.append(X)
                gone.append(X)
                self.lg("finish %s slot=%d C=%d" % (X.rid, X.slot, X.C))
        # ---- scheduler: random preemption, then skips --------------------------------------------
        for X in list(self.reqs_live):
            if rnd.random() < self.p_preempt:
                self.preempt(X, False)
                gone.append(X)
        sched = []
        for X in self.reqs_live:
            if rnd.random() < self.p_skip:
                X.last_skip = u
                cov["skips"] += 1
                if self.pend_n[X.slot] > 0:
                    cov["skips_with_pending"] += 1
                    X.pend_skips += 1
                self.lg("skip %s slot=%d pend_n=%d" % (X.rid, X.slot, self.pend_n[X.slot]))
            else:
                sched.append(X)
        # ---- scheduler: allocate running requests first (oldest first); out of blocks ->
        #      preempt the newest running request (Scheduler.schedule, scheduler.py:810-900)
        plans = {}
        k = 0
        preempted_now = False
        while k < len(sched):
            X = sched[k]
            plan = self.plan_row(X)
            self.remove_skipped_blocks(X)
            need = self.blocks_needed(X, self.row_last_col(X, plan))
            while need > len(self.free_q):
                victim = self.reqs_live[-1]
                self.preempt(victim, True)
                gone.append(victim)
                preempted_now = True
                if victim in sched:
                    i = sched.index(victim)
                    sched.pop(i)
                    plans.pop(victim.uid, None)
                    if i < k:
                        k -= 1
                if victim is X:
                    break
            if X.status != "live":
                continue
            self.grow(X, self.row_last_col(X, plan))
            plans[X.uid] = plan
            k += 1
        # ---- scheduler: new and resumed requests (only if nothing was preempted this step) ------
        new = []
        if not preempted_now:
            while len(self.reqs_live) + len(new) < NR and rnd.random() < self.p_new:
                if self.preempted and rnd.random() < 0.6:
                    X = self.preempted[0]
                    resumed = True
                else:
                    self.uid_ctr += 1
                    seq, kind = self.new_prompt()
                    X = Req(self.uid_ctr, seq, 0, kind)
                    X.max_len = X.L + rnd.randint(4, 60 if bs < 576 else 40)
                    resumed = False
                if resumed:
                    # resume = a new request over all known tokens (prefill_len > prompt_len,
                    # states.py:43-51); same request id
                    Y = Req(X.uid, X.seq, X.max_len, "resume")
                    Y.preempted_after_cross = X.preempted_after_cross
                    Y.L = len(Y.seq)
                    Xn = Y
                else:
                    Xn = X
                Xn.tr = [[lane + 1] for lane in range(NLANE)]
                m, hb = self.lookup_hit(Xn)
                Xn.C = m * bs
                Xn.bt = [NULL] * max(m - 1, 0) + ([hb] if m else [])
                plan = self.plan_row(Xn)
                need = self.blocks_needed(Xn, self.row_last_col(Xn, plan))
                if need > len(self.free_q) - (1 if (m and self.blk_ref[hb] == 0) else 0):
                    break       # cannot be scheduled now (stays waiting)
                if resumed:
                    self.preempted.pop(0)
                    cov["resume"] += 1
                Xn.status = "live"
                if m:
                    self.touch(hb)
                    Xn.hit_blk, Xn.hit_m = hb, m
                    self.check_cached_block(hb, "hit_lookup", Xn)
                    cov["prefix_hits"] += 1
                    if resumed and self.blk_pub_uid[hb] == Xn.uid:
                        cov["resume_hit_own"] += 1
                        if Y.preempted_after_cross:
                            cov["redteam_skip_cross_preempt_resume_hit"] += 1
                    if self.blk_pub_decode[hb]:
                        cov["hits_on_decode_ckpt"] += 1
                    for Z in self.reqs_live:
                        if Z is not Xn and Z.slot >= 0 and Z.bt and 0 <= self.state_idx[Z.slot] < len(Z.bt) \
                                and Z.bt[self.state_idx[Z.slot]] == hb:
                            cov["hits_on_owner_running_block"] += 1
                    if self.blk_pub_step[hb] == u - 1:
                        cov["hits_prev_step_block"] += 1
                        owner = next((Z for Z in self.reqs_live if Z.uid == self.blk_pub_uid[hb]), None)
                        if owner is None or owner not in sched:
                            cov["hits_prev_step_owner_absent"] += 1
                        if owner is not None and owner.cross_after_skip_step == u - 1:
                            cov["redteam_skip_cross_hit"] += 1
                self.grow(Xn, self.row_last_col(Xn, plan))
                plans[Xn.uid] = plan
                new.append(Xn)
                self.lg("admit %s kind=%s L=%d hit=%d blk=%d plan=%s" % (Xn.rid, Xn.kind, Xn.L, m * bs, hb, plan[:2]))
        self.reqs_live.extend(new)
        rows = [X for X in sched if X.status == "live"] + new
        # ---- worker: execute_model -----------------------------------------------------------------
        self.execute_model(gone, new, rows, plans)
        self.u += 1

    # ------------------------------------------------------------------------- worker
    def entry_hooks(self):
        """execute_model entry: A reset_flags (gdn_record_commit.py:771-788); B clears recorded and
        raises if the previous real step's bookkeeping never ran (D-030 step 1)."""
        for L in range(NL):
            self.A_valid[L] = 0
        for i in range(len(self.recorded)):
            self.recorded[i] = 0
        if self.book_due:
            self.v("book_due_guard")
            raise GuardRaise()

    def execute_model(self, gone, new, rows, plans):
        rnd, bs, NR, SCR, ctl = self.rnd, self.bs, self.NR, self.SCR, self.control
        cov = self.cov
        self.entry_hooks()
        # finish_requests: sorted(finished ∪ preempted) -> free slots (model_runner.py:1255-1269)
        freed_now = set()
        for X in sorted(gone, key=lambda Z: Z.rid):
            s = X.slot
            self.free_indices.append(s)          # states.py:127-134
            self.slot_req[s] = None
            self.ptok[s] = None                  # the old request's deferral dies with it
            freed_now.add(s)
        # add_requests (model_runner.py:1284-1325): LIFO slot, state_idx seed, C3b reset hook
        for X in new:
            s = self.free_indices.pop()          # states.py:99-100
            X.slot = s
            self.slot_req[s] = X
            cov["slot_reuse"] += 1
            if s in freed_now:
                cov["slot_reuse_same_step"] += 1
            if self.pend_n[s] > 0:
                cov["slot_reuse_with_pending"] += 1
                if plans[X.uid][0] == "spec":
                    cov["first_step_spec_in_reused_pending_slot"] += 1
            # mamba_hybrid.py:123-136: seed the running column from the resumed/prefilled position
            self.state_idx[s] = (X.C - 1) // bs
            if ctl != "a_no_pend_reset":
                self.pend_n[s] = 0               # D-030 step 2 (I3)
        if not rows:
            return
        # prepare_inputs: rows reorder every step (sort_batch_req_ids, model_runner.py:2579-2591, keys on
        # per-step token counts); a random permutation is a superset of those orders
        rnd.shuffle(rows)
        R = len(rows)
        spec_rows, prefill_rows = [], []
        for i, X in enumerate(rows):
            X.row = i
            plan = plans[X.uid]
            if plan[0] == "spec":
                spec_rows.append(i)
            else:
                if self.pend_n[X.slot] > 0 and ctl not in ("a_no_pend_reset",):
                    self.v("pending_on_nonrecord_row", rid=X.rid)   # I7
                prefill_rows.append(i)
        mixed = bool(prefill_rows)
        cov["mixed_steps" if mixed else "fused_steps"] += 1
        cov["rows_spec"] += len(spec_rows)
        cov["rows_prefill"] += len(prefill_rows)
        pad = 0
        if not mixed and rnd.random() < self.p_pad:
            pad = rnd.randint(1, 3)      # FULL graph padding rows: 0 tokens, NULL state (gdn_attn.py:639-665)
            cov["rows_pad"] += pad
        # ---- preprocess_state hook (real steps only, model_runner.py:1918-1937) -----------------------
        for i in range(R):
            self.req_key[i] = rows[i].slot
        for i in range(R, len(self.req_key)):
            self.req_key[i] = -1
        self.book_due = True
        self.precopy(rows, plans)
        # ---- forward: per layer, spec rows (record kernel) then prefill rows -------------------------
        # programs: (i_n, batch row, src block, tokens, uid of the request that really owns the row)
        progs = []
        for i_n, row in enumerate(spec_rows if mixed else range(R)):
            X = rows[row]
            plan = plans[X.uid]
            toks = [X.seq[X.C]] + plan[2]
            src = X.bt[self.state_idx[X.slot]]                # state_indices[i_n, 0]
            progs.append((i_n, row, src, toks, X.uid))
            if plan[4]:
                cov["tail_spec_rows"] += 1
        for p in range(pad):
            progs.append((R + p, R + p, NULL, [], None))
        n_req = len(progs)
        s0A = {}
        for L in range(NL):
            if progs:       # no spec rows -> the record kernel is not launched (valid stays 0)
                wids = [[self.new_w() for _ in pr[3]] for pr in progs]
                self.a_record(L, progs, wids, n_req, s0A)
                self.b_record(L, progs, wids, s0A, dummy=False)
            for row in prefill_rows:
                self.prefill(L, rows[row], plans[rows[row].uid][1])
        # ---- sampling + post_update (input_batch.py:566-633: C += query_len - num_rejected) --------
        num_sampled = [0] * R
        for i, X in enumerate(rows):
            plan = plans[X.uid]
            if plan[0] == "spec":
                n = plan[3]
                num_sampled[i] = n
                if n >= 1:
                    X.seq = X.seq[:X.C + 1] + plan[2][:n - 1] + [rnd.randrange(self.vocab)]
                    X.C += n
                else:
                    cov["n0"] += 1
            else:
                E = plan[1]
                X.C = E
                if E == X.L:
                    num_sampled[i] = 1
                    X.seq = X.seq + [rnd.randrange(self.vocab)]
            X.last_run = self.u
        # ---- postprocess_state hook ---------------------------------------------------------------------
        self.a_commit(rows, num_sampled)
        fault = None
        if ctl in ("e1_book_skipped_once", "e2_book_twice", "e3_book_skipped_guard") and not self.fault_done \
                and self.u >= self.fault_from and any(num_sampled[r] > 0 for r in spec_rows):
            fault = ctl
            self.fault_done = True
        if fault == "e3_book_skipped_guard":
            return                                # whole hook skipped: book_due stays set
        if fault != "e1_book_skipped_once":
            eager = self.bookkeeping(rows, num_sampled, R)
            if fault == "e2_book_twice":
                eager += self.bookkeeping(rows, num_sampled, R, again=True)
            self.eager_commit(eager)
        self.book_due = False
        # ---- after the step: publication (prefix cache) + checks --------------------------------------
        self.publish(rows, plans)
        self.check_live()
        self.check_cache()

    def new_w(self):
        self.wctr += 1
        return self.wctr

    # ------------------------------------------------------------------------- preprocess / precopy
    def precopy(self, rows, plans):
        """preprocess_mamba_align_fused_kernel (vllm/v1/worker/mamba_utils.py:510-559): src_col =
        previous running column, new column = ceil((C + query_len) / bs) - 1 (:555); then
        precopy_mamba_align_fused_kernel (:562-648): unless src_col < 0 or src_col == dst_col (:619),
        copy the temporal state
        bt[src_col] -> bt[dst_col] in EITHER direction (token bias 0: ZERO_TEMPORAL_TOKEN_BIAS,
        gdn_record_commit.py:889-890)."""
        bs = self.bs
        for X in rows:
            s = X.slot
            plan = plans[X.uid]
            qlen = (plan[1] - X.C) if plan[0] == "prefill" else plan[1]
            src_col = self.state_idx[s]
            dst_col = (X.C + qlen + bs - 1) // bs - 1
            self.state_idx[s] = dst_col
            if src_col < 0 or src_col == dst_col:
                continue
            sb, db = X.bt[src_col], X.bt[dst_col]
            if sb <= NULL:
                self.v("precopy_from_null", rid=X.rid, col=src_col)
            if X.hit_blk and sb == X.hit_blk:
                self.check_cached_block(sb, "hit_precopy_read", X)
                X.hit_blk = NULL
            pend = self.pend_n[s] > 0
            if dst_col > src_col:
                self.cov["migr_fwd"] += 1
                self.cov["migr_fwd_pending"] += pend
            else:
                self.cov["migr_back"] += 1
                self.cov["migr_back_pending"] += pend
            for lane in range(NLANE):
                self.wr(self.contA, lane, db, self.contA[lane][sb], X.uid, "precopy")
                self.wr(self.contB, lane, db, self.contB[lane][sb], X.uid, "precopy")

    # ------------------------------------------------------------------------- prefill rows
    def prefill(self, L, X, E):
        """Non-spec prefill chunk [C, E): initial state from the running block if C > 0 (has initial
        state), else fresh; the state at every block boundary inside the chunk goes to that boundary's
        column, the final state to the running block. Identical in both worlds (no records)."""
        bs = self.bs
        C = X.C
        run_blk = X.bt[(E - 1) // bs]
        for cont in (self.contA, self.contB):
            for v in range(NT):
                lane = L * NT + v
                S = cont[lane][run_blk] if C > 0 else lane + 1
                ok = S == self.truth(X, lane, C)
                b = (C // bs + 1) * bs
                while b < E:
                    val = self.truth(X, lane, b) if ok else self.poison()
                    self.wr(cont, lane, X.bt[b // bs - 1], val, X.uid, "prefill_ckpt")
                    b += bs
                val = self.truth(X, lane, E) if ok else self.poison()
                self.wr(cont, lane, run_blk, val, X.uid, "prefill_final")

    # ------------------------------------------------------------------------- World A record kernel
    def a_record(self, L, progs, wids, n_req, s0A):
        """Today's record kernel (gdn_record_commit.py:102-174, SINGLE_SLOT): record row = i_n."""
        uA, kdA = self.A_u, self.A_kd[L]
        for (i_n, row, src, toks, _), ws in zip(progs, wids):
            self.A_rrow[L][i_n] = row                     # :112-115
            if not toks:
                self.A_src[L][i_n] = -1                   # :118-121
                continue
            self.A_src[L][i_n] = src                      # :133-134
            if src <= NULL:
                continue                                  # :135-140
            for v in range(NT):
                lane = L * NT + v
                S = self.contA[lane][src]
                s0A[(lane, i_n)] = S
                urow = uA[lane][i_n]
                for t, tok in enumerate(toks):
                    urow[t] = (ws[t], S, tok)             # :164-165
                    if v == 0:
                        kdA[i_n][t] = ws[t]               # :166-168
                    S = self.adv(S, tok)
        self.A_valid[L] = 1                               # :106-108
        self.A_count[L] = n_req

    # ------------------------------------------------------------------------- World A commit
    def a_commit(self, rows, num_sampled):
        """commit_kernel (gdn_record_commit.py:176-241) with ALIGN_BOUNDARY and SINGLE_ALIGN."""
        bs = self.bs
        for L in range(NL):
            if not self.A_valid[L]:
                continue                                  # :183-184
            for i_n in range(self.A_count[L]):            # :185-186
                src = self.A_src[L][i_n]
                row = self.A_rrow[L][i_n]
                if src <= 0:
                    continue
                n = num_sampled[row]
                if n <= 0 or n > T_REC:
                    continue                              # :190-191
                X = rows[row]
                dst = src                                 # single slot: dst_slots = src (:170-171)
                C = X.C                                   # num_computed after the step (:205)
                running = C - n + 1
                aligned = (C // bs) * bs
                bias = aligned - running if aligned >= running else -1
                col = max(aligned // bs - 1, 0)
                ck = X.bt[col] if col < len(X.bt) else NULL
                bdst = ck if (bias >= 0 and ck > 0 and ck != dst) else -1     # :213-215
                for v in range(NT):
                    lane = L * NT + v
                    S = self.contA[lane][src]
                    urow, kdrow = self.A_u[lane][i_n], self.A_kd[L][i_n]
                    for t in range(n):
                        S = self.apply(S, urow[t], kdrow[t])
                        if t == bias and bdst > 0:
                            self.wr(self.contA, lane, bdst, S, X.uid, "A_ckpt")   # :233-235
                    self.wr(self.contA, lane, dst, S, X.uid, "A_final")           # :241

    # ------------------------------------------------------------------------- World B record kernel
    def b_rr(self, r):
        """Row of a program's lead writes and records: r if r >= 0 else the scratch row NR
        (D-030 step 4, 2.6 item 1)."""
        if r < 0:
            return 0 if self.control == "f_pad_to_row0" else self.SCR
        return r

    def b_rec_row(self, rr, row):
        """Row of the record buffers (u, k/decay): the slot row; control d keys them by batch row
        (a separate row space NR+1+row so it does not alias slot rows)."""
        if self.control == "d_rows_by_batch_row" and rr != self.SCR:
            return self.NR + 1 + row
        return rr

    def read_half(self, r):
        ctl = self.control
        if ctl == "c_global_parity":
            return self.G
        if ctl == "i_single_kd_buffer":
            return 0
        return self.pend_h[r]

    def write_half(self, rr):
        ctl = self.control
        if ctl == "c_global_parity":
            return 1 - self.G
        if ctl == "i_single_kd_buffer":
            return 0
        return 1 - self.pend_h[rr]

    def b_record(self, L, progs, wids, s0A, dummy):
        """C3b record kernel, one call per layer: r = req_key[batch row], rr = r or NR; read S0 from
        the running block; if r >= 0 and pend_n[r] > 0, replay pend_n[r] records of half pend_h[r]
        and write S back (prologue); then the unchanged verify loop writing u (single cell) and, from
        tile 0, k/decay into half 1 - pend_h[rr]; lead writes recorded/rec_tokens/src_slot by rr."""
        rnd, ctl = self.rnd, self.control
        order = list(range(len(progs)))
        rnd.shuffle(order)
        for idx in order:
            i_n, row, src, toks, writer = progs[idx]
            ws = wids[idx]
            r = self.req_key[row]
            rr = self.b_rr(r)
            rrec = self.b_rec_row(rr, row)
            # owner = whoever holds slot r now (what the kernel believes); writer = the request that
            # really owns this batch row (None for padding / dummy rows): check 3 uses the latter
            owner = self.slot_req[r] if 0 <= r < self.NR else None
            # lead program (i_v == 0, i_hv == 0): src_slot first (:116-121, :133-134 moved to rr)
            self.row_ok(rr, writer, "src_slot")
            if not toks:
                self.B_src[L][rr] = -1
                continue
            self.B_src[L][rr] = src
            if src <= NULL:
                continue
            # parity halves: the prologue reads half pend_h[r], records go to half 1 - pend_h[rr]
            h_read = self.read_half(r) if r >= 0 else 0
            h_write = self.write_half(rr)
            # where the prologue looks for r's pending records (control d: today's batch row)
            rd_row = rrec if ctl == "d_rows_by_batch_row" else r
            S = [0] * NT
            for ph, v in rnd.choice(INTERLEAVE):
                lane = L * NT + v
                if ph == 0:
                    # ---- prologue (tile v) ----
                    Sv = self.contB[lane][src]
                    if r >= 0:
                        pn = self.pend_n[r]
                        if pn > 0:
                            ur, kr = self.B_u[lane][rd_row], self.B_kd[L][h_read][rd_row]
                            for t in range(pn):
                                Sv = self.apply(Sv, ur[t], kr[t])
                            self.wr(self.contB, lane, src, Sv, writer, "prologue_writeback")
                            self.count_applied(r, lane, owner, dummy)
                            if ctl == "h_prologue_clears_pend":
                                self.pend_n[r] = 0
                    S[v] = Sv
                    if not dummy and (lane, i_n) in s0A and s0A[(lane, i_n)] != Sv:
                        self.v("verify_start_state_mismatch", lane=lane, row=row,
                               rid=None if owner is None else owner.rid)
                else:
                    # ---- verify loop (tile v), unchanged; records by rr ----
                    Sv = S[v]
                    self.row_ok(rrec, writer, "records")
                    ur = self.B_u[lane][rrec]
                    kr = self.B_kd[L][h_write][rrec]
                    for t, tok in enumerate(toks):
                        ur[t] = (ws[t], Sv, tok)
                        if v == 0:
                            kr[t] = ws[t]
                        Sv = self.adv(Sv, tok)
            # lead program, end: recorded / rec_tokens by rr
            self.row_ok(rr, writer, "recorded")
            self.recorded[rr] = 1
            self.rec_tokens[rr] = len(toks)
            if r >= 0:
                self.rec_row[r] = rrec

    def count_applied(self, r, lane, owner, dummy):
        """Check 4: the live deferral of slot r is applied once per lane, by its own request."""
        tok = self.ptok[r]
        self.cov["prologue_applied"] += lane == 0
        if dummy:
            self.v("prologue_in_dummy_step", slot=r)
        if tok is None:
            self.v("prologue_applied_no_live_deferral", slot=r,
                   rid=None if owner is None else owner.rid)
            return
        if owner is None or tok["uid"] != owner.uid:
            self.v("prologue_applied_foreign_deferral", slot=r)
        tok["applied"][lane] += 1
        if tok["applied"][lane] > 1:
            self.v("pending_applied_twice", slot=r, lane=lane)

    # ------------------------------------------------------------------------- World B bookkeeping
    def bias_of(self, C, n):
        running = C - n + 1
        aligned = (C // self.bs) * self.bs
        return aligned - running if aligned >= running else -1

    def bookkeeping(self, rows, num_sampled, R, again=False):
        """D-030 step 5 (grid = this step's rows): flip pend_h of recorded rows, then n <= 0 -> n0;
        n > rec_tokens -> err; crossing (bias >= 0) or R < MIN_R -> eager list, pend_n = 0; else
        defer pend_n = n. Not recorded: pend_n unchanged (err_nonrec if pending and sampled)."""
        ctl, cov = self.control, self.cov
        eager = []
        any_rec = False
        for row in range(R):
            X = rows[row]
            r = X.slot
            n = num_sampled[row]
            if not self.recorded[r]:
                if self.pend_n[r] > 0 and n > 0:
                    self.v("err_nonrec", rid=X.rid)
                continue
            any_rec = True
            # check 4: the deferral this step's prologue consumed must have been applied once per lane
            tok = self.ptok[r]
            if tok is not None and not again:
                if any(a != 1 for a in tok["applied"]):
                    self.v("pending_not_applied_once", rid=X.rid, applied=list(tok["applied"]))
                self.ptok[r] = None
            if ctl != "c_global_parity":
                self.pend_h[r] ^= 1         # D-030 step 5: flip on every recorded row
            cross = self.bias_of(X.C, n) >= 0 if n > 0 else False
            if not again:
                cov["cross_rows"] += cross
            if n <= 0:
                self.pend_n[r] = 0
            elif n > self.rec_tokens[r]:
                self.pend_n[r] = 0
                self.v("err_n", rid=X.rid)
            elif (cross and ctl != "b_never_eager") or R < self.MIN_R:
                eager.append((r, n))
                self.pend_n[r] = 0
                if not again:
                    cov["eager_cross" if cross else "eager_minR"] += 1
            else:
                self.pend_n[r] = n
                if not again:
                    cov["deferred"] += 1
                    cov["crossings_deferred"] += cross
                self.ptok_serial += 1
                self.ptok[r] = {"uid": X.uid, "n": n, "serial": self.ptok_serial, "applied": [0] * NLANE}
        if ctl == "c_global_parity" and any_rec:
            self.G ^= 1
        if R < self.MIN_R and not again:
            cov["minR_steps"] += 1
        return eager

    def eager_commit(self, eager):
        """D-030 eager kernel (all layers): from state[src_slot[r]], replay n records of half
        pend_h[r], checkpoint bt[r, aligned/bs - 1] under today's SINGLE_ALIGN condition, final
        state into the running block (gdn_record_commit.py:203-241 formulas)."""
        bs, ctl = self.bs, self.control
        seen = set()
        for r, n in eager:
            if r in seen:
                self.v("eager_twice", slot=r)
            seen.add(r)
            X = self.slot_req[r]
            rd = self.rec_row[r] if ctl == "d_rows_by_batch_row" else r
            h = self.read_half(r)
            for L in range(NL):
                src = self.B_src[L][r]
                if src <= 0:
                    continue
                dst = src
                C = X.C
                bias = self.bias_of(C, n)
                col = max((C // bs) * bs // bs - 1, 0)
                ck = X.bt[col] if col < len(X.bt) else NULL
                bdst = ck if (bias >= 0 and ck > 0 and ck != dst) else -1
                if L == 0 and bias >= 0:
                    self.cov["ck_null" if ck <= 0 else ("ck_eq_dst" if ck == dst else "ck_ne_dst")] += 1
                for v in range(NT):
                    lane = L * NT + v
                    S = self.contB[lane][src]
                    ur, kr = self.B_u[lane][rd], self.B_kd[L][h][rd]
                    for t in range(n):
                        S = self.apply(S, ur[t], kr[t])
                        if t == bias and bdst > 0:
                            self.wr(self.contB, lane, bdst, S, X.uid, "B_eager_ckpt")
                    self.wr(self.contB, lane, dst, S, X.uid, "B_eager_final")

    # ------------------------------------------------------------------------- dummy step
    def dummy_step(self):
        """A dummy execute_model between real steps (AV/C-024 profiling with real block ids, DP
        padding, graph capture): no scheduler output processing, no preprocess_state
        (model_runner.py:1837-1844, 1918-1937 vs 1948-1989), so the prepare_attn hook fills req_key
        with -1; idx_mapping = arange (input_batch.py:146-148) points at real slots; the record kernel
        runs; postprocess (commit / bookkeeping) never runs."""
        rnd, cov = self.rnd, self.cov
        cov["steps"] += 1
        cov["dummy_steps"] += 1
        cov["dummy_with_pending_live"] += any(self.pend_n[X.slot] > 0 for X in self.reqs_live)
        self.entry_hooks()
        Rd = rnd.randint(1, self.NR)
        cov["dummy_rows"] += Rd
        if self.control != "g_dummy_stale_req_key":
            for i in range(len(self.req_key)):
                self.req_key[i] = -1
        real = [b for b in range(1, self.pool + 1) if self.blk_ref[b] > 0]
        progs = []
        for i in range(Rd):
            src = rnd.choice(real) if real and rnd.random() < 0.8 else NULL
            toks = [rnd.randrange(self.vocab) for _ in range(rnd.randint(0, self.Tmax))]
            progs.append((i, i, src, toks, None))
        snapA = [lst[:] for lst in self.contA]
        snapB = [lst[:] for lst in self.contB]
        for L in range(NL):
            wids = [[self.new_w() for _ in pr[3]] for pr in progs]
            self.a_record(L, progs, wids, Rd, {})
            self.b_record(L, progs, wids, {}, dummy=True)
        if snapA != self.contA:
            self.vA("dummy_changed_state_A")
        if snapB != self.contB:
            self.v("dummy_changed_state_B")

    # ------------------------------------------------------------------------- publication / checks
    def publish(self, rows, plans):
        """A block becomes a prefix-cache entry once its request's computed tokens reach its end
        boundary; conservatively at the end of the step that computed it (the scheduler caches via
        allocate_slots, kv_cache_manager.py:642-646, or update_from_output, scheduler.py:2457-2471,
        both later in GPU stream order), hits allowed from the very next step."""
        bs, cov = self.bs, self.cov
        for X in rows:
            mmax = X.C // bs
            while X.pub_m < mmax:
                m = X.pub_m + 1
                X.pub_m = m
                col = m - 1
                blk = X.bt[col] if col < len(X.bt) else NULL
                if blk <= NULL or self.blk_key[blk] is not None:
                    continue
                truth = [self.truth(X, lane, m * bs) for lane in range(NLANE)]
                key = truth[0]
                for lane in range(NLANE):
                    a, b = self.contA[lane][blk], self.contB[lane][blk]
                    if a != truth[lane]:
                        self.vA("A_published_wrong", rid=X.rid, m=m, lane=lane)
                    if b != truth[lane]:
                        self.v("B_published_wrong", rid=X.rid, m=m, lane=lane, blk=blk)
                self.blk_key[blk] = key
                self.blk_truth[blk] = truth
                self.blk_pub_step[blk] = self.u
                self.blk_pub_uid[blk] = X.uid
                decode = plans[X.uid][0] == "spec"
                self.blk_pub_decode[blk] = decode
                self.cache.setdefault(key, []).append(blk)
                cov["publications"] += 1
                cov["pub_by_decode"] += decode
                if decode and X.last_skip == self.u - 1:
                    X.cross_after_skip_step = self.u     # red-team timeline: skip(u-1) -> cross(u)
                self.lg("publish %s m=%d blk=%d decode=%d" % (X.rid, m, blk, decode))

    def check_cached_block(self, blk, where, X):
        truth = self.blk_truth[blk]
        for lane in range(NLANE):
            if self.contA[lane][blk] != truth[lane]:
                self.vA("A_cached_block_wrong", where=where, blk=blk, lane=lane)
            if self.contB[lane][blk] != truth[lane]:
                self.v("B_cached_block_wrong", where=where, blk=blk, lane=lane,
                       rid=None if X is None else X.rid)

    def check_cache(self):
        for key, blks in self.cache.items():
            for blk in blks:
                if self.blk_key[blk] != key:
                    self.v("cache_index_corrupt", blk=blk)
                self.check_cached_block(blk, "cached", None)

    def logical_B(self, X, lane):
        """B's logical state of X: running block + pend_n records of the half the next prologue reads."""
        s = X.slot
        blk = X.bt[self.state_idx[s]]
        S = self.contB[lane][blk]
        pn = self.pend_n[s]
        if pn > 0:
            L = lane // NT
            h = self.read_half(s)
            rd = self.rec_row[s] if self.control == "d_rows_by_batch_row" else s
            ur, kr = self.B_u[lane][rd], self.B_kd[L][h][rd]
            for t in range(pn):
                S = self.apply(S, ur[t], kr[t])
        return S

    def check_live(self):
        bs = self.bs
        for X in self.reqs_live:
            s = X.slot
            col = self.state_idx[s]
            if col < 0 or col >= len(X.bt) or X.bt[col] <= NULL:
                self.v("running_block_missing", rid=X.rid, col=col)
                continue
            blk = X.bt[col]
            pn = self.pend_n[s]
            if pn > 0:
                # I2: no block boundary inside the pending run (C - pn, C]
                if (X.C // bs) * bs > X.C - pn:
                    self.v("I2_boundary_in_pending_run", rid=X.rid, C=X.C, pend=pn)
            for lane in range(NLANE):
                t = self.truth(X, lane, X.C)
                a = self.contA[lane][blk]
                if a != t:
                    self.vA("A_state_wrong", rid=X.rid, lane=lane, C=X.C)
                b = self.logical_B(X, lane)
                if b != t:
                    self.v("I1_logical_state_wrong", rid=X.rid, lane=lane, C=X.C, pend_n=pn,
                           slot=s, poisoned=b < 0)
                    break
            if X.last_run == self.u and X.pend_skips and pn >= 0:
                self.cov["pending_survived_skip"] += 1
                X.pend_skips = 0

    # ------------------------------------------------------------------------- driver
    def run(self, max_steps=None):
        steps = self.n_steps if max_steps is None else min(self.n_steps, max_steps)
        try:
            for _ in range(steps):
                self.step()
        except GuardRaise:
            pass
        return {
            "seed": self.seed, "control": self.control, "cov": self.cov, "viol": self.viol,
            "violA": self.violA, "cfg": {"bs": self.bs, "NR": self.NR, "MIN_R": self.MIN_R,
                                         "steps": steps, "pool": self.pool},
        }


# ----------------------------------------------------------------------------- predicate check
def predicate_check():
    """bias >= 0 (commit_kernel: aligned = (C // bs) * bs >= running = C - n + 1) <=> some multiple
    of bs lies in (C - n, C]; and when it holds, bias in [0, n - 1] indexes exactly that boundary."""
    bad, cases = [], 0
    for bs in (4, 16, 576):
        for C in range(1, 10 * bs):
            for n in range(1, 10):
                cases += 1
                running = C - n + 1
                aligned = (C // bs) * bs
                lhs = aligned >= running
                rhs = any(m % bs == 0 for m in range(C - n + 1, C + 1))
                if lhs != rhs:
                    bad.append((bs, C, n))
                elif lhs and n <= C:
                    bias = aligned - running
                    if not (0 <= bias <= n - 1 and running + bias == aligned):
                        bad.append((bs, C, n, "bias"))
    return {"ok": not bad, "cases": cases, "mismatches": bad[:10]}


# ----------------------------------------------------------------------------- parallel driver
def run_batch(args):
    seeds, control = args
    agg = {"n": 0, "steps": 0, "cov": dict.fromkeys(COVER_KEYS, 0), "viol": 0, "violA": 0,
           "viol_types": {}, "violA_types": {}, "first_viol": [], "first_violA": [], "detected": [],
           "bs_mix": {}}
    for seed in seeds:
        res = Traj(seed, control).run()
        agg["n"] += 1
        agg["steps"] += res["cfg"]["steps"]
        for k, x in res["cov"].items():
            agg["cov"][k] += x
        for key, val in (("bs", res["cfg"]["bs"]), ("NR", res["cfg"]["NR"]),
                         ("MIN_R>0", res["cfg"]["MIN_R"] > 0)):
            kk = "%s=%s" % (key, val)
            agg["bs_mix"][kk] = agg["bs_mix"].get(kk, 0) + 1
        if res["viol"]:
            agg["viol"] += len(res["viol"])
            for x in res["viol"]:
                agg["viol_types"][x["type"]] = agg["viol_types"].get(x["type"], 0) + 1
            if len(agg["first_viol"]) < 5:
                agg["first_viol"].append(res["viol"][0])
            agg["detected"].append((seed, res["viol"][0]["type"]))
        if res["violA"]:
            agg["violA"] += len(res["violA"])
            for x in res["violA"]:
                agg["violA_types"][x["type"]] = agg["violA_types"].get(x["type"], 0) + 1
            if len(agg["first_violA"]) < 5:
                agg["first_violA"].append(res["violA"][0])
    return agg


def merge(aggs):
    out = None
    for a in aggs:
        if out is None:
            out = a
            continue
        out["n"] += a["n"]
        out["steps"] += a["steps"]
        for k, x in a["cov"].items():
            out["cov"][k] += x
        for f in ("viol", "violA"):
            out[f] += a[f]
        for f in ("viol_types", "violA_types", "bs_mix"):
            for k, x in a[f].items():
                out[f][k] = out[f].get(k, 0) + x
        out["first_viol"] = (out["first_viol"] + a["first_viol"])[:5]
        out["first_violA"] = (out["first_violA"] + a["first_violA"])[:5]
        out["detected"] += a["detected"]
    return out


def pmap(pool, seeds, control, chunk):
    batches = [(seeds[i:i + chunk], control) for i in range(0, len(seeds), chunk)]
    if pool is None:
        return merge(map(run_batch, batches))
    return merge(pool.map(run_batch, batches))


REQUIRED_COVER = (
    "deferred", "eager_cross", "eager_minR", "ck_eq_dst", "ck_ne_dst", "migr_fwd", "migr_back",
    "migr_fwd_pending", "migr_back_pending", "skips_with_pending", "pending_survived_skip",
    "slot_reuse_with_pending", "slot_reuse_same_step", "prefix_hits", "hits_prev_step_block",
    "hits_prev_step_owner_absent", "hits_on_decode_ckpt", "preempt_with_pending", "resume_hit_own",
    "n0", "rows_pad", "dummy_steps", "tail_spec_rows", "mixed_steps", "fused_steps",
    "finish_with_pending", "evictions", "redteam_skip_cross_hit",
    "redteam_skip_cross_preempt_resume_hit", "hits_on_owner_running_block",
    "first_step_spec_in_reused_pending_slot", "dummy_with_pending_live", "forced_preempt",
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))
    ap.add_argument("--control-budget", type=int, default=3000)
    ap.add_argument("--repro", type=int, default=None, help="print the event log of one seed")
    ap.add_argument("--control", default=None)
    args = ap.parse_args()

    if args.repro is not None:
        t = Traj(args.repro, args.control, log=True)
        res = t.run()
        print("\n".join(t.logs))
        print(json.dumps({k: res[k] for k in ("cfg", "viol", "violA")}, indent=1, default=str))
        return 0

    t0 = time.time()
    pred = predicate_check()
    ctx = None
    pool = None
    if args.workers > 1:
        import multiprocessing as mp
        ctx = mp.get_context("fork")
        pool = ctx.Pool(args.workers)
    try:
        seeds = list(range(args.seed0, args.seed0 + args.n))
        main_res = pmap(pool, seeds, None, max(1, len(seeds) // (4 * max(1, args.workers))))
        t_main = time.time() - t0
        controls = {}
        for ci, (name, desc) in enumerate(CONTROLS.items()):
            base = 10_000_000 + 100_000 * ci
            found = None
            tried = 0
            n_det = 0
            types = {}
            step = 240
            while tried < args.control_budget and found is None:
                batch = list(range(base + tried, base + min(tried + step, args.control_budget)))
                agg = pmap(pool, batch, name, max(1, len(batch) // (2 * max(1, args.workers))))
                n_det += len(agg["detected"])
                for seed, typ in sorted(agg["detected"]):
                    if found is None:
                        found = (seed, typ)
                for k, x in agg["viol_types"].items():
                    types[k] = types.get(k, 0) + x
                tried += len(batch)
            by_check = {}
            for k, x in types.items():
                c = CHECK_OF.get(k, "other")
                by_check.setdefault(c, {})[k] = x
            controls[name] = {
                "description": desc, "detected": found is not None,
                "trajectories_tried": tried,
                "detection_rate": round(n_det / max(tried, 1), 3),
                "first_detecting_seed": None if found is None else found[0],
                "trajectories_until_detection": None if found is None else found[0] - base + 1,
                "first_check": None if found is None else found[1],
                "state_checks_fired": any(c in by_check for c in ("check1_state", "check2_published")),
                "checks_fired": by_check,
            }
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    cov = main_res["cov"]
    missing = [k for k in REQUIRED_COVER if cov.get(k, 0) == 0]
    ok = (main_res["viol"] == 0 and main_res["violA"] == 0 and pred["ok"] and not missing
          and cov["crossings_deferred"] == 0 and all(c["detected"] for c in controls.values()))
    summary = {
        "model": "gdn_state_recovery/c3b_ref.py (D-030 P0, C3b-lite vs today's eager commit)",
        "pass": ok,
        "trajectories": main_res["n"],
        "steps": main_res["steps"],
        "seconds": {"main": round(t_main, 1), "total": round(time.time() - t0, 1)},
        "config_mix": {"trajectories_by_param": dict(sorted(main_res["bs_mix"].items())),
                       "layers": NL, "tiles_per_layer": NT, "T_max": "min(9, bs)",
                       "MIN_R": "0 (60%) or one of 1, 2, 3, NR, NR+1"},
        "coverage": cov,
        "coverage_missing": missing,
        "invariant_violations": {"world_B_total": main_res["viol"], "by_type": main_res["viol_types"],
                                 "first": main_res["first_viol"]},
        "world_A_vs_truth_violations": {"total": main_res["violA"], "by_type": main_res["violA_types"],
                                        "first": main_res["first_violA"]},
        "negative_controls": controls,
        "predicate_check": pred,
    }
    print(json.dumps(summary, indent=1, default=str))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
