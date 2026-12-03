"""C-018 regression (review finding 1): a layer whose state arrives through a NEW VIEW after the group
mapping -- extend_kv_cache rebuilds every KV view over the same bytes (other storage, other
storage_offset, fewer slots) -- must keep its one record buffer (rebind, no second set) and commit
its boundary checkpoint through ITS OWN group's block table, on both commit paths. A second view
that does not alias the recorded one (what this test used to pass) must raise instead, within one KV
cache allocation; after a new allocation it is accepted, and the commit must use the new tensor and
the new group map (check_new_allocation).

Adapted from the reviewer's results/REV-001/test_review_align_groups.py, which asserted the buggy
outcome. Block layout per request: group 0 -> block 3, group 1 -> block 4, group 2 -> block 2.
State slots 1..3 are read back as [running, own_group_checkpoint, group0_block].
With the bug the late view wrote through group 0 (block 3): [2, 0, 1]. Fixed: [2, 1, 0].
num_reqs=1 takes the batched commit (C-008b, < GDN_RC_COMMIT_BATCH_MAX_R), num_reqs=64 the
per-layer loop. Exit code is non-zero on any failure.
"""

import json
import sys
from types import SimpleNamespace

import torch

sys.path.insert(0, "/opt/patches")
import gdn_record_commit as rc

SHAPE = (8, 1, 32, 32)   # [slots, HV, V, K]


def reset():
    rc._LAYERS.clear()
    rc._LAYER_GROUP.clear()
    rc._TABLE[0] = None
    rc._GROUPS_DONE[0] = False
    rc._FLAGS = None
    rc._STATS["buffers_per_layer"] = {}
    rc._STATS["rebinds"] = 0
    rc._KV_EPOCH[0] = 0
    rc._MAX_REQS = 64
    rc._SINGLE_SLOT_ALIGN = True
    rc._NO_BOUNDARY = False
    rc._COMMIT_BATCHED = True
    rc._COMMIT_BATCH_MAX_R = 32


def first_view(device):
    """The view the layer is first recorded through; it starts one slot into its allocation, so its
    storage_offset is non-zero."""
    return torch.zeros((SHAPE[0] + 1, *SHAPE[1:]), device=device)[1:]


def rebuilt_view(view, num_slots):
    """What extend_kv_cache hands the layer next: its bytes wrapped through DLPack (another storage
    that starts at the view's first byte) and as_strided, as vLLM rebuilds a committed segment. So
    data_ptr, dtype, strides and shape[1:] match the recorded view (gdn_record_commit._same_bytes),
    storage_offset and the slot count do not. as_strided also pins the strides: DLPack may
    normalise the stride of a size-1 dim (HV = 1 here)."""
    new = torch.from_dlpack(view[:num_slots]).as_strided((num_slots, *view.shape[1:]), view.stride())
    assert (new.data_ptr(), new.stride(), new.dtype) == (view.data_ptr(), view.stride(), view.dtype)
    assert new.storage_offset() != view.storage_offset(), (new.storage_offset(), view.storage_offset())
    return new


def check(num_reqs):
    device = "cuda"
    name = "layer-in-group-2"
    reset()
    rc._LAYER_GROUP[name] = 2
    rc._CURRENT_LAYER[0] = name
    tables = [torch.tensor([[block]], dtype=torch.int32, device=device) for block in (3, 4, 2)]
    ctx = SimpleNamespace(is_initialized=True, block_table_stride_req=1,
                          block_table_ptrs=torch.tensor([t.data_ptr() for t in tables],
                                                        dtype=torch.int64, device=device))
    first = first_view(device)
    buf0 = rc._buffers(first, 2, 1, 32, 32)                        # first view, mapped by _layer_groups
    assert rc._layer_groups(ctx)
    state = rebuilt_view(first, SHAPE[0] - 2)
    buf = rc._buffers(state, 2, 1, 32, 32)                          # same bytes, AFTER the mapping
    rebound = (buf is buf0 and buf["state"] is state and rc._STATS["rebinds"] == 1
               and rc._STATS["buffers_per_layer"] == {name: 1})
    for k in ("valid", "count", "src_slot", "dst_slots", "rec_u", "rec_k", "rec_decay"):
        buf[k].fill_(1)
    num_sampled = torch.tensor([2] + [0] * (num_reqs - 1), dtype=torch.int32, device=device)
    num_computed = torch.tensor([577] * num_reqs, dtype=torch.int32, device=device)
    req_idx = torch.zeros(num_reqs, dtype=torch.int32, device=device)
    rc.commit_all(num_sampled, num_computed, req_idx, block_size=576, ctx=ctx)
    torch.cuda.synchronize()
    observed = state[1:4, 0, 0, 0].tolist()
    path = "batched" if num_reqs < rc._COMMIT_BATCH_MAX_R else "per-layer loop"
    res = {"num_reqs": num_reqs, "commit_path": path, "late_view_group": buf.get("group"),
           "rebound_onto_one_buffer": rebound, "storage_offset": [first.storage_offset(), state.storage_offset()],
           "slots": ["running(1)", "own_group_checkpoint(2)", "group0_block(3)"], "observed": observed,
           "pass": rebound and observed == [2.0, 1.0, 0.0]}
    print(json.dumps(res), flush=True)
    return res["pass"]


def check_unmapped_raises():
    reset()
    rc._LAYER_GROUP["mapped"] = 0
    rc._CURRENT_LAYER[0] = "mapped"
    rc._buffers(torch.zeros(SHAPE, device="cuda"), 2, 1, 32, 32)
    assert rc._layer_groups(SimpleNamespace(is_initialized=True))
    rc._CURRENT_LAYER[0] = "unmapped"
    try:
        rc._buffers(torch.zeros(SHAPE, device="cuda"), 2, 1, 32, 32)
    except RuntimeError as e:
        print(json.dumps({"unmapped_layer_raises": True, "msg": str(e)}), flush=True)
        return True
    print(json.dumps({"unmapped_layer_raises": False}), flush=True)
    return False


def check_new_allocation(num_reqs):
    """The other side of check_non_alias_raises: after a NEW KV cache allocation
    (initialize_kv_cache -> _kv_cache_initialized) the layer may arrive with other bytes. Its one
    buffer rebinds, and the commit must write the new tensor (commit table rebuilt) through the new
    allocation's group (group map re-resolved): [2, 1, 0] as in check(), the old tensor untouched.
    A stale table writes the old tensor again, a stale group gives [2, 0, 1]."""
    device = "cuda"
    name = "layer-in-group-2"
    reset()
    tables = [torch.tensor([[block]], dtype=torch.int32, device=device) for block in (3, 4, 2)]
    ctx = SimpleNamespace(is_initialized=True, block_table_stride_req=1,
                          block_table_ptrs=torch.tensor([t.data_ptr() for t in tables],
                                                        dtype=torch.int64, device=device))
    num_sampled = torch.tensor([2] + [0] * (num_reqs - 1), dtype=torch.int32, device=device)
    num_computed = torch.tensor([577] * num_reqs, dtype=torch.int32, device=device)
    req_idx = torch.zeros(num_reqs, dtype=torch.int32, device=device)
    rc._LAYER_GROUP[name] = 0                                      # the previous allocation's map
    rc._CURRENT_LAYER[0] = name
    old = first_view(device)
    buf0 = rc._buffers(old, 2, 1, 32, 32)
    for k in ("valid", "count", "src_slot", "dst_slots", "rec_u", "rec_k", "rec_decay"):
        buf0[k].fill_(1)
    rc.commit_all(num_sampled, num_computed, req_idx, block_size=576, ctx=ctx)   # builds table, maps group 0
    torch.cuda.synchronize()
    old_after = old.clone()
    rc._kv_cache_initialized()
    rc._LAYER_GROUP[name] = 2                                      # the new allocation's map
    new = torch.zeros(SHAPE, device=device)                        # other bytes
    buf = rc._buffers(new, 2, 1, 32, 32)
    rc.commit_all(num_sampled, num_computed, req_idx, block_size=576, ctx=ctx)
    torch.cuda.synchronize()
    observed = new[1:4, 0, 0, 0].tolist()
    rebound = (buf is buf0 and buf["state"] is new and rc._STATS["rebinds"] == 1
               and rc._STATS["buffers_per_layer"] == {name: 1})
    res = {"num_reqs": num_reqs, "commit_path": "batched" if num_reqs < rc._COMMIT_BATCH_MAX_R else "per-layer loop",
           "rebound_onto_one_buffer": rebound, "old_after_its_commit": old_after[1:4, 0, 0, 0].tolist(),
           "old_untouched": bool(torch.equal(old, old_after)), "observed": observed}
    res["pass"] = (rebound and res["old_untouched"] and observed == [2.0, 1.0, 0.0]
                   and res["old_after_its_commit"] == [2.0, 0.0, 1.0])
    print(json.dumps({"new_allocation": res}), flush=True)
    return res["pass"]


def check_non_alias_raises():
    """A fresh tensor as the layer's second view (the old version of this test) would split its
    records across two state tensors: it must raise and leave the layer bound to its first view."""
    reset()
    name = "layer-in-group-2"
    rc._LAYER_GROUP[name] = 2
    rc._CURRENT_LAYER[0] = name
    first = first_view("cuda")
    rc._buffers(first, 2, 1, 32, 32)
    try:
        rc._buffers(torch.zeros(SHAPE, device="cuda"), 2, 1, 32, 32)
    except RuntimeError as e:
        ok = "does not alias" in str(e) and rc._LAYERS[name]["state"] is first
        print(json.dumps({"non_alias_view_raises": ok, "msg": str(e)}), flush=True)
        return ok
    print(json.dumps({"non_alias_view_raises": False}), flush=True)
    return False


if __name__ == "__main__":
    ok = all([check(1), check(64), check_unmapped_raises(), check_non_alias_raises(),
              check_new_allocation(1), check_new_allocation(64)])
    print(json.dumps({"C018_ALL_PASS": ok}))
    if not ok:
        raise SystemExit("C-018 regression FAILED")
