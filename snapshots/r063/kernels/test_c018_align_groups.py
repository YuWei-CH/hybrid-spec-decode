"""C-018 regression (review finding 1): a state view registered AFTER the group mapping must commit
its boundary checkpoint through ITS OWN group's block table, on both commit paths.

Adapted from the reviewer's results/REV-001/test_review_align_groups.py, which asserted the buggy
outcome. Block layout per request: group 0 -> block 3, group 1 -> block 4, group 2 -> block 2.
State slots 1..3 are read back as [running, expected_checkpoint(block 2... see below), wrong_group].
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


def reset():
    rc._LAYERS.clear()
    rc._LAYER_GROUP.clear()
    rc._TABLE[0] = None
    rc._GROUPS_DONE[0] = False
    rc._FLAGS = None
    rc._STATS["buffers_per_layer"] = {}
    rc._MAX_REQS = 64
    rc._SINGLE_SLOT_ALIGN = True
    rc._NO_BOUNDARY = False
    rc._COMMIT_BATCHED = True
    rc._COMMIT_BATCH_MAX_R = 32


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
    shape = (8, 1, 32, 32)
    rc._buffers(torch.zeros(shape, device=device), 2, 1, 32, 32)   # first view, mapped by _layer_groups
    assert rc._layer_groups(ctx)
    state = torch.zeros(shape, device=device)
    buf = rc._buffers(state, 2, 1, 32, 32)                          # second view, AFTER the mapping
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
           "slots": ["running(1)", "own_group_checkpoint(2)", "group0_block(3)"], "observed": observed,
           "pass": observed == [2.0, 1.0, 0.0]}
    print(json.dumps(res), flush=True)
    return res["pass"]


def check_unmapped_raises():
    reset()
    rc._LAYER_GROUP["mapped"] = 0
    rc._CURRENT_LAYER[0] = "mapped"
    rc._buffers(torch.zeros((8, 1, 32, 32), device="cuda"), 2, 1, 32, 32)
    assert rc._layer_groups(SimpleNamespace(is_initialized=True))
    rc._CURRENT_LAYER[0] = "unmapped"
    try:
        rc._buffers(torch.zeros((8, 1, 32, 32), device="cuda"), 2, 1, 32, 32)
    except RuntimeError as e:
        print(json.dumps({"unmapped_layer_raises": True, "msg": str(e)}), flush=True)
        return True
    print(json.dumps({"unmapped_layer_raises": False}), flush=True)
    return False


if __name__ == "__main__":
    ok = all([check(1), check(64), check_unmapped_raises()])
    print(json.dumps({"C018_ALL_PASS": ok}))
    if not ok:
        raise SystemExit("C-018 regression FAILED")
