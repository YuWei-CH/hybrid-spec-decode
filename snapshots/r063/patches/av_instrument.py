"""Read-only instrumentation for vLLM's adaptive verification (R-008).

Behaviour is unchanged: we wrap two methods of AdaptiveVerificationManager and append
JSON lines to $AV_TRACE_PATH. Nothing happens unless that env var is set.

  - set_cost_curves: the profiled (size, ms) curves the budget optimizer uses.
  - get_num_tokens:  every Nth step, the batch size, scheduled drafts, chosen draft budget
                     and the *predicted* accepted drafts (sum of survival probabilities)
                     for the admitted slots vs. all slots, plus mean confidence by position.

Installed at image build time by `python av_instrument.py --apply`, which appends a
2-line hook to the end of vllm/v1/worker/gpu/spec_decode/adaptive_verification.py.
"""

import json
import os
import sys
import time

HOOK = (
    "\n# --- inco take-home instrumentation (inert unless AV_TRACE_PATH is set) ---\n"
    "# C-002 first (inert unless AV_REQUEST_AWARE=1), then C-001 wraps whatever is installed.\n"
    "import av_request_aware as _ara; _ara.install(AdaptiveVerificationManager)\n"
    "import av_instrument as _avi; _avi.install(AdaptiveVerificationManager)\n"
)
EVERY_N_STEPS = int(os.environ.get("AV_TRACE_EVERY", "10"))


def _write(rec):
    path = os.environ.get("AV_TRACE_PATH")
    if path:
        rec["pid"] = os.getpid()
        with open(path, "a") as f:
            f.write(json.dumps(rec) + "\n")


def install(manager_cls):
    if not os.environ.get("AV_TRACE_PATH"):
        return
    import numpy as np

    orig_set = manager_cls.set_cost_curves
    orig_get = manager_cls.get_num_tokens
    counter = {"n": 0}

    def set_cost_curves(self, draft_curve, verify_curve):
        orig_set(self, draft_curve, verify_curve)
        _write({"type": "cost_curves", "draft_curve": draft_curve, "verify_curve": verify_curve,
                "cudagraph_limit": self._cudagraph_limit,
                "num_speculative_steps": self.num_speculative_steps})

    def get_num_tokens(self, num_tokens_per_req, draft_tokens):
        out = orig_get(self, num_tokens_per_req, draft_tokens)
        counter["n"] += 1
        if counter["n"] % EVERY_N_STEPS:
            return out
        try:
            _, _, budget = self._batch_budget
            req_ids = list(num_tokens_per_req)
            sched = np.array([len(draft_tokens.get(r, ())) for r in req_ids])
            slots = np.array([self.req_states.req_id_to_index[r] for r in req_ids])
            conf = self._stale_confidences[self._stale_idx].np[slots]
            surv = np.cumprod(conf.astype(np.float64), axis=1)
            valid = np.arange(self.num_speculative_steps)[None, :] < sched[:, None]
            scores = np.sort(surv[valid])[::-1]
            _write({"type": "step", "t": time.time(), "step": counter["n"],
                    "num_reqs": len(req_ids), "sched_drafts": int(sched.sum()),
                    "budget": int(budget),
                    "pred_accept_admitted": float(scores[:budget].sum()),
                    "pred_accept_all": float(scores.sum()),
                    "mean_conf_by_pos": [round(float(x), 4) for x in conf.mean(0)]})
        except Exception as e:  # instrumentation must never break serving
            _write({"type": "error", "where": "get_num_tokens", "err": repr(e)})
        return out

    manager_cls.set_cost_curves = set_cost_curves
    manager_cls.get_num_tokens = get_num_tokens
    _write({"type": "installed"})


if __name__ == "__main__" and "--apply" in sys.argv:
    import importlib.util

    # Locate the file without importing vllm (top-level find_spec does not import).
    root = importlib.util.find_spec("vllm").submodule_search_locations[0]
    target = os.path.join(root, "v1", "worker", "gpu", "spec_decode", "adaptive_verification.py")
    src = open(target).read()
    if "inco take-home instrumentation" not in src:
        with open(target, "a") as f:
            f.write(HOOK)
    print("patched", target)
