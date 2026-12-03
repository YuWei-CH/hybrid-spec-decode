"""Per-position acceptance from vLLM spec-decode counters -> E[tokens/step | V].

Input: a JSON file with a dict of counter deltas (smoke.json's spec_metrics_delta, or a
sweep.jsonl row's spec_delta). Accepted tokens at position i are counted only if all
earlier positions were accepted, so rate[i] = accepted_per_pos[i] / num_drafts is the
*survival* probability P(first i+1 drafts all accepted).

E[tokens per verify step | verify first V] = 1 + sum_{i<V} rate[i]   (1 = target's own token)

Usage: .venv/bin/python analysis/accept_curve.py results/R-003/smoke.json dflash
"""
import json, re, sys


def curve(delta):
    drafts = sum(v for k, v in delta.items() if k.startswith("vllm:spec_decode_num_drafts_total"))
    per_pos = {}
    for k, v in delta.items():
        m = re.match(r'vllm:spec_decode_num_accepted_tokens_per_pos_total\{.*position="(\d+)"', k)
        if m:
            per_pos[int(m.group(1))] = v
    return drafts, [per_pos[i] / drafts for i in sorted(per_pos)]


if __name__ == "__main__":
    data = json.load(open(sys.argv[1]))
    node = data
    for key in sys.argv[2:]:
        node = node[key]
    delta = node.get("spec_metrics_delta") or node.get("spec_delta")
    drafts, surv = curve(delta)
    print(f"drafts={drafts:.0f}")
    print(f"{'V':>3}{'P(pos V accepted)':>20}{'cond. accept':>14}{'E[tokens/step]':>16}")
    e, prev = 1.0, 1.0
    for v, s in enumerate(surv, 1):
        e += s
        print(f"{v:>3}{s:>20.3f}{s/prev:>14.3f}{e:>16.2f}")
        prev = s
