"""Print tok/s/gpu, TTFT, AL and the running/waiting/KV gauges per (config, concurrency) of sweep runs."""
import json
import sys

for run in sys.argv[1:]:
    print(f"== {run}")
    print(f"{'config':40s} {'c':>4s} {'tok/s/gpu':>9s} {'tok/s/u':>7s} {'TTFT':>6s} {'AL':>5s} {'run50':>5s} {'wait50':>6s} {'kv50':>5s} {'kvmax':>5s}  gpu")
    for line in open(f"results/{run}/sweep.jsonl"):
        r = json.loads(line)
        g = r.get("gauges") or {}
        f = lambda k, s="p50_busy": (g.get(k) or {}).get(s, float("nan"))
        print(f"{r['config']:40s} {r['concurrency']:4d} {r['output_token_throughput'] or 0:9.0f} "
              f"{r['output_token_throughput_per_user'] or 0:7.1f} {r['time_to_first_token'] or 0:6.0f} "
              f"{r['accept_len'] or float('nan'):5.2f} {f('num_requests_running'):5.0f} {f('num_requests_waiting'):6.0f} "
              f"{f('kv_cache_usage_perc'):5.2f} {f('kv_cache_usage_perc', 'max'):5.2f}  {r.get('gpu', '')[:12]}")
