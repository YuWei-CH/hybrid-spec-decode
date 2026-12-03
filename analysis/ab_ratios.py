"""Same-machine throughput ratios for arbitrary config pairs, summarised across runs.

Each run = one machine that ran all configs back to back, so a ratio num/den is computed
WITHIN a run and then summarised across runs as mean +/- sample std (R-024 method).

Usage:
  .venv/bin/python analysis/ab_ratios.py --runs R-028a,R-028b,R-028c \
      --pairs dflash_k8_rc1_cg2304/dflash_k8_rc1loop_cg2304,dflash_k8_rc1_cg2304/dflash_k8_cg2304
  (one run is fine too: std is then 0 and only the single ratio is printed)
Also prints TTFT and accept length per config (mean over runs) and writes
results/<first-run>_ratios.json.
"""
import argparse
import json
import statistics as st
from pathlib import Path


def load(run):
    out = {}
    for line in (Path("results") / run / "sweep.jsonl").read_text().splitlines():
        r = json.loads(line)
        if "error" not in r and r.get("output_token_throughput"):
            out[(r["config"], r["concurrency"])] = r
    return out


def ms(xs):
    return (st.mean(xs), st.stdev(xs) if len(xs) > 1 else 0.0, len(xs)) if xs else (float("nan"), 0.0, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--pairs", required=True, help="num/den,num/den,...")
    a = ap.parse_args()
    names = a.runs.split(",")
    runs = [load(r) for r in names]
    pairs = [tuple(p.split("/")) for p in a.pairs.split(",")]
    cfgs = sorted({c for rs in runs for (c, _) in rs})
    concs = sorted({c for rs in runs for (_, c) in rs})
    out = {"runs": names, "ratios": {}, "per_config": {}}
    print(f"runs: {names}")
    hdr = " | ".join(f"{n[-22:]}/{d[-14:]}" for n, d in pairs)
    print(f"{'c':>4} | {hdr}")
    for c in concs:
        cells = []
        for n, d in pairs:
            xs = [rs[(n, c)]["output_token_throughput"] / rs[(d, c)]["output_token_throughput"]
                  for rs in runs if (n, c) in rs and (d, c) in rs]
            m = ms(xs)
            out["ratios"].setdefault(f"{n}/{d}", {})[c] = {"mean": m[0], "std": m[1], "n": m[2], "all": xs}
            cells.append(f"{m[0]:.3f}±{m[1]:.3f} (n={m[2]})".ljust(len(n[-22:]) + len(d[-14:]) + 1))
        print(f"{c:>4} | " + " | ".join(cells))
    print("\nper config (mean over runs): tok/s/gpu | TTFT ms | accept len")
    for cfg in cfgs:
        print(f"  {cfg}")
        for c in concs:
            rows = [rs[(cfg, c)] for rs in runs if (cfg, c) in rs]
            if not rows:
                continue
            tp = ms([r["output_token_throughput"] for r in rows])
            tt = ms([r["time_to_first_token"] for r in rows])
            al = ms([r["accept_len"] for r in rows if r.get("accept_len")])
            out["per_config"].setdefault(cfg, {})[c] = {"tok_s_gpu": tp, "ttft_ms": tt, "accept_len": al}
            print(f"    c={c:<4} {tp[0]:8.0f}±{tp[1]:<5.0f} | {tt[0]:7.0f} | {al[0]:.2f}")
    Path(f"results/{names[0]}_ratios.json").write_text(json.dumps(out, indent=1, default=list))


if __name__ == "__main__":
    main()
