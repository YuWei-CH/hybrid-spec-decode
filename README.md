# hybrid-spec-decode

Speculative decoding on a hybrid (Gated DeltaNet + attention) model under high concurrency.
vLLM 0.34.0 · Qwen3.5-4B · DFlash drafter (k=8) · one H100 80GB on Modal.

Upstream DFlash is 2.8–3.7× faster than no speculation at c=1, but it drops below no speculation
from c=64 (MT-Bench) and reaches 0.61–0.63× at c=256. We traced this to a chain of five
bottlenecks. Each fix exposed the next one. With all fixes, the stack stays above no speculation at
every concurrency from 1 to 256: at c=256 it runs at 1.11–1.25× no speculation and 1.35–1.82×
upstream DFlash. Tail latency is worse (e2e p99 1.2–1.4× no speculation at c=256).

The code is a set of runtime patches applied to the stock vLLM 0.34.0 wheel; vLLM itself is not
modified on disk. Every patch is behind an environment variable and is off by default.

## The bottleneck chain

| # | Wall | Fix | Where |
|---|---|---|---|
| 0 | CUDA graph capture cap: 64 × (1+k) = 576 tokens > 512, so the target runs eagerly | `--max-cudagraph-capture-size = max_num_seqs × (1+k)` (2304) | config in `infra/modal_app.py` |
| 1 | VRAM: one 48 MiB GDN state per verified position, so (1+k) states per request | Record (u, k, α) per token and replay only the accepted steps; keep one state per request | `infra/patches/gdn_record_commit.py` |
| 2 | CPU: KV bookkeeping over 38 KV groups each step, plus eager GDN in mixed prefill steps | 8 layers per KV group (38 → 6); vLLM's `--prefill-schedule-interval 4` (our extra min-running gate is still in the measured config; an A/B shows it adds nothing) | `infra/patches/kv_grouping.py`, `infra/patches/prefill_batching.py` |
| 3 | Adaptive verification (AV) on a hybrid model: cost model priced by tokens; varlen graphs padded to 256 requests | Per-request + per-token cost model; capture per-request-count graphs as well | `infra/patches/av_request_aware.py` |
| 4 | Drafter KV: 8-layer groups pad the drafter to 16 pages per request, 6 used | Allocate the drafter's SWA layers as full attention (one group); keep per-layer causal flags | `infra/patches/kv_grouping.py`, `infra/patches/dflash_causal.py` |

Also:
- `infra/patches/av_profile_reserve.py`: counts AV's start-up profiling memory in the KV reserve
  (AV configs otherwise OOM at the default `gpu_memory_utilization`).
- `infra/patches/gdn_rc_boot.py`: the patch loader. It fails closed on bad or conflicting env vars.
- `infra/patches/av_instrument.py`, `infra/patches/stack_sampler.py`: read-only instrumentation.
- C3b, deferred state recovery (`GDN_RC_C3B=1`): bit-exact, but it missed its pre-registered
  end-to-end gate, so it is off by default.

Most fixes have precedents in vLLM, SGLang or TRT-LLM PRs; `NOTICE` lists the code derived from vLLM.

## Results (R-065, same machine, 2 machines per dataset)

Ours + AV (`dflash_k8_rc1_pb4g8sw_avdg16_cg2304`), throughput (tok/s/gpu) ratios:

| c | 1 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|
| vs upstream DFlash, MT-Bench | 1.00–1.01 | 1.15–1.25 | 1.43–1.56 | 1.65 | 1.81–1.82 |
| vs upstream DFlash, GSM8K | 1.01–1.02 | 1.10–1.13 | 1.31–1.41 | 1.31–1.42 | 1.35–1.53 |
| vs no speculation, MT-Bench | 2.85–2.87 | 1.40–1.49 | 1.31–1.38 | 1.22–1.24 | 1.11–1.14 |
| vs no speculation, GSM8K | 3.76–3.77 | 1.69–1.87 | 1.70–1.71 | 1.48–1.49 | 1.23–1.25 |

- Acceptance length at c=1: MT-Bench 4.38, GSM8K 5.90 tokens per step. The acceptance counts at c=1
  match exactly before and after the drafter-KV fix.
- Pareto curves: `report/fig_r065_pareto_mtbench.png`, `report/fig_r065_pareto_gsm8k.png`.
  Full tables: `report/r065_speedup.md`.
- Quality (GSM8K, n=200, greedy): accuracy within 1.5 points of no speculation; verbatim match with
  no speculation is no worse than no speculation's own run at a different batch shape
  (`report/r065_quality.md`).

## Known issues

- Fragmentation OOM at the default `gpu_memory_utilization`: some MT-Bench points crash
  (`report/ERRATA.md`).
- Worse tail latency than no speculation at high concurrency.
- AV is still slightly below fixed k=8 at c=16–32 (trimmed batches are still padded).
- With `max_num_seqs 512`, MT-Bench stays below no speculation (0.92–0.995×).
- MT-Bench and GSM8K were also used while tuning (in-sample); greedy decoding only; one model, one
  GPU type.

## Layout

| Path | Contents |
|---|---|
| `infra/modal_app.py` | Modal image (vLLM 0.34.0 + aiperf 0.13.0), server configs, and the `sweep`, `quality`, `profile` entry points |
| `infra/patches/` | Runtime patches (above) |
| `gdn_state_recovery/` | GDN state-recovery kernels: bitwise tests against upstream, micro-benchmarks, prototypes |
| `analysis/` | Tables and figures from `results/` |
| `report/` | Figures, Pareto points (CSV), speedup / quality / A/B tables, errata |
| `snapshots/r063/` | Frozen copy of the code measured in R-063, with SHA-256 sums |
| `tools/verify_r063.py` | Checks that R-063 outputs are unchanged |

Exact commands to rerun everything: [REPRODUCE.md](REPRODUCE.md).
