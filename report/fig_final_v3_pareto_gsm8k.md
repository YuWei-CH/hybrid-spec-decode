Filter: no speculation: fast per-user state - rows below 80% of the fastest tok/s/user at that concurrency are dropped. It selects a state on the x axis, not the highest tok/s/gpu; the dropped rows, the rows that failed validation and per-machine paired ratios follow the tables.

tok/s/gpu (mean ± std over kept rows)

| series | c=1 | c=2 | c=4 | c=8 | c=16 | c=32 | c=64 | c=128 | c=256 | c=384 | c=512 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| no speculation (vLLM) | 246±4 | 481±5 | 921±20 | 1739±38 | 3167±65 | 5333±152 | 8288±480 | 11206±1053 | 14937±26 |  |  |
| upstream DFlash k=8 | 900±34 | 1545±152 | 2693±286 | 4152±698 | 6004±1048 | 7790±1547 | 9641±1519 | 11601±2084 | 10970±2299 |  |  |
| ours: single-slot GDN + CPU/KV fixes | 931±15 | 1667±56 | 2873±163 | 4661±490 | 6954±920 | 9786±1273 | 14690±813 | 15960±164 | 17243±40 |  |  |
| ours + adaptive verification (C-015, gate 16) | 926±17 | 1650±59 | 2826±172 | 4622±419 | 6623±694 | 9050±1386 | 14143±949 | 17881±155 | 18220±188 |  |  |
| no speculation, max_num_seqs 512 |  |  |  |  |  |  |  |  | 13779±346 | 13229±196 | 12411±0 |
| ours, high-concurrency config (table C, max_num_seqs 512) |  |  |  |  |  |  |  |  | 16923±1 | 17704±54 | 17840±27 |

rows kept / machines per point (no-spec pools `baseline` and `baseline_noat`, so rows can exceed machines)

| series | c=1 | c=2 | c=4 | c=8 | c=16 | c=32 | c=64 | c=128 | c=256 | c=384 | c=512 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| no speculation (vLLM) | 4 / 2 | 4 / 2 | 4 / 2 | 4 / 2 | 4 / 2 | 4 / 2 | 4 / 2 | 4 / 2 | 2 / 1 |  |  |
| upstream DFlash k=8 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 |  |  |
| ours: single-slot GDN + CPU/KV fixes | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 |  |  |
| ours + adaptive verification (C-015, gate 16) | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 |  |  |
| no speculation, max_num_seqs 512 |  |  |  |  |  |  |  |  | 2 / 1 | 2 / 1 | 1 / 1 |
| ours, high-concurrency config (table C, max_num_seqs 512) |  |  |  |  |  |  |  |  | 2 / 2 | 2 / 2 | 2 / 2 |

acceptance length (profiling phase, mean over kept rows)

| series | c=1 | c=2 | c=4 | c=8 | c=16 | c=32 | c=64 | c=128 | c=256 | c=384 | c=512 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| upstream DFlash k=8 | 5.94 | 5.90 | 5.98 | 5.93 | 5.94 | 5.88 | 6.04 | 6.06 | 5.99 |  |  |
| ours: single-slot GDN + CPU/KV fixes | 5.88 | 5.87 | 5.87 | 5.90 | 5.90 | 5.85 | 6.02 | 6.02 | 5.96 |  |  |
| ours + adaptive verification (C-015, gate 16) | 5.88 | 5.87 | 5.87 | 5.90 | 5.70 | 5.54 | 5.70 | 5.64 | 4.30 |  |  |
| ours, high-concurrency config (table C, max_num_seqs 512) |  |  |  |  |  |  |  |  | 4.17 | 4.17 | 4.16 |

TTFT p99 (ms) / end-to-end p99 (s), mean over kept rows

| series | c=1 | c=2 | c=4 | c=8 | c=16 | c=32 | c=64 | c=128 | c=256 | c=384 | c=512 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| no speculation (vLLM) | 39 / 2.3s | 63 / 2.1s | 77 / 2.6s | 123 / 2.4s | 123 / 2.6s | 156 / 3.1s | 247 / 4.0s | 425 / 6.0s | 583 / 8.8s |  |  |
| upstream DFlash k=8 | 49 / 0.9s | 91 / 1.0s | 99 / 1.1s | 123 / 1.5s | 135 / 2.0s | 167 / 3.2s | 297 / 5.2s | 3695 / 8.8s | 8860 / 15.5s |  |  |
| ours: single-slot GDN + CPU/KV fixes | 45 / 0.8s | 84 / 0.9s | 96 / 1.0s | 111 / 1.3s | 126 / 1.7s | 154 / 2.5s | 257 / 3.2s | 1019 / 6.0s | 731 / 10.8s |  |  |
| ours + adaptive verification (C-015, gate 16) | 48 / 0.8s | 84 / 0.9s | 97 / 1.0s | 109 / 1.3s | 130 / 2.0s | 142 / 2.7s | 288 / 3.4s | 405 / 5.5s | 867 / 12.4s |  |  |
| no speculation, max_num_seqs 512 |  |  |  |  |  |  |  |  | 722 / 9.7s | 1062 / 15.3s | 1625 / 21.4s |
| ours, high-concurrency config (table C, max_num_seqs 512) |  |  |  |  |  |  |  |  | 1293 / 9.5s | 1348 / 13.5s | 1755 / 17.9s |

no-spec rows dropped by the filter (no speculation: fast per-user state - rows below 80% of the fastest tok/s/user at that concurrency are dropped), with tok/s/gpu because the filter does not look at it

| series | run | config | c | tok/s/gpu | tok/s/user | fastest tok/s/user at c | tok/s/gpu vs the kept rows |
|---|---|---|---|---|---|---|---|
| no speculation (vLLM) | R-063b1 | baseline | 256 | 8079.7 | 33.59 | 62.07 | <= max kept 14955.9 |
| no speculation (vLLM) | R-063b1 | baseline_noat | 256 | 8158.9 | 33.77 | 62.07 | <= max kept 14955.9 |
| no speculation, max_num_seqs 512 | R-063h3 | baseline_s512 | 256 | 8179.6 | 34.02 | 59.18 | <= max kept 14024.0 |
| no speculation, max_num_seqs 512 | R-063h3 | baseline_noat_s512 | 256 | 8382.8 | 34.66 | 59.18 | <= max kept 14024.0 |
| no speculation, max_num_seqs 512 | R-063h3 | baseline_s512 | 384 | 7835.6 | 21.46 | 37.52 | <= max kept 13367.2 |
| no speculation, max_num_seqs 512 | R-063h3 | baseline_noat_s512 | 384 | 8014.2 | 21.96 | 37.52 | <= max kept 13367.2 |
| no speculation, max_num_seqs 512 | R-063h3 | baseline_s512 | 512 | 7667.8 | 15.87 | 36.74 | <= max kept 12411.0 |
| no speculation, max_num_seqs 512 | R-063h3 | baseline_noat_s512 | 512 | 7844.0 | 17.76 | 36.74 | <= max kept 12411.0 |
| no speculation, max_num_seqs 512 | R-063h4 | baseline_noat_s512 | 512 | 12495.5 | 27.47 | 36.74 | **higher** than every kept row (max kept 12411.0) |

dropped (validation): rows excluded before any aggregation, and coordinates a manifest lists without a row

- none

per-machine paired ratios (same run = same H100, same concurrency). Each cell: tok/s/gpu ÷ this machine's default no-spec config / ÷ its faster no-spec row (higher tok/s/gpu of the two); p99 = end-to-end p99 ÷ the default's (> 1 = slower tail). State: a no-spec row is fast if its tok/s/user is at least 80% of the fastest valid no-spec row at that concurrency on any machine drawn here, else **slow**. † = that denominator is slow and has less tok/s/gpu than this machine's fast no-spec row (or the machine has none at this c): the slow state inflates the ratio, a real measurement of vLLM's bistable no-spec baseline, not a speedup to quote. ‡ = slow per-user state, but at least the tok/s/gpu of this machine's fast row: a conservative ratio. Quote ÷ the faster row (the lower of the two ratios) unless it carries †.

vs no speculation (vLLM):

| run | c | `baseline` tok/s/gpu, state | `baseline_noat` tok/s/gpu, state | upstream DFlash k=8 | ours: single-slot GDN + CPU/KV fixes | ours + adaptive verification (C-015, gate 16) |
|---|---|---|---|---|---|---|
| R-063b1 | 1 | 245 fast | 240 fast | 3.571 / 3.571; p99 0.42 | 3.757 / 3.757; p99 0.36 | 3.727 / 3.727; p99 0.36 |
| R-063b1 | 2 | 478 fast | 476 fast | 3.010 / 3.010; p99 0.46 | 3.406 / 3.406; p99 0.41 | 3.367 / 3.367; p99 0.41 |
| R-063b1 | 4 | 893 fast | 920 fast | 2.790 / 2.706; p99 0.32 | 3.089 / 2.996; p99 0.29 | 3.028 / 2.938; p99 0.29 |
| R-063b1 | 8 | 1688 fast | 1732 fast | 2.167 / 2.112; p99 0.69 | 2.556 / 2.492; p99 0.54 | 2.563 / 2.498; p99 0.55 |
| R-063b1 | 16 | 3088 fast | 3141 fast | 1.704 / 1.676; p99 0.86 | 2.041 / 2.007; p99 0.70 | 1.985 / 1.952; p99 0.78 |
| R-063b1 | 32 | 5143 fast | 5277 fast | 1.302 / 1.269; p99 1.13 | 1.728 / 1.684; p99 0.86 | 1.569 / 1.529; p99 0.94 |
| R-063b1 | 64 | 7787 fast | 7967 fast | 1.100 / 1.075; p99 1.36 | 1.813 / 1.772; p99 0.78 | 1.730 / 1.691; p99 0.85 |
| R-063b1 | 128 | 10339 fast | 10250 fast | 0.979 / 0.979; p99 1.51 | 1.533 / 1.533; p99 0.91 | 1.719 / 1.719; p99 0.87 |
| R-063b1 | 256 | 8080 **slow** | 8159 **slow** | 1.157† / 1.145†; p99 1.03 | 2.131† / 2.110†; p99 0.63 | 2.272† / 2.249†; p99 0.69 |
| R-063b2 | 1 | 249 fast | 249 fast | 3.714 / 3.712; p99 0.43 | 3.788 / 3.786; p99 0.38 | 3.771 / 3.768; p99 0.38 |
| R-063b2 | 2 | 485 fast | 485 fast | 3.409 / 3.408; p99 0.45 | 3.520 / 3.519; p99 0.40 | 3.489 / 3.488; p99 0.42 |
| R-063b2 | 4 | 935 fast | 936 fast | 3.097 / 3.094; p99 0.46 | 3.197 / 3.194; p99 0.45 | 3.153 / 3.151; p99 0.46 |
| R-063b2 | 8 | 1766 fast | 1769 fast | 2.630 / 2.626; p99 0.57 | 2.835 / 2.831; p99 0.51 | 2.784 / 2.780; p99 0.53 |
| R-063b2 | 16 | 3217 fast | 3223 fast | 2.097 / 2.093; p99 0.67 | 2.364 / 2.359; p99 0.61 | 2.212 / 2.207; p99 0.72 |
| R-063b2 | 32 | 5457 fast | 5453 fast | 1.628 / 1.628; p99 0.90 | 1.958 / 1.958; p99 0.70 | 1.838 / 1.838; p99 0.79 |
| R-063b2 | 64 | 8712 fast | 8687 fast | 1.230 / 1.230; p99 1.22 | 1.752 / 1.752; p99 0.80 | 1.700 / 1.700; p99 0.86 |
| R-063b2 | 128 | 12100 fast | 12135 fast | 1.081 / 1.077; p99 1.42 | 1.329 / 1.325; p99 1.10 | 1.487 / 1.483; p99 1.00 |
| R-063b2 | 256 | 14956 fast | 14919 fast | 0.842 / 0.842; p99 1.49 | 1.155 / 1.155; p99 1.22 | 1.209 / 1.209; p99 1.45 |

vs no speculation, max_num_seqs 512:

| run | c | `baseline_s512` tok/s/gpu, state | `baseline_noat_s512` tok/s/gpu, state | ours, high-concurrency config (table C, max_num_seqs 512) |
|---|---|---|---|---|
| R-063h3 | 256 | 8180 **slow** | 8383 **slow** | 2.069† / 2.019†; p99 0.57 |
| R-063h3 | 384 | 7836 **slow** | 8014 **slow** | 2.255† / 2.204†; p99 0.52 |
| R-063h3 | 512 | 7668 **slow** | 7844 **slow** | 2.329† / 2.277†; p99 0.48 |
| R-063h4 | 256 | 13534 fast | 14024 fast | 1.250 / 1.207; p99 0.97 |
| R-063h4 | 384 | 13091 fast | 13367 fast | 1.355 / 1.327; p99 0.87 |
| R-063h4 | 512 | 12411 fast | 12496 **slow** | 1.436 / 1.426‡; p99 0.85 |

Rules: no-spec rows with tok/s/user < 0.8 x the fastest pooled row at the same concurrency are dropped (vLLM slow per-process/per-machine state); rows with tok/s/gpu < 0.7 x (tok/s/user x c) are flagged as a possible aiperf long tail (kept). Cells with n = 1 rest on a single row.
- long-tail? R-063b1 dflash_k8_cg2304 c=256: tok/s/gpu=9345 vs tok/s/user*c=25494
- long-tail? R-063b2 dflash_k8_cg2304 c=256: tok/s/gpu=12596 vs tok/s/user*c=33673
- long-tail? R-063h4 baseline_s512 c=512: tok/s/gpu=12411 vs tok/s/user*c=18809
