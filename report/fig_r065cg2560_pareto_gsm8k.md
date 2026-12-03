runs R-065b1,R-065b2 + R-065h3,R-065h4 (max_num_seqs 512); harness modal_app.py c339a32ebf82c667, patches = results/R-065-code/hashes.txt; gpu_memory_utilization: vLLM default (no flag in serve_argv)

Filter: no speculation: fast per-user state - rows below 80% of the fastest tok/s/user at that concurrency are dropped. It selects a state on the x axis, not the highest tok/s/gpu; the dropped rows, the rows that failed validation and per-machine paired ratios follow the tables.

tok/s/gpu (mean ± std over kept rows)

| series | c=1 | c=2 | c=4 | c=8 | c=16 | c=32 | c=64 | c=128 | c=256 | c=384 | c=512 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| no speculation (vLLM) | 256±1 | 500±2 | 962±3 | 1815±6 | 3297±18 | 5602±22 | 8887±40 | 12310±107 | 15005±277 |  |  |
| upstream DFlash k=8 | 951±7 | 1700±29 | 2971±110 | 4777±190 | 6998±445 | 8927±500 | 11164±617 | 13368±848 | 13039±1221 |  |  |
| ours: single-slot GDN + CPU/KV fixes | 975±6 | 1790±34 | 3127±95 | 5253±220 | 8121±438 | 10933±437 | 15485±22 | 16133±258 | 17539±27 |  |  |
| ours + adaptive verification (C-015, gate 16) | 965±5 | 1763±15 | 3065±67 | 5084±116 | 7344±270 | 9981±738 | 15142±8 | 18244±74 | 18665±121 |  |  |
| no speculation, max_num_seqs 512 |  |  |  |  |  |  |  |  | 14832±118 | 15878±103 | 15448±449 |
| ours, high-concurrency config (table C, max_num_seqs 512) |  |  |  |  |  |  |  |  | 16900±234 | 17980±176 | 18092±183 |

rows kept / machines per point (no-spec pools `baseline` and `baseline_noat`, so rows can exceed machines)

| series | c=1 | c=2 | c=4 | c=8 | c=16 | c=32 | c=64 | c=128 | c=256 | c=384 | c=512 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| no speculation (vLLM) | 4 / 2 | 4 / 2 | 4 / 2 | 4 / 2 | 4 / 2 | 4 / 2 | 4 / 2 | 4 / 2 | 4 / 2 |  |  |
| upstream DFlash k=8 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 |  |  |
| ours: single-slot GDN + CPU/KV fixes | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 |  |  |
| ours + adaptive verification (C-015, gate 16) | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 |  |  |
| no speculation, max_num_seqs 512 |  |  |  |  |  |  |  |  | 4 / 2 | 4 / 2 | 4 / 2 |
| ours, high-concurrency config (table C, max_num_seqs 512) |  |  |  |  |  |  |  |  | 2 / 2 | 2 / 2 | 2 / 2 |

acceptance length (profiling phase, mean over kept rows)

| series | c=1 | c=2 | c=4 | c=8 | c=16 | c=32 | c=64 | c=128 | c=256 | c=384 | c=512 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| upstream DFlash k=8 | 5.94 | 5.91 | 5.95 | 5.95 | 5.97 | 5.85 | 6.04 | 6.03 | 5.99 |  |  |
| ours: single-slot GDN + CPU/KV fixes | 5.92 | 5.92 | 5.93 | 5.95 | 5.98 | 5.85 | 6.07 | 6.05 | 6.01 |  |  |
| ours + adaptive verification (C-015, gate 16) | 5.92 | 5.94 | 5.93 | 5.91 | 5.75 | 5.54 | 5.78 | 5.71 | 4.29 |  |  |
| ours, high-concurrency config (table C, max_num_seqs 512) |  |  |  |  |  |  |  |  | 4.18 | 4.18 | 4.18 |

TTFT p99 (ms) / end-to-end p99 (s), mean over kept rows

| series | c=1 | c=2 | c=4 | c=8 | c=16 | c=32 | c=64 | c=128 | c=256 | c=384 | c=512 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| no speculation (vLLM) | 31 / 2.0s | 50 / 2.1s | 63 / 2.1s | 81 / 2.3s | 95 / 2.5s | 123 / 2.9s | 189 / 3.7s | 330 / 5.3s | 577 / 8.8s |  |  |
| upstream DFlash k=8 | 36 / 0.9s | 70 / 0.9s | 83 / 1.0s | 102 / 1.3s | 108 / 1.7s | 143 / 2.7s | 249 / 4.2s | 3585 / 7.6s | 7922 / 12.8s |  |  |
| ours: single-slot GDN + CPU/KV fixes | 33 / 0.8s | 63 / 0.8s | 70 / 0.9s | 79 / 1.1s | 91 / 1.5s | 120 / 2.1s | 264 / 3.0s | 823 / 6.1s | 740 / 10.6s |  |  |
| ours + adaptive verification (C-015, gate 16) | 38 / 0.8s | 66 / 0.8s | 74 / 1.0s | 79 / 1.2s | 97 / 1.7s | 119 / 2.5s | 215 / 3.2s | 374 / 5.3s | 644 / 12.2s |  |  |
| no speculation, max_num_seqs 512 |  |  |  |  |  |  |  |  | 622 / 8.9s | 839 / 12.5s | 1129 / 18.0s |
| ours, high-concurrency config (table C, max_num_seqs 512) |  |  |  |  |  |  |  |  | 1292 / 9.9s | 964 / 13.4s | 1293 / 17.8s |

no-spec rows dropped by the filter (no speculation: fast per-user state - rows below 80% of the fastest tok/s/user at that concurrency are dropped), with tok/s/gpu because the filter does not look at it

| series | run | config | c | tok/s/gpu | tok/s/user | fastest tok/s/user at c | tok/s/gpu vs the kept rows |
|---|---|---|---|---|---|---|---|
| (none) |  |  |  |  |  |  |  |

dropped (validation): rows excluded before any aggregation, and coordinates a manifest lists without a row

- none

per-machine paired ratios (same run = same H100, same concurrency). Each cell: tok/s/gpu ÷ this machine's default no-spec config / ÷ its faster no-spec row (higher tok/s/gpu of the two); p99 = end-to-end p99 ÷ the default's (> 1 = slower tail). State: a no-spec row is fast if its tok/s/user is at least 80% of the fastest valid no-spec row at that concurrency on any machine drawn here, else **slow**. † = that denominator is slow and has less tok/s/gpu than this machine's fast no-spec row (or the machine has none at this c): the slow state inflates the ratio, a real measurement of vLLM's bistable no-spec baseline, not a speedup to quote. ‡ = slow per-user state, but at least the tok/s/gpu of this machine's fast row: a conservative ratio. Quote ÷ the faster row (the lower of the two ratios) unless it carries †.

vs no speculation (vLLM):

| run | c | `baseline` tok/s/gpu, state | `baseline_noat` tok/s/gpu, state | upstream DFlash k=8 | ours: single-slot GDN + CPU/KV fixes | ours + adaptive verification (C-015, gate 16) |
|---|---|---|---|---|---|---|
| R-065b1 | 1 | 255 fast | 257 fast | 3.744 / 3.721; p99 0.39 | 3.833 / 3.809; p99 0.35 | 3.791 / 3.767; p99 0.35 |
| R-065b1 | 2 | 502 fast | 501 fast | 3.431 / 3.431; p99 0.45 | 3.617 / 3.617; p99 0.39 | 3.536 / 3.536; p99 0.40 |
| R-065b1 | 4 | 964 fast | 965 fast | 3.164 / 3.161; p99 0.46 | 3.314 / 3.311; p99 0.43 | 3.229 / 3.226; p99 0.45 |
| R-065b1 | 8 | 1820 fast | 1820 fast | 2.698 / 2.698; p99 0.54 | 2.971 / 2.971; p99 0.49 | 2.838 / 2.838; p99 0.51 |
| R-065b1 | 16 | 3313 fast | 3309 fast | 2.207 / 2.207; p99 0.66 | 2.545 / 2.545; p99 0.57 | 2.275 / 2.275; p99 0.67 |
| R-065b1 | 32 | 5621 fast | 5618 fast | 1.651 / 1.651; p99 0.88 | 2.000 / 2.000; p99 0.69 | 1.868 / 1.868; p99 0.77 |
| R-065b1 | 64 | 8928 fast | 8909 fast | 1.299 / 1.299; p99 1.13 | 1.736 / 1.736; p99 0.82 | 1.697 / 1.697; p99 0.88 |
| R-065b1 | 128 | 12406 fast | 12398 fast | 1.126 / 1.126; p99 1.37 | 1.286 / 1.286; p99 1.17 | 1.475 / 1.475; p99 0.99 |
| R-065b1 | 256 | 15229 fast | 15245 fast | 0.913 / 0.912; p99 1.38 | 1.153 / 1.152; p99 1.23 | 1.231 / 1.230; p99 1.40 |
| R-065b2 | 1 | 256 fast | 255 fast | 3.697 / 3.697; p99 0.43 | 3.793 / 3.793; p99 0.38 | 3.755 / 3.755; p99 0.39 |
| R-065b2 | 2 | 498 fast | 498 fast | 3.370 / 3.370; p99 0.45 | 3.544 / 3.544; p99 0.41 | 3.515 / 3.515; p99 0.40 |
| R-065b2 | 4 | 960 fast | 959 fast | 3.013 / 3.013; p99 0.48 | 3.187 / 3.187; p99 0.45 | 3.143 / 3.143; p99 0.45 |
| R-065b2 | 8 | 1813 fast | 1807 fast | 2.561 / 2.561; p99 0.56 | 2.812 / 2.812; p99 0.49 | 2.759 / 2.759; p99 0.52 |
| R-065b2 | 16 | 3292 fast | 3273 fast | 2.030 / 2.030; p99 0.67 | 2.373 / 2.373; p99 0.63 | 2.173 / 2.173; p99 0.70 |
| R-065b2 | 32 | 5593 fast | 5575 fast | 1.533 / 1.533; p99 0.93 | 1.899 / 1.899; p99 0.75 | 1.691 / 1.691; p99 0.91 |
| R-065b2 | 64 | 8873 fast | 8837 fast | 1.209 / 1.209; p99 1.18 | 1.743 / 1.743; p99 0.79 | 1.706 / 1.706; p99 0.86 |
| R-065b2 | 128 | 12220 fast | 12215 fast | 1.045 / 1.045; p99 1.48 | 1.335 / 1.335; p99 1.11 | 1.489 / 1.489; p99 0.99 |
| R-065b2 | 256 | 14689 fast | 14858 fast | 0.829 / 0.819; p99 1.51 | 1.193 / 1.179; p99 1.16 | 1.265 / 1.250; p99 1.37 |

vs no speculation, max_num_seqs 512:

| run | c | `baseline_s512` tok/s/gpu, state | `baseline_noat_s512` tok/s/gpu, state | ours, high-concurrency config (table C, max_num_seqs 512) |
|---|---|---|---|---|
| R-065h3 | 256 | 14764 fast | 14709 fast | 1.133 / 1.133; p99 1.11 |
| R-065h3 | 384 | 15810 fast | 15770 fast | 1.129 / 1.129; p99 1.07 |
| R-065h3 | 512 | 15092 fast | 15031 fast | 1.190 / 1.190; p99 0.99 |
| R-065h4 | 256 | 14970 fast | 14886 fast | 1.140 / 1.140; p99 1.11 |
| R-065h4 | 384 | 15953 fast | 15977 fast | 1.135 / 1.133; p99 1.06 |
| R-065h4 | 512 | 15784 fast | 15885 fast | 1.154 / 1.147; p99 0.95 |

Rules: no-spec rows with tok/s/user < 0.8 x the fastest pooled row at the same concurrency are dropped (vLLM slow per-process/per-machine state); rows with tok/s/gpu < 0.7 x (tok/s/user x c) are flagged as a possible aiperf long tail (kept). Cells with n = 1 rest on a single row.
- long-tail? R-065b1 dflash_k8_cg2304 c=256: tok/s/gpu=13902 vs tok/s/user*c=33296
- long-tail? R-065b2 dflash_k8_cg2304 c=256: tok/s/gpu=12175 vs tok/s/user*c=29423
