Filter: no speculation: fast per-user state - rows below 80% of the fastest tok/s/user at that concurrency are dropped. It selects a state on the x axis, not the highest tok/s/gpu; the dropped rows, the rows that failed validation and per-machine paired ratios follow the tables.

tok/s/gpu (mean ± std over kept rows)

| series | c=1 | c=2 | c=4 | c=8 | c=16 | c=32 | c=64 | c=128 | c=256 | c=384 | c=512 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| no speculation (vLLM) | 247±0 | 478±0 | 912±1 | 1730±2 | 3011±41 | 5148±14 | 8129±33 | 11149±35 | 13397±48 |  |  |
| upstream DFlash k=8 | 701±3 | 1263±10 | 2190±33 | 3425±0 | 4847±19 | 6234±154 | 7380±235 | 8325±227 | 8223±286 |  |  |
| ours: single-slot GDN + CPU/KV fixes | 705±3 | 1291±1 | 2250±7 | 3712±33 | 5717±122 | 7685±25 | 10070±24 | 11025±70 | 11991±46 |  |  |
| ours + adaptive verification (C-015, gate 16) | 700±2 | 1280±4 | 2242±27 | 3757±73 | 5458±30 | 7460±250 | 10937±256 | 13525±18 | 14970±2 |  |  |
| no speculation, max_num_seqs 512 |  |  |  |  |  |  |  |  | 13309±32 | 14259±111 | 14535±236 |
| ours, high-concurrency config (table C, max_num_seqs 512) |  |  |  |  |  |  |  |  | 13395±9 | 13890±1 | 13304±14 |

rows kept / machines per point (no-spec pools `baseline` and `baseline_noat`, so rows can exceed machines)

| series | c=1 | c=2 | c=4 | c=8 | c=16 | c=32 | c=64 | c=128 | c=256 | c=384 | c=512 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| no speculation (vLLM) | 4 / 2 | 4 / 2 | 4 / 2 | 4 / 2 | 4 / 2 | 4 / 2 | 4 / 2 | 4 / 2 | 4 / 2 |  |  |
| upstream DFlash k=8 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 |  |  |
| ours: single-slot GDN + CPU/KV fixes | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 |  |  |
| ours + adaptive verification (C-015, gate 16) | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 |  |  |
| no speculation, max_num_seqs 512 |  |  |  |  |  |  |  |  | 4 / 2 | 4 / 2 | 3 / 2 |
| ours, high-concurrency config (table C, max_num_seqs 512) |  |  |  |  |  |  |  |  | 2 / 2 | 2 / 2 | 2 / 2 |

acceptance length (profiling phase, mean over kept rows)

| series | c=1 | c=2 | c=4 | c=8 | c=16 | c=32 | c=64 | c=128 | c=256 | c=384 | c=512 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| upstream DFlash k=8 | 4.47 | 4.46 | 4.46 | 4.43 | 4.43 | 4.19 | 4.15 | 4.22 | 4.27 |  |  |
| ours: single-slot GDN + CPU/KV fixes | 4.38 | 4.37 | 4.36 | 4.40 | 4.37 | 4.17 | 4.14 | 4.21 | 4.25 |  |  |
| ours + adaptive verification (C-015, gate 16) | 4.38 | 4.36 | 4.37 | 4.41 | 4.23 | 3.95 | 3.90 | 3.94 | 3.68 |  |  |
| ours, high-concurrency config (table C, max_num_seqs 512) |  |  |  |  |  |  |  |  | 3.45 | 3.41 | 3.42 |

TTFT p99 (ms) / end-to-end p99 (s), mean over kept rows

| series | c=1 | c=2 | c=4 | c=8 | c=16 | c=32 | c=64 | c=128 | c=256 | c=384 | c=512 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| no speculation (vLLM) | 59 / 2.1s | 88 / 2.2s | 169 / 2.3s | 121 / 2.4s | 153 / 2.8s | 299 / 3.3s | 508 / 4.3s | 759 / 6.2s | 1698 / 10.8s |  |  |
| upstream DFlash k=8 | 45 / 1.0s | 81 / 1.1s | 97 / 1.3s | 112 / 1.7s | 131 / 2.4s | 187 / 3.4s | 241 / 6.2s | 4094 / 12.1s | 11509 / 19.7s |  |  |
| ours: single-slot GDN + CPU/KV fixes | 45 / 1.0s | 78 / 1.1s | 82 / 1.3s | 96 / 1.5s | 113 / 1.9s | 147 / 2.8s | 224 / 4.4s | 936 / 8.7s | 746 / 15.3s |  |  |
| ours + adaptive verification (C-015, gate 16) | 43 / 1.1s | 73 / 1.1s | 86 / 1.3s | 97 / 1.5s | 151 / 2.1s | 172 / 2.8s | 219 / 4.0s | 385 / 6.8s | 703 / 12.8s |  |  |
| no speculation, max_num_seqs 512 |  |  |  |  |  |  |  |  | 2020 / 11.2s | 2588 / 15.6s | 3379 / 20.3s |
| ours, high-concurrency config (table C, max_num_seqs 512) |  |  |  |  |  |  |  |  | 939 / 13.1s | 975 / 18.3s | 7436 / 27.1s |

no-spec rows dropped by the filter (no speculation: fast per-user state - rows below 80% of the fastest tok/s/user at that concurrency are dropped), with tok/s/gpu because the filter does not look at it

| series | run | config | c | tok/s/gpu | tok/s/user | fastest tok/s/user at c | tok/s/gpu vs the kept rows |
|---|---|---|---|---|---|---|---|
| (none) |  |  |  |  |  |  |  |

dropped (validation): rows excluded before any aggregation, and coordinates a manifest lists without a row

- R-063h1 baseline_noat_s512 c=512 (rejected): profiling phase (phase_manifest.json): 2046 of 2048 requests succeeded, total 2048, errors 2 (ClientOSError(104, 'Connection reset by peer')), cancelled=False; legacy row: the export's request_count 2046 != requests 2048

per-machine paired ratios (same run = same H100, same concurrency). Each cell: tok/s/gpu ÷ this machine's default no-spec config / ÷ its faster no-spec row (higher tok/s/gpu of the two); p99 = end-to-end p99 ÷ the default's (> 1 = slower tail). State: a no-spec row is fast if its tok/s/user is at least 80% of the fastest valid no-spec row at that concurrency on any machine drawn here, else **slow**. † = that denominator is slow and has less tok/s/gpu than this machine's fast no-spec row (or the machine has none at this c): the slow state inflates the ratio, a real measurement of vLLM's bistable no-spec baseline, not a speedup to quote. ‡ = slow per-user state, but at least the tok/s/gpu of this machine's fast row: a conservative ratio. Quote ÷ the faster row (the lower of the two ratios) unless it carries †.

vs no speculation (vLLM):

| run | c | `baseline` tok/s/gpu, state | `baseline_noat` tok/s/gpu, state | upstream DFlash k=8 | ours: single-slot GDN + CPU/KV fixes | ours + adaptive verification (C-015, gate 16) |
|---|---|---|---|---|---|---|
| R-063a1 | 1 | 247 fast | 246 fast | 2.831 / 2.831; p99 0.49 | 2.846 / 2.846; p99 0.50 | 2.829 / 2.829; p99 0.50 |
| R-063a1 | 2 | 479 fast | 478 fast | 2.623 / 2.623; p99 0.52 | 2.697 / 2.697; p99 0.50 | 2.668 / 2.668; p99 0.51 |
| R-063a1 | 4 | 911 fast | 912 fast | 2.378 / 2.376; p99 0.52 | 2.465 / 2.462; p99 0.49 | 2.441 / 2.438; p99 0.49 |
| R-063a1 | 8 | 1731 fast | 1727 fast | 1.978 / 1.978; p99 0.69 | 2.158 / 2.158; p99 0.63 | 2.141 / 2.141; p99 0.64 |
| R-063a1 | 16 | 3025 fast | 2952 fast | 1.607 / 1.607; p99 0.87 | 1.862 / 1.862; p99 0.71 | 1.798 / 1.798; p99 0.74 |
| R-063a1 | 32 | 5137 fast | 5135 fast | 1.192 / 1.192; p99 1.07 | 1.493 / 1.493; p99 0.83 | 1.418 / 1.418; p99 0.87 |
| R-063a1 | 64 | 8123 fast | 8087 fast | 0.888 / 0.888; p99 1.48 | 1.242 / 1.242; p99 1.02 | 1.324 / 1.324; p99 0.94 |
| R-063a1 | 128 | 11130 fast | 11122 fast | 0.734 / 0.734; p99 1.97 | 0.986 / 0.986; p99 1.38 | 1.214 / 1.214; p99 1.09 |
| R-063a1 | 256 | 13366 fast | 13380 fast | 0.600 / 0.599; p99 1.90 | 0.895 / 0.894; p99 1.45 | 1.120 / 1.119; p99 1.19 |
| R-063a2 | 1 | 247 fast | 247 fast | 2.843 / 2.843; p99 0.49 | 2.860 / 2.860; p99 0.50 | 2.837 / 2.837; p99 0.50 |
| R-063a2 | 2 | 479 fast | 479 fast | 2.652 / 2.652; p99 0.51 | 2.698 / 2.698; p99 0.50 | 2.679 / 2.679; p99 0.51 |
| R-063a2 | 4 | 914 fast | 913 fast | 2.421 / 2.421; p99 0.56 | 2.467 / 2.467; p99 0.57 | 2.473 / 2.473; p99 0.58 |
| R-063a2 | 8 | 1730 fast | 1732 fast | 1.980 / 1.977; p99 0.67 | 2.132 / 2.129; p99 0.63 | 2.201 / 2.198; p99 0.62 |
| R-063a2 | 16 | 3019 fast | 3048 fast | 1.601 / 1.586; p99 0.86 | 1.922 / 1.904; p99 0.69 | 1.815 / 1.798; p99 0.77 |
| R-063a2 | 32 | 5162 fast | 5159 fast | 1.229 / 1.229; p99 1.02 | 1.492 / 1.492; p99 0.83 | 1.479 / 1.479; p99 0.84 |
| R-063a2 | 64 | 8140 fast | 8167 fast | 0.927 / 0.924; p99 1.42 | 1.235 / 1.231; p99 1.01 | 1.366 / 1.361; p99 0.94 |
| R-063a2 | 128 | 11200 fast | 11145 fast | 0.758 / 0.758; p99 1.89 | 0.989 / 0.989; p99 1.39 | 1.209 / 1.209; p99 1.09 |
| R-063a2 | 256 | 13470 fast | 13375 fast | 0.626 / 0.626; p99 1.75 | 0.893 / 0.893; p99 1.39 | 1.111 / 1.111; p99 1.17 |

vs no speculation, max_num_seqs 512:

| run | c | `baseline_s512` tok/s/gpu, state | `baseline_noat_s512` tok/s/gpu, state | ours, high-concurrency config (table C, max_num_seqs 512) |
|---|---|---|---|---|
| R-063h1 | 256 | 13347 fast | 13296 fast | 1.003 / 1.003; p99 1.19 |
| R-063h1 | 384 | 14194 fast | 14142 fast | 0.979 / 0.979; p99 1.19 |
| R-063h1 | 512 | 14277 fast | dropped (validation) | 0.933 / 0.933; p99 1.32 |
| R-063h2 | 256 | 13319 fast | 13272 fast | 1.006 / 1.006; p99 1.17 |
| R-063h2 | 384 | 14315 fast | 14386 fast | 0.970 / 0.966; p99 1.16 |
| R-063h2 | 512 | 14738 fast | 14590 fast | 0.902 / 0.902; p99 1.33 |

Rules: no-spec rows with tok/s/user < 0.8 x the fastest pooled row at the same concurrency are dropped (vLLM slow per-process/per-machine state); rows with tok/s/gpu < 0.7 x (tok/s/user x c) are flagged as a possible aiperf long tail (kept). Cells with n = 1 rest on a single row.
- long-tail? R-063a1 dflash_k8_cg2304 c=128: tok/s/gpu=8164 vs tok/s/user*c=11828
- long-tail? R-063a1 dflash_k8_cg2304 c=256: tok/s/gpu=8021 vs tok/s/user*c=22612
- long-tail? R-063a2 dflash_k8_cg2304 c=128: tok/s/gpu=8486 vs tok/s/user*c=12213
- long-tail? R-063a2 dflash_k8_cg2304 c=256: tok/s/gpu=8426 vs tok/s/user*c=23697
