runs R-065a1,R-065a2 + R-065h1,R-065h2 (max_num_seqs 512); harness modal_app.py c339a32ebf82c667, patches = results/R-065-code/hashes.txt; gpu_memory_utilization: vLLM default (no flag in serve_argv)

Filter: no speculation: fast per-user state - rows below 80% of the fastest tok/s/user at that concurrency are dropped. It selects a state on the x axis, not the highest tok/s/gpu; the dropped rows, the rows that failed validation and per-machine paired ratios follow the tables.

tok/s/gpu (mean ± std over kept rows)

| series | c=1 | c=2 | c=4 | c=8 | c=16 | c=32 | c=64 | c=128 | c=256 | c=384 | c=512 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| no speculation (vLLM) | 250±3 | 485±7 | 925±12 | 1753±18 | 3061±31 | 5183±31 | 8161±82 | 11171±155 | 13253±108 |  |  |
| upstream DFlash k=8 | 711±9 | 1270±15 | 2227±31 | 3507±55 | 5046±170 | 6266±52 | 7358±85 | 8324±1 | 8239±79 |  |  |
| ours: single-slot GDN + CPU/KV fixes | 725±15 | 1323±35 | 2328±63 | 3848±171 | 6041±246 | 7765±369 | 10206±72 | 11142±33 | 12167±0 |  |  |
| ours + adaptive verification (C-015, gate 16) | 718±15 | 1319±32 | 2294±60 | 3775±104 | 5461±178 | 7505±378 | 10980±529 | 13747±8 | 14944±84 |  |  |
| no speculation, max_num_seqs 512 |  |  |  |  |  |  |  |  | 12887±579 | 13792±398 | 12403±1568 |
| ours, high-concurrency config (table C, max_num_seqs 512) |  |  |  |  |  |  |  |  | 13261±159 | 13762±102 | 13422±0 |

rows kept / machines per point (no-spec pools `baseline` and `baseline_noat`, so rows can exceed machines)

| series | c=1 | c=2 | c=4 | c=8 | c=16 | c=32 | c=64 | c=128 | c=256 | c=384 | c=512 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| no speculation (vLLM) | 4 / 2 | 4 / 2 | 4 / 2 | 4 / 2 | 4 / 2 | 4 / 2 | 4 / 2 | 4 / 2 | 3 / 2 |  |  |
| upstream DFlash k=8 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 |  |  |
| ours: single-slot GDN + CPU/KV fixes | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 1 / 1 |  |  |
| ours + adaptive verification (C-015, gate 16) | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 |  |  |
| no speculation, max_num_seqs 512 |  |  |  |  |  |  |  |  | 4 / 2 | 4 / 2 | 2 / 2 |
| ours, high-concurrency config (table C, max_num_seqs 512) |  |  |  |  |  |  |  |  | 2 / 2 | 2 / 2 | 1 / 1 |

acceptance length (profiling phase, mean over kept rows)

| series | c=1 | c=2 | c=4 | c=8 | c=16 | c=32 | c=64 | c=128 | c=256 | c=384 | c=512 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| upstream DFlash k=8 | 4.47 | 4.46 | 4.48 | 4.44 | 4.43 | 4.23 | 4.16 | 4.22 | 4.28 |  |  |
| ours: single-slot GDN + CPU/KV fixes | 4.43 | 4.42 | 4.44 | 4.45 | 4.46 | 4.20 | 4.18 | 4.27 | 4.30 |  |  |
| ours + adaptive verification (C-015, gate 16) | 4.43 | 4.44 | 4.44 | 4.42 | 4.26 | 3.98 | 3.95 | 3.98 | 3.71 |  |  |
| ours, high-concurrency config (table C, max_num_seqs 512) |  |  |  |  |  |  |  |  | 3.47 | 3.43 | 3.44 |

TTFT p99 (ms) / end-to-end p99 (s), mean over kept rows

| series | c=1 | c=2 | c=4 | c=8 | c=16 | c=32 | c=64 | c=128 | c=256 | c=384 | c=512 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| no speculation (vLLM) | 60 / 2.1s | 88 / 2.1s | 150 / 2.3s | 118 / 2.4s | 162 / 2.7s | 297 / 3.3s | 545 / 4.3s | 774 / 6.3s | 1737 / 10.9s |  |  |
| upstream DFlash k=8 | 53 / 1.0s | 87 / 1.1s | 93 / 1.3s | 103 / 1.6s | 125 / 2.2s | 175 / 3.5s | 243 / 6.2s | 3763 / 12.2s | 10624 / 19.8s |  |  |
| ours: single-slot GDN + CPU/KV fixes | 42 / 1.0s | 76 / 1.1s | 86 / 1.2s | 104 / 1.5s | 109 / 1.9s | 144 / 2.7s | 256 / 4.3s | 977 / 8.5s | 791 / 15.0s |  |  |
| ours + adaptive verification (C-015, gate 16) | 44 / 1.0s | 76 / 1.1s | 84 / 1.2s | 113 / 1.5s | 108 / 2.1s | 150 / 2.9s | 264 / 4.1s | 404 / 6.8s | 778 / 13.1s |  |  |
| no speculation, max_num_seqs 512 |  |  |  |  |  |  |  |  | 2093 / 11.7s | 2658 / 16.0s | 3504 / 23.4s |
| ours, high-concurrency config (table C, max_num_seqs 512) |  |  |  |  |  |  |  |  | 971 / 13.1s | 1032 / 18.3s | 5425 / 25.4s |

no-spec rows dropped by the filter (no speculation: fast per-user state - rows below 80% of the fastest tok/s/user at that concurrency are dropped), with tok/s/gpu because the filter does not look at it

| series | run | config | c | tok/s/gpu | tok/s/user | fastest tok/s/user at c | tok/s/gpu vs the kept rows |
|---|---|---|---|---|---|---|---|
| no speculation, max_num_seqs 512 | R-065h1 | baseline_noat_s512 | 512 | 14268.5 | 30.94 | 44.26 | **higher** than every kept row (max kept 13511.7) |
| no speculation, max_num_seqs 512 | R-065h2 | baseline_noat_s512 | 512 | 14548.2 | 30.62 | 44.26 | **higher** than every kept row (max kept 13511.7) |

dropped (validation): rows excluded before any aggregation, and coordinates a manifest lists without a row

- R-065a1 baseline_noat c=256 (rejected): sweep error: incomplete profiling: 1023/1024 successful, 1024 requested; 1 errors {'ClientOSError': 1}; profiling phase (phase_manifest.json): 1023 of 1024 requests succeeded, total 1024, errors 1 (ClientOSError(104, 'Connection reset by peer')), cancelled=False
- R-065a1 dflash_k8_rc1_pb4g8sw_cg2304 c=None (rejected): config failed: URLError: <urlopen error [Errno 111] Connection refused>
- R-065a1 dflash_k8_rc1_pb4g8sw_cg2304 c=256 (missing): listed in manifest.json, no row in sweep.jsonl
- R-065h1 dflash_k8_rc1_pb4g8sw_stC_s512cg2560 c=None (rejected): config failed: URLError: <urlopen error [Errno 111] Connection refused>
- R-065h1 dflash_k8_rc1_pb4g8sw_stC_s512cg2560 c=512 (missing): listed in manifest.json, no row in sweep.jsonl

per-machine paired ratios (same run = same H100, same concurrency). Each cell: tok/s/gpu ÷ this machine's default no-spec config / ÷ its faster no-spec row (higher tok/s/gpu of the two); p99 = end-to-end p99 ÷ the default's (> 1 = slower tail). State: a no-spec row is fast if its tok/s/user is at least 80% of the fastest valid no-spec row at that concurrency on any machine drawn here, else **slow**. † = that denominator is slow and has less tok/s/gpu than this machine's fast no-spec row (or the machine has none at this c): the slow state inflates the ratio, a real measurement of vLLM's bistable no-spec baseline, not a speedup to quote. ‡ = slow per-user state, but at least the tok/s/gpu of this machine's fast row: a conservative ratio. Quote ÷ the faster row (the lower of the two ratios) unless it carries †.

vs no speculation (vLLM):

| run | c | `baseline` tok/s/gpu, state | `baseline_noat` tok/s/gpu, state | upstream DFlash k=8 | ours: single-slot GDN + CPU/KV fixes | ours + adaptive verification (C-015, gate 16) |
|---|---|---|---|---|---|---|
| R-065a1 | 1 | 253 fast | 253 fast | 2.832 / 2.832; p99 0.49 | 2.903 / 2.902; p99 0.49 | 2.874 / 2.874; p99 0.49 |
| R-065a1 | 2 | 491 fast | 491 fast | 2.609 / 2.606; p99 0.53 | 2.746 / 2.742; p99 0.49 | 2.734 / 2.730; p99 0.48 |
| R-065a1 | 4 | 934 fast | 936 fast | 2.409 / 2.402; p99 0.53 | 2.542 / 2.535; p99 0.52 | 2.503 / 2.495; p99 0.53 |
| R-065a1 | 8 | 1766 fast | 1770 fast | 2.007 / 2.003; p99 0.67 | 2.247 / 2.242; p99 0.60 | 2.179 / 2.174; p99 0.63 |
| R-065a1 | 16 | 3090 fast | 3085 fast | 1.672 / 1.672; p99 0.81 | 2.011 / 2.011; p99 0.69 | 1.808 / 1.808; p99 0.77 |
| R-065a1 | 32 | 5202 fast | 5216 fast | 1.197 / 1.194; p99 1.07 | 1.543 / 1.539; p99 0.80 | 1.494 / 1.490; p99 0.83 |
| R-065a1 | 64 | 8221 fast | 8242 fast | 0.888 / 0.885; p99 1.45 | 1.248 / 1.244; p99 1.01 | 1.381 / 1.378; p99 0.92 |
| R-065a1 | 128 | 11279 fast | 11313 fast | 0.738 / 0.736; p99 1.98 | 0.990 / 0.987; p99 1.37 | 1.219 / 1.216; p99 1.10 |
| R-065a1 | 256 | 13220 fast | dropped (validation) | 0.627 / 0.627; p99 1.80 |  | 1.135 / 1.135; p99 1.19 |
| R-065a2 | 1 | 248 fast | 247 fast | 2.841 / 2.841; p99 0.49 | 2.880 / 2.880; p99 0.49 | 2.852 / 2.852; p99 0.50 |
| R-065a2 | 2 | 480 fast | 479 fast | 2.622 / 2.622; p99 0.53 | 2.703 / 2.703; p99 0.49 | 2.700 / 2.700; p99 0.50 |
| R-065a2 | 4 | 916 fast | 913 fast | 2.407 / 2.407; p99 0.55 | 2.493 / 2.493; p99 0.53 | 2.457 / 2.457; p99 0.54 |
| R-065a2 | 8 | 1740 fast | 1734 fast | 1.993 / 1.993; p99 0.68 | 2.142 / 2.142; p99 0.64 | 2.127 / 2.127; p99 0.63 |
| R-065a2 | 16 | 3036 fast | 3031 fast | 1.622 / 1.622; p99 0.78 | 1.933 / 1.933; p99 0.70 | 1.757 / 1.757; p99 0.77 |
| R-065a2 | 32 | 5158 fast | 5153 fast | 1.222 / 1.222; p99 1.06 | 1.455 / 1.455; p99 0.87 | 1.403 / 1.403; p99 0.91 |
| R-065a2 | 64 | 8103 fast | 8080 fast | 0.915 / 0.915; p99 1.44 | 1.253 / 1.253; p99 1.00 | 1.309 / 1.309; p99 0.97 |
| R-065a2 | 128 | 10981 fast | 11111 fast | 0.758 / 0.749; p99 1.94 | 1.013 / 1.001; p99 1.34 | 1.251 / 1.237; p99 1.08 |
| R-065a2 | 256 | 13165 fast | 13374 fast | 0.622 / 0.612; p99 1.84 | 0.924 / 0.910; p99 1.38 | 1.131 / 1.113; p99 1.21 |

vs no speculation, max_num_seqs 512:

| run | c | `baseline_s512` tok/s/gpu, state | `baseline_noat_s512` tok/s/gpu, state | ours, high-concurrency config (table C, max_num_seqs 512) |
|---|---|---|---|---|
| R-065h1 | 256 | 13163 fast | 12019 fast | 1.016 / 1.016; p99 1.16 |
| R-065h1 | 384 | 13706 fast | 13299 fast | 1.009 / 1.009; p99 1.16 |
| R-065h2 | 256 | 13156 fast | 13212 fast | 0.999 / 0.995; p99 1.19 |
| R-065h2 | 384 | 14252 fast | 13911 fast | 0.961 / 0.961; p99 1.16 |
| R-065h2 | 512 | 13512 fast | 14548 **slow** | 0.993 / 0.923‡; p99 1.18 |

Rules: no-spec rows with tok/s/user < 0.8 x the fastest pooled row at the same concurrency are dropped (vLLM slow per-process/per-machine state); rows with tok/s/gpu < 0.7 x (tok/s/user x c) are flagged as a possible aiperf long tail (kept). Cells with n = 1 rest on a single row.
- long-tail? R-065a1 dflash_k8_cg2304 c=256: tok/s/gpu=8295 vs tok/s/user*c=21125
- long-tail? R-065a2 dflash_k8_cg2304 c=256: tok/s/gpu=8184 vs tok/s/user*c=20885
- long-tail? R-065h1 baseline_s512 c=512: tok/s/gpu=11295 vs tok/s/user*c=19600
- long-tail? R-065h2 baseline_s512 c=512: tok/s/gpu=13512 vs tok/s/user*c=22660
