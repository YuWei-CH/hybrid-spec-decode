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

Rules: no-spec rows with tok/s/user < 0.8 x the fastest pooled row at the same concurrency are dropped (vLLM slow per-process/per-machine state); rows with tok/s/gpu < 0.7 x (tok/s/user x c) are flagged as a possible aiperf long tail (kept). Cells with n = 1 rest on a single row.
- slow state dropped: R-063b1 baseline c=256 tok/s/user=33.6 (fastest 62.1)
- slow state dropped: R-063b1 baseline_noat c=256 tok/s/user=33.8 (fastest 62.1)
- slow state dropped: R-063h3 baseline_s512 c=256 tok/s/user=34.0 (fastest 59.2)
- slow state dropped: R-063h3 baseline_noat_s512 c=256 tok/s/user=34.7 (fastest 59.2)
- slow state dropped: R-063h3 baseline_s512 c=384 tok/s/user=21.5 (fastest 37.5)
- slow state dropped: R-063h3 baseline_noat_s512 c=384 tok/s/user=22.0 (fastest 37.5)
- slow state dropped: R-063h3 baseline_s512 c=512 tok/s/user=15.9 (fastest 36.7)
- slow state dropped: R-063h3 baseline_noat_s512 c=512 tok/s/user=17.8 (fastest 36.7)
- slow state dropped: R-063h4 baseline_noat_s512 c=512 tok/s/user=27.5 (fastest 36.7)
- long-tail? R-063b1 dflash_k8_cg2304 c=256: tok/s/gpu=9345 vs tok/s/user*c=25494
- long-tail? R-063b2 dflash_k8_cg2304 c=256: tok/s/gpu=12596 vs tok/s/user*c=33673
- long-tail? R-063h4 baseline_s512 c=512: tok/s/gpu=12411 vs tok/s/user*c=18809
