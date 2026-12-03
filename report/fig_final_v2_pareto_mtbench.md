tok/s/gpu (mean ± std over kept rows)

| series | c=1 | c=2 | c=4 | c=8 | c=16 | c=32 | c=64 | c=128 | c=256 | c=384 | c=512 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| no speculation (vLLM) | 247±0 | 478±0 | 912±1 | 1730±2 | 3011±41 | 5148±14 | 8129±33 | 11149±35 | 13397±48 |  |  |
| upstream DFlash k=8 | 701±3 | 1263±10 | 2190±33 | 3425±0 | 4847±19 | 6234±154 | 7380±235 | 8325±227 | 8223±286 |  |  |
| ours: single-slot GDN + CPU/KV fixes | 705±3 | 1291±1 | 2250±7 | 3712±33 | 5717±122 | 7685±25 | 10070±24 | 11025±70 | 11991±46 |  |  |
| ours + adaptive verification (C-015, gate 16) | 700±2 | 1280±4 | 2242±27 | 3757±73 | 5458±30 | 7460±250 | 10937±256 | 13525±18 | 14970±2 |  |  |
| no speculation, max_num_seqs 512 |  |  |  |  |  |  |  |  | 13309±32 | 14259±111 | 14513±197 |
| ours, high-concurrency config (table C, max_num_seqs 512) |  |  |  |  |  |  |  |  | 13395±9 | 13890±1 | 13304±14 |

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
| no speculation, max_num_seqs 512 |  |  |  |  |  |  |  |  | 2020 / 11.2s | 2588 / 15.6s | 3377 / 20.3s |
| ours, high-concurrency config (table C, max_num_seqs 512) |  |  |  |  |  |  |  |  | 939 / 13.1s | 975 / 18.3s | 7436 / 27.1s |

Rules: no-spec rows with tok/s/user < 0.8 x the fastest pooled row at the same concurrency are dropped (vLLM slow per-process/per-machine state); rows with tok/s/gpu < 0.7 x (tok/s/user x c) are flagged as a possible aiperf long tail (kept). Cells with n = 1 rest on a single row.
- long-tail? R-063a1 dflash_k8_cg2304 c=128: tok/s/gpu=8164 vs tok/s/user*c=11828
- long-tail? R-063a1 dflash_k8_cg2304 c=256: tok/s/gpu=8021 vs tok/s/user*c=22612
- long-tail? R-063a2 dflash_k8_cg2304 c=128: tok/s/gpu=8486 vs tok/s/user*c=12213
- long-tail? R-063a2 dflash_k8_cg2304 c=256: tok/s/gpu=8426 vs tok/s/user*c=23697
