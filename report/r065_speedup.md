# Speedups (D-027): v3 per-machine paired table + TTFT p99

Machine = run; every ratio is within one machine at one concurrency. speedup = tok/s/gpu ÷ the faster of the machine's no-spec rows (the smaller of v3's two ratios), quoted unless that denominator carries † (slow per-user state that inflates the ratio; ‡ = slow but conservative). e2e p99 × and TTFT p99 × = the speculative row's p99 ÷ the default no-spec config's, as v3's e2e p99 column (> 1 = slower). Below 1.0 is written as such (D-027: 在 X 低于不投机).

## MT-Bench: R-065a1, R-065a2, R-065k1, R-065k2

### upstream DFlash k=8 vs no speculation (vLLM)

| c | R-065a1 speedup | e2e p99 × | TTFT p99 × | R-065a2 speedup | e2e p99 × | TTFT p99 × |
|---|---|---|---|---|---|---|
| 1 | 2.832 (÷ `baseline_noat`) | 0.49 | 0.93 | 2.841 | 0.49 | 0.80 |
| 2 | 2.606 (÷ `baseline_noat`) | 0.53 | 0.91 | 2.622 | 0.53 | 1.03 |
| 4 | 2.402 (÷ `baseline_noat`) | 0.53 | 0.47 | 2.407 | 0.55 | 0.63 |
| 8 | 2.003 (÷ `baseline_noat`) | 0.67 | 0.90 | 1.993 | 0.68 | 0.89 |
| 16 | 1.672 | 0.81 | 0.82 | 1.622 | 0.78 | 0.71 |
| 32 | 1.194 (÷ `baseline_noat`) | 1.07 | 0.57 | 1.222 | 1.06 | 0.58 |
| 64 | **0.885 (÷ `baseline_noat`) below no-spec** | 1.45 | 0.46 | **0.915 below no-spec** | 1.44 | 0.43 |
| 128 | **0.736 (÷ `baseline_noat`) below no-spec** | 1.98 | 5.21 | **0.749 (÷ `baseline_noat`) below no-spec** | 1.94 | 4.60 |
| 256 | **0.627 below no-spec** | 1.80 | 6.03 | **0.612 (÷ `baseline_noat`) below no-spec** | 1.84 | 6.11 |

### ours: single-slot GDN + CPU/KV fixes vs no speculation (vLLM)

| c | R-065a1 speedup | e2e p99 × | TTFT p99 × | R-065a2 speedup | e2e p99 × | TTFT p99 × |
|---|---|---|---|---|---|---|
| 1 | 2.902 (÷ `baseline_noat`) | 0.49 | 0.65 | 2.880 | 0.49 | 0.73 |
| 2 | 2.742 (÷ `baseline_noat`) | 0.49 | 0.77 | 2.703 | 0.49 | 0.92 |
| 4 | 2.535 (÷ `baseline_noat`) | 0.52 | 0.41 | 2.493 | 0.53 | 0.61 |
| 8 | 2.242 (÷ `baseline_noat`) | 0.60 | 0.83 | 2.142 | 0.64 | 0.96 |
| 16 | 2.011 | 0.69 | 0.66 | 1.933 | 0.70 | 0.67 |
| 32 | 1.539 (÷ `baseline_noat`) | 0.80 | 0.48 | 1.455 | 0.87 | 0.47 |
| 64 | 1.244 (÷ `baseline_noat`) | 1.01 | 0.45 | 1.253 | 1.00 | 0.48 |
| 128 | **0.987 (÷ `baseline_noat`) below no-spec** | 1.37 | 1.28 | 1.001 (÷ `baseline_noat`) | 1.34 | 1.26 |
| 256 |  |  |  | **0.910 (÷ `baseline_noat`) below no-spec** | 1.38 | 0.46 |

### ours + adaptive verification (C-015, gate 16) vs no speculation (vLLM)

| c | R-065a1 speedup | e2e p99 × | TTFT p99 × | R-065a2 speedup | e2e p99 × | TTFT p99 × |
|---|---|---|---|---|---|---|
| 1 | 2.874 (÷ `baseline_noat`) | 0.49 | 0.63 | 2.852 | 0.50 | 0.81 |
| 2 | 2.730 (÷ `baseline_noat`) | 0.48 | 0.79 | 2.700 | 0.50 | 0.90 |
| 4 | 2.495 (÷ `baseline_noat`) | 0.53 | 0.40 | 2.457 | 0.54 | 0.59 |
| 8 | 2.174 (÷ `baseline_noat`) | 0.63 | 0.81 | 2.127 | 0.63 | 1.12 |
| 16 | 1.808 | 0.77 | 0.66 | 1.757 | 0.77 | 0.66 |
| 32 | 1.490 (÷ `baseline_noat`) | 0.83 | 0.48 | 1.403 | 0.91 | 0.51 |
| 64 | 1.378 (÷ `baseline_noat`) | 0.92 | 0.47 | 1.309 | 0.97 | 0.50 |
| 128 | 1.216 (÷ `baseline_noat`) | 1.10 | 0.50 | 1.237 (÷ `baseline_noat`) | 1.08 | 0.54 |
| 256 | 1.135 | 1.19 | 0.40 | 1.113 (÷ `baseline_noat`) | 1.21 | 0.49 |

### ours, high-concurrency config (table C, max_num_seqs 512) vs no speculation, max_num_seqs 512

| c | R-065k1 speedup | e2e p99 × | TTFT p99 × |
|---|---|---|---|
| 256 | **0.995 (÷ `baseline_noat_s512`) below no-spec** | 1.20 | 0.54 |
| 384 | **0.946 (÷ `baseline_noat_s512`) below no-spec** | 1.25 | 0.85 |
| 512 | **0.924 below no-spec** | 1.30 | 1.91 |

### below no-spec, not quotable, excluded rows, gaps

- below no-spec: R-065a1 c=64 upstream DFlash k=8: 0.885
- below no-spec: R-065a1 c=128 upstream DFlash k=8: 0.736
- below no-spec: R-065a1 c=128 ours: single-slot GDN + CPU/KV fixes: 0.987
- below no-spec: R-065a1 c=256 upstream DFlash k=8: 0.627
- below no-spec: R-065a2 c=64 upstream DFlash k=8: 0.915
- below no-spec: R-065a2 c=128 upstream DFlash k=8: 0.749
- below no-spec: R-065a2 c=256 upstream DFlash k=8: 0.612
- below no-spec: R-065a2 c=256 ours: single-slot GDN + CPU/KV fixes: 0.910
- below no-spec: R-065k1 c=256 ours, high-concurrency config (table C, max_num_seqs 512): 0.995
- below no-spec: R-065k1 c=384 ours, high-concurrency config (table C, max_num_seqs 512): 0.946
- below no-spec: R-065k1 c=512 ours, high-concurrency config (table C, max_num_seqs 512): 0.924
- excluded: R-065a1 baseline_noat c=256 (rejected): sweep error: incomplete profiling: 1023/1024 successful, 1024 requested; 1 errors {'ClientOSError': 1}; profiling phase (phase_manifest.json): 1023 of 1024 requests succeeded, total 1024, errors 1 (ClientOSError(104, 'Connection reset by peer')), cancelled=False
- excluded: R-065a1 dflash_k8_rc1_pb4g8sw_cg2304 c=None (rejected): config failed: URLError: <urlopen error [Errno 111] Connection refused>
- excluded: R-065a1 dflash_k8_rc1_pb4g8sw_cg2304 c=256 (missing): listed in manifest.json, no row in sweep.jsonl
- excluded: R-065k2 dflash_k8_rc1_pb4g8sw_stC_s512 c=None (rejected): config failed: URLError: <urlopen error [Errno 111] Connection refused>
- excluded: R-065k2 dflash_k8_rc1_pb4g8sw_stC_s512 c=256 (missing): listed in manifest.json, no row in sweep.jsonl
- excluded: R-065k2 dflash_k8_rc1_pb4g8sw_stC_s512 c=384 (missing): listed in manifest.json, no row in sweep.jsonl
- excluded: R-065k2 dflash_k8_rc1_pb4g8sw_stC_s512 c=512 (missing): listed in manifest.json, no row in sweep.jsonl
- gaps: none

## GSM8K: R-065b1, R-065b2, R-065k3, R-065k4

### upstream DFlash k=8 vs no speculation (vLLM)

| c | R-065b1 speedup | e2e p99 × | TTFT p99 × | R-065b2 speedup | e2e p99 × | TTFT p99 × |
|---|---|---|---|---|---|---|
| 1 | 3.721 (÷ `baseline_noat`) | 0.39 | 1.06 | 3.697 | 0.43 | 1.36 |
| 2 | 3.431 | 0.45 | 1.40 | 3.370 | 0.45 | 1.39 |
| 4 | 3.161 (÷ `baseline_noat`) | 0.46 | 1.58 | 3.013 | 0.48 | 1.31 |
| 8 | 2.698 | 0.54 | 1.44 | 2.561 | 0.56 | 1.12 |
| 16 | 2.207 | 0.66 | 1.14 | 2.030 | 0.67 | 1.17 |
| 32 | 1.651 | 0.88 | 1.30 | 1.533 | 0.93 | 1.00 |
| 64 | 1.299 | 1.13 | 1.24 | 1.209 | 1.18 | 1.41 |
| 128 | 1.126 | 1.37 | 11.29 | 1.045 | 1.48 | 9.93 |
| 256 | **0.912 (÷ `baseline_noat`) below no-spec** | 1.38 | 14.68 | **0.819 (÷ `baseline_noat`) below no-spec** | 1.51 | 11.97 |

### ours: single-slot GDN + CPU/KV fixes vs no speculation (vLLM)

| c | R-065b1 speedup | e2e p99 × | TTFT p99 × | R-065b2 speedup | e2e p99 × | TTFT p99 × |
|---|---|---|---|---|---|---|
| 1 | 3.809 (÷ `baseline_noat`) | 0.35 | 0.97 | 3.793 | 0.38 | 1.25 |
| 2 | 3.617 | 0.39 | 1.25 | 3.544 | 0.41 | 1.29 |
| 4 | 3.311 (÷ `baseline_noat`) | 0.43 | 1.25 | 3.187 | 0.45 | 1.18 |
| 8 | 2.971 | 0.49 | 0.90 | 2.812 | 0.49 | 1.05 |
| 16 | 2.545 | 0.57 | 0.99 | 2.373 | 0.63 | 0.97 |
| 32 | 2.000 | 0.69 | 1.03 | 1.899 | 0.75 | 0.89 |
| 64 | 1.736 | 0.82 | 1.43 | 1.743 | 0.79 | 1.38 |
| 128 | 1.286 | 1.17 | 2.36 | 1.335 | 1.11 | 2.48 |
| 256 | 1.152 (÷ `baseline_noat`) | 1.23 | 1.26 | 1.179 (÷ `baseline_noat`) | 1.16 | 1.21 |

### ours + adaptive verification (C-015, gate 16) vs no speculation (vLLM)

| c | R-065b1 speedup | e2e p99 × | TTFT p99 × | R-065b2 speedup | e2e p99 × | TTFT p99 × |
|---|---|---|---|---|---|---|
| 1 | 3.767 (÷ `baseline_noat`) | 0.35 | 1.02 | 3.755 | 0.39 | 1.50 |
| 2 | 3.536 | 0.40 | 1.35 | 3.515 | 0.40 | 1.31 |
| 4 | 3.226 (÷ `baseline_noat`) | 0.45 | 1.31 | 3.143 | 0.45 | 1.25 |
| 8 | 2.838 | 0.51 | 0.98 | 2.759 | 0.52 | 0.97 |
| 16 | 2.275 | 0.67 | 1.01 | 2.173 | 0.70 | 1.06 |
| 32 | 1.868 | 0.77 | 1.01 | 1.691 | 0.91 | 0.88 |
| 64 | 1.697 | 0.88 | 0.93 | 1.706 | 0.86 | 1.35 |
| 128 | 1.475 | 0.99 | 1.11 | 1.489 | 0.99 | 1.10 |
| 256 | 1.230 (÷ `baseline_noat`) | 1.40 | 1.15 | 1.250 (÷ `baseline_noat`) | 1.37 | 1.00 |

### ours, high-concurrency config (table C, max_num_seqs 512) vs no speculation, max_num_seqs 512

| c | R-065k3 speedup | e2e p99 × | TTFT p99 × | R-065k4 speedup | e2e p99 × | TTFT p99 × |
|---|---|---|---|---|---|---|
| 256 | 1.136 (÷ `baseline_noat_s512`) | 1.09 | 1.77 | 1.156 (÷ `baseline_noat_s512`) | 1.03 | 1.63 |
| 384 | 1.108 (÷ `baseline_noat_s512`) | 1.08 | 1.28 | 1.118 (÷ `baseline_noat_s512`) | 0.93 | 1.18 |
| 512 | 1.090 (÷ `baseline_noat_s512`) | 1.11 | 1.49 | 1.102 (÷ `baseline_noat_s512`) | 1.07 | 1.34 |

### below no-spec, not quotable, excluded rows, gaps

- below no-spec: R-065b1 c=256 upstream DFlash k=8: 0.912
- below no-spec: R-065b2 c=256 upstream DFlash k=8: 0.819
- excluded: none
- gaps: none
