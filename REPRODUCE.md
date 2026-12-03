# Reproduce

All runs use Modal (one H100 80GB per container; `gpu="H100!"` pins the type). The vLLM server and
the aiperf client run in the same container and talk over localhost.

## 1. Setup

```bash
python -m venv .venv && .venv/bin/pip install modal matplotlib numpy
.venv/bin/modal token new                                   # Modal account
.venv/bin/modal secret create huggingface HF_TOKEN=<token>  # used to download the weights
.venv/bin/modal run infra/modal_app.py::download_models     # CPU only: weights into the inco-hf-cache volume
```

- The image installs vLLM 0.34.0 and aiperf 0.13.0 (`infra/modal_app.py`).
- The models are pinned to Hugging Face commits:
  - `Qwen/Qwen3.5-4B` @ `851bf6e8`
  - `z-lab/Qwen3.5-4B-DFlash` @ `9a1996cc`
- Results go to the `inco-results` volume under `<run-id>/` (mounted at `/results` in the container). Every entry point requires a
  new `--run-id`.

## 2. Configs

Each config is one server launch. Patches are selected with environment variables (`SERVE_ENV` in
`infra/modal_app.py`).

| Config | Meaning |
|---|---|
| `baseline`, `baseline_noat` | No speculation (the two differ only in FlashInfer autotune; the faster one is the denominator) |
| `dflash_k8_cg2304` | Upstream DFlash k=8 with the CUDA-graph cap fix (wall 0) |
| `dflash_k8_rc1_pb4g8sw_cg2304` | Ours, fixed k=8: walls 0–2 and 4 |
| `dflash_k8_rc1_pb4g8sw_avdg16_cg2304` | Ours + adaptive verification: walls 0–4 |
| `baseline_s512`, `baseline_noat_s512`, `dflash_k8_rc1_pb4g8sw_stC_s512` | `max_num_seqs 512`, static k table (k=4 above 64 requests) |

Common server flags: `--max-num-seqs 256 --async-scheduling --max-model-len 8192
--language-model-only`, default `gpu_memory_utilization`.

## 3. Pareto sweep (R-065)

The server starts once per config; the client sweeps concurrency. Each point runs max(128, 4c)
requests (streaming chat, temperature 0, output length 512).

```bash
CFG=baseline,baseline_noat,dflash_k8_cg2304,dflash_k8_rc1_pb4g8sw_cg2304,dflash_k8_rc1_pb4g8sw_avdg16_cg2304
REV=dflash_k8_rc1_pb4g8sw_avdg16_cg2304,dflash_k8_rc1_pb4g8sw_cg2304,dflash_k8_cg2304,baseline_noat,baseline
C=1,2,4,8,16,32,64,128,256

# MT-Bench, two machines (the second run reverses the config order)
.venv/bin/modal run infra/modal_app.py::sweep --run-id R-065a1 --configs $CFG --concurrencies $C --dataset spec_al_mtbench --min-requests 128
.venv/bin/modal run infra/modal_app.py::sweep --run-id R-065a2 --configs $REV --concurrencies $C --dataset spec_al_mtbench --min-requests 128
# GSM8K, two machines
.venv/bin/modal run infra/modal_app.py::sweep --run-id R-065b1 --configs $CFG --concurrencies $C --dataset spec_al_gsm8k --min-requests 128
.venv/bin/modal run infra/modal_app.py::sweep --run-id R-065b2 --configs $REV --concurrencies $C --dataset spec_al_gsm8k --min-requests 128

# max_num_seqs 512 (static k table), c = 256-512
S512=baseline_s512,baseline_noat_s512,dflash_k8_rc1_pb4g8sw_stC_s512
.venv/bin/modal run infra/modal_app.py::sweep --run-id R-065k1 --configs $S512 --concurrencies 256,384,512 --dataset spec_al_mtbench --min-requests 128
.venv/bin/modal run infra/modal_app.py::sweep --run-id R-065k3 --configs $S512 --concurrencies 256,384,512 --dataset spec_al_gsm8k --min-requests 128
```

Each run takes about 1–2 hours on one H100. Runs with different `--run-id`s can go in parallel.

## 4. Quality check (GSM8K, n=200, greedy)

The no-speculation baseline also runs at a second concurrency, to measure how much outputs change
from batch shape alone.

```bash
.venv/bin/modal run infra/modal_app.py::quality --run-id R-065q \
  --configs baseline,dflash_k8_rc1_pb4g8sw_cg2304,dflash_k8_rc1_pb4g8sw_avdg16_cg2304 \
  --n 200 --concurrency 32 --baseline-repeat-concurrency 8 --ref baseline
```

## 5. Tables and figures

```bash
mkdir -p results
for r in R-065a1 R-065a2 R-065b1 R-065b2 R-065k1 R-065k3 R-065q; do
  .venv/bin/modal volume get inco-results $r results/
done
.venv/bin/python -I -B analysis/r065_report.py pareto
.venv/bin/python -I -B analysis/r065_report.py speedup -o report/r065_speedup.md
.venv/bin/python -I -B analysis/r065_report.py quality -o report/r065_quality.md
.venv/bin/python analysis/slide_figures.py            # wall figures (numbers copied from the run logs)
```

## 6. Profiling

```bash
# nsys trace of a steady-state window (100 engine steps)
.venv/bin/modal run infra/modal_app.py::profile --run-id <id> --config dflash_k8_rc1_pb4g8sw_cg2304 --concurrency 128 --dataset spec_al_mtbench
# in-process Python stack sampler (py-spy cannot attach on Modal)
.venv/bin/modal run infra/modal_app.py::pyspy --run-id <id> --config dflash_k8_rc1_pb4g8sw_cg2304 --concurrency 128
```

## 7. Kernel tests

Bitwise comparisons against upstream's Triton GDN kernels, run on an H100 inside the vLLM image:

```bash
.venv/bin/modal run infra/modal_app.py::gdn_rc_unit_test --run-id <id> --script test_gdn_rc_vs_upstream.py
.venv/bin/modal run infra/modal_app.py::gdn_rc_unit_test --run-id <id> --script test_gdn_rc_single_align.py
.venv/bin/modal run infra/modal_app.py::gdn_rc_unit_test --run-id <id> --script test_c018_align_groups.py
.venv/bin/modal run infra/modal_app.py::gdn_rc_unit_test --run-id <id> --script test_c3b.py
```

## Notes

- Compare only ratios measured on the same machine. Throughput differs by 2–13% between H100s.
- Run R-065 under the default `gpu_memory_utilization`. Some MT-Bench points can hit the
  fragmentation OOM listed in `report/ERRATA.md`.
