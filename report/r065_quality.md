# Quality (D-027): results/R-065q/quality.json

n = 200; ref = `baseline@c32`; batch-shape repeat = `baseline@c8`. PASS needs |accuracy − ref| ≤ 1.5 points, and verbatim-identical and same-answer rates vs the ref ≥ the repeat's minus 5 points.

| config | accuracy (Δ vs ref) | verbatim identical vs ref | same answer vs ref | verdict |
|---|---|---|---|---|
| `baseline@c8` (repeat: sets the thresholds) | Δ -0.5 pts | 57.5% | 96.0% | reference |
| `dflash_k8_rc1_pb4g8sw_cg2304@c32` | 91.5% (-0.5 pts, -1 q) PASS | 59.5% (needs ≥ 52.5%) PASS | 95.0% (needs ≥ 91.0%) PASS | **PASS** |
| `dflash_k8_rc1_pb4g8sw_avdg16_cg2304@c32` | 90.5% (-1.5 pts, -3 q) PASS | 55.0% (needs ≥ 52.5%) PASS | 94.5% (needs ≥ 91.0%) PASS | **PASS** |

Overall: **PASS**

- note: outputs.json: output counts and identity rates checked against quality.json
