# 图表勘误与引用规则（2026-11-29）

每张图对应哪次运行、哪个被测系统，有哪些已知缺陷，能不能引用。正文、slides 和 README 引用数字之前先查这里。

## 被测系统的版本

| 版本 | 代码 | gmu | 已知缺陷 |
|---|---|---|---|
| R-060 | 修复 C-018 之前 | 0.90 | C-018：后注册的 record buffer 没有组号，边界 checkpoint 写到组 0 的槽位（G8 配置、c≥32 受影响） |
| R-063 | `snapshots/r063/`（冻结副本，`tools/verify_r063.py` 离线核对） | 0.90 | C-012 让 drafter 的 5 个 SWA 层按非 causal 运行（c=1 接受长度 −1.05% MT / −0.56% GSM）；avdg16 含 C-014（已删）；C-010 v1 节拍；s256 有 1.48 GiB、s512 有 2.97 GiB 的 record buffer 在 KV 定容之后分配（靠 gmu 0.90 的余量兜住）；模型按仓库名加载（缓存里只有同一个 snapshot） |
| R-065（当前代码，D-026 之后） | `infra/`（C-019 至 C-024、H-002、H-003），哈希见 `results/R-065-code/hashes.txt` | 默认（1.0） | 默认 gmu 下有概率性的碎片 OOM：MT 上 s256 c=256 崩 3/17、表 C c=512 崩 2/4、表 C c=256/384 0/6；GSM 0/20（s256 c=256 0/14、表 C c=256/384/512 0/6）；崩溃的测点缺失。表 C 的 cg2560 让 drafter 在一步的请求数 ≥285 时走 eager（c=384、c=512 都会发生；D-011 规则要求 4608）。AV 配置的 KV 比非 AV 少 9.3%（C-024 的代价） |

## Pareto 图

| 文件 | 数据 | 汇总器 | 能否引用 |
|---|---|---|---|
| `fig_final_pareto_{mtbench,gsm8k}.*` | R-060 | v1 | **不能**：C-018 的写错槽位 bug 之下测得。只作为"修复前"的历史对照 |
| `fig_final_v2_pareto_{mtbench,gsm8k}.*` | R-063 | v2（冻结副本 `snapshots/r063/final_pareto.py`） | 只用于复现核对（`verify_r063` 的 (d) 逐字节一致）。引用改用 v3：v2 采纳了一行只完成 2046/2048 的测点（REV-005 5a），过滤规则也没有标注 |
| `fig_r065_pareto_{mtbench,gsm8k}.*` | R-065a1/a2/b1/b2/h1–h4 | v3 + caption（`analysis/r065_report.py pareto`） | **headline 用这一组**（D-027）。必须同时说明：默认 gmu；MT 上崩溃缺失的测点（MT 基座 c=256 只有 a2，表 C c=512 只有 h2）；差值见 `r065_delta.md`，A/B 见 `r065_ab.md`，质量见 `r065_quality.md` |
| `fig_final_v3_pareto_{mtbench,gsm8k}.*` | R-063 | v3（`analysis/final_pareto.py`） | 可以引用，但必须写明"R-063（冻结副本，gmu 0.90）"，并带上上面那一行的已知缺陷。比值一律用逐机配对表里不带 † 的格子，取两个比值中较小的那个（÷ 吞吐更高的不投机行），同时报 e2e p99 |

v3 图例中 "ours + adaptive verification (C-015, gate 16)" 少写了 C-014：R-063 的 avdg16 是 C-014 + C-015 + gate16。图不重画（`verify_r063` 的 (e) 依赖逐字节一致），在这里更正。

R-063 中可以引用的比值（v3 配对表）：

| 数据集 | 档位 | 比值（对不投机） | e2e p99 比 | 说明 |
|---|---|---|---|---|
| MT | avdg16 c=256 | 1.119 / 1.111（a1 / a2） | 1.19 / 1.17 | |
| MT | 表 C c=512 | 0.933 / 0.902（h1 / h2） | 1.32 / 1.33 | 低于不投机 |
| GSM | avdg16 c=256 | 1.209（b2） | 1.45 | b1 两行不投机都是慢状态，带 † |
| GSM | 表 C c=256 / 384 / 512 | 1.207 / 1.327 / 1.426‡（h4） | 0.97 / 0.87 / 0.85 | h3 三档都带 †；1.426 是对吞吐更高的慢状态行的保守值，对默认行为 1.436 |

## 机制图（`report/figures/`）

由 `analysis/figures.py` 和 `analysis/errorbars.py` 生成，都在 R-030 之前，gmu 0.90，代码是当时的版本（早于 C-018、C-012 及其修复）：

| 图 | 数据 |
|---|---|
| fig1_crossover、fig8_memory_model | R-004 |
| fig2_cudagraph_cap | R-006b |
| fig3_adaptive_verification | R-009c |
| fig4_cost_shape | R-009b |
| fig5_draft_length | R-007 |
| fig6_nsys_breakdown | R-011 |
| fig7_quality | R-010 |
| fig9_single_slot | R-016c、R-023 |
| fig10_single_slot_prefix_caching | R-023 |
| fig11_errorbars | R-006、R-024a–d |
| fig12_cross_dataset | R-024、R-026a–d |

这些图可以用来说明机制（交叉点、graph 上限、AV 代价曲线、显存模型等），不能当作最终性能数字。

## 其他需要随数字一起说明的事

- 前缀缓存的混杂（REV-005 6c）：MT c=256 的命中率，不投机 25.97/25.93%，上游 DFlash 0.71/0.35%，avdg16 28.95/27.70%；GSM 全部为 0。对"对不投机"的比值影响很小，主要影响 MT 上"对上游"的比值。
- 不投机基线的双稳态：同一配置在不同进程或机器上，per-user 吞吐可能落在快、慢两种状态之一；配对表用 †/‡ 标出。
- 上游 AV 在默认 gmu 下无法启动（R-064v8，vLLM 0.34.0 的缺陷）；R-063 的上游 DFlash 基线不开 AV，不受影响。

## R-065 的引用规则（D-028，2026-11-29 20:45）
- 引用 R-065 的任何高并发数字时，同时写明默认 gmu 下的碎片崩溃率：MT 上 s256 配置在 c=256 崩 3/17、表 C（cg2560）在 c=512 崩 2/4、c=256/384 0/6，GSM 0/20（s256 c=256 0/14、表 C 0/6）；崩溃的测点在图中缺失，没有补跑来掩盖。这是我们配置在默认 gmu 下的稳健性缺陷，不是测量误差。
- 表 C 的高并发数字改用 cg4608（R-065k1–k4，与 cg2560 只差 CUDA graph 捕获上限）：GSM c=512 为 1.090 / 1.102（k3/k4），MT c=512 为 0.924（k1；k2 在 c=256 因 FA3 工作区 OOM 崩溃，不是 drafter）。cg2560 的 R-065h 结果（`fig_r065cg2560_pareto_*`）只作为"违反 D-011 规则的配置会怎样"的对照。
- C-010：R-065 的数字对应带门槛的交付配置；A/B 表明门槛无益甚至有害（`report/r065_ab.md`），答辩照实说明。
