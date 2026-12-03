# R-063 被测代码的冻结副本（2026-11-29）

这是最终 Pareto 测量 R-063 实际使用的代码，在开始 SR-002/SR-003 之后的修复（C-019 起）之前复制。
- `patches/` 的 7 个文件，sha256 前 16 位与 `results/R-063*/manifest.json` 的 `patches_sha256` 完全一致（复制前已核对）。
- `modal_app.py`：R-063 启动之后只改过 `_write_manifest` 和结果解析（见 docs/self_review.md）。
- `SHA256SUMS`：本目录所有文件的完整 sha256。

复现 R-063：把 `patches/` 放回 `infra/patches/`，`modal_app.py` 放回 `infra/`，再按 runlog R-060/R-063 的命令运行。
