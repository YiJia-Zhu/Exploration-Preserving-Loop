# RAD-OPD 论文数据核对

依据[实验计划](../实验计划.md)和[实验数据](实验数据.md#论文实验执行记录2026-12-13-起)更新。2026-12-13 删除预测数值、插值、未执行方案、假设的 KL 曲线和吞吐加速比。12 月 14 日核对四个候选步数后锁定 Step 128。12 月 16 日完成全部八组验收，已更新[论文 PDF](../acl-style-files/acl_latex.pdf)和附录。

| 论文内容 | 数据与复核状态 |
|---|---|
| 动机图 | 原始 Thinking 模型 MATH-500 实测点和非 Thinking 模型 BBH 两种缓存的五档实测，区分读出与执行轮次。 |
| 训练与算量 | 603 题快照、三段训练、复用梯度路径、首 token、固定模型 prefill 和物理缓存口径均已核对。 |
| 九基准主表 | 原始 Ouro 和 RAD-OPD Step 128 各评两种固定深度和两档动态阈值。MATH-500 与 HumanEval 最多生成 8,192 个新 token，其余七套为 16,384。统一 8K 历史对照单列。[八组共 17,248 条](实验数据.md#八组主实验最终核对)已验收，主表 72 个实测结果齐全。 |
| 多采样和计算量 | 主表、P@4、平均实际解码轮数、平均新 token、每题 token-loop 和配对区间由同一份汇总生成。BF16 和 FP32 吞吐在实验记录中分开列出。 |
| 步数比较 | 已复核 96、128、160、192 两档。Step 160 未入选，固定轮次未追加，对应两格留空。早期 16–80 均为固定两轮，只列在附录。 |
| 迁移、难度、位置和预算切片 | 已核对 Step 128 两档各 500 题。最终权重与逐题分析一致。 |
| 同前缀缓存替换 | 原始权重与 Step 128 各 24 题、1,371 个采样点完成，已逐点对齐和按题配对。 |
| MATH-500 消融 | 四阈值与八阈值、4K 与 8K、固定低阈值的原始记录已核验。Detach 已验证前向相等和复用分支梯度差异，48 步训练完成，[两组全量评测](实验数据.md#step-48-复用梯度与训练阈值的配对消融)已完成。保留复用梯度增加 0.4 个百分点，配对区间跨零。 |
| Huginn | 已回传核验 64 条，原生动态平均 10.063 轮，P@1 差值区间跨零。[复核](实验数据.md#huginn-的缓存读取与未提取答案复核)覆盖 616,500 次循环层调用和 11 条未提取回答。停止在现象验证，单独报告。 |

## 复核入口

- [paper_data.py](../scripts/analysis/paper_data.py)核对训练记录、MATH-500 各组和逐题差值。
- [depth_pairs.py](../scripts/analysis/depth_pairs.py)读取已核验的 MATH-500 输出，按题配对重采样，重算每次样本的 token 加权平均轮数、P@1 和算量差区间。
- [report_suite.py](../scripts/analysis/report_suite.py)读取原始回答、评分和权重指纹，按题自助重采样。锁定步数后传入 `--step`，写文档使用 `--write`，完整验收使用 `--require-all`。
- [probe_kv.py](../scripts/analysis/probe_kv.py)传入 `--step 0` 或最终更新步，固定 CPU FP32 和同一批生成前缀。
- [plot_motivation.py](../scripts/analysis/plot_motivation.py)与[plot_training_dynamics.py](../scripts/analysis/plot_training_dynamics.py)按实测记录出图。[框架图](../acl-style-files/figures/fig_framework_kv.pdf)单列推理示例和训练流程，区分不同 KV 状态和分配的物理槽。[plot_pareto.py](../scripts/analysis/plot_pareto.py)与[plot_mechanism.py](../scripts/analysis/plot_mechanism.py)显式指定 `--step`。
- [paper_tables.py](../scripts/analysis/paper_tables.py)以 `--require-all` 生成[表格源文件](../acl-style-files/observations.tex)。[正文](../acl-style-files/acl_latex.tex)与附录已区分选步和泛化、相同阈值与固定深度对照、评分敏感性和物理缓存。latexmk 与 BibTeX 编译得到 13 页，21 条文献，已检查排版与交叉引用。

本机有全部原始输出时，从仓库根目录复核主表和配对区间的命令如下。

```bash
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/analysis/report_suite.py --step 128 --write --require-all
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/analysis/paper_tables.py --require-all
```
