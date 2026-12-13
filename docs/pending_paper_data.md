# RAD-OPD 论文数据核对

依据[实验计划](../实验计划.md)和[实验数据](实验数据.md#论文实验执行记录2026-12-13-起)更新。2026-12-13 的修订删除了早期稿中的预测数值、插值、未执行方案、假设的 KL 曲线和吞吐加速比。2026-12-14 核对完四个候选步数后锁定 Step 128。表格只读取通过验收的结果，未完成处留空。

| 论文内容 | 数据与复核状态 |
|---|---|
| 动机图 | 原始 Thinking 模型 MATH-500 实测点和非 Thinking 模型 BBH 两种缓存的五档实测，区分读出与执行轮次。 |
| 训练与算量 | 603 题快照、三段训练、复用梯度路径、首 token、固定模型 prefill 和物理缓存口径均已核对。 |
| 九基准主表 | 七组统一 8K。原始固定四轮、固定两轮和 LoopOPD Step 96 固定两轮各验收 2,156 条。原始动态两档已核对 MATH-500，其余八套正在合并生成。RAD-OPD 两档复用 Step 128 的 MATH-500，0.40 已启动八套合并生成，0.10 安排在 4090 的原始 0.40 队列之后。 |
| 多采样和计算量 | 主表、P@4、平均实际解码轮数、平均新 token、每题 token-loop 和配对区间由同一份汇总生成。BF16 和 FP32 吞吐在实验记录中分开列出。 |
| 步数比较 | 已复核 96、128、160、192 两档。早期 16–80 均为固定两轮，只列在附录。 |
| 迁移、难度、位置和预算切片 | 已核对 Step 128 两档各 500 题。最终权重与逐题分析一致。 |
| 同前缀缓存替换 | 原始权重与 Step 128 各 24 题、1,371 个采样点完成，已逐点对齐和按题配对。 |
| MATH-500 消融 | 四阈值与八阈值、4K 与 8K、固定低阈值的原始记录已核验。Detach 已验证前向相等和复用分支梯度差异，48 步训练完成，正在运行两组各 500 题。 |
| Huginn | 两台 HK 的分词与题序已核对，待两卡配额空闲。第一阶段固定 32 轮与原生 KL 动态各 32 题，是否继续取决于实测现象。 |

## 复核入口

- [paper_data.py](../scripts/analysis/paper_data.py)核对训练记录、MATH-500 各组和逐题差值。
- [report_suite.py](../scripts/analysis/report_suite.py)读取原始回答、评分和权重指纹，按题自助重采样。锁定步数后传入 `--step`，写文档使用 `--write`，完整验收使用 `--require-all`。
- [probe_kv.py](../scripts/analysis/probe_kv.py)传入 `--step 0` 或最终更新步，固定 CPU FP32 和同一批生成前缀。
- [plot_motivation.py](../scripts/analysis/plot_motivation.py)、[plot_framework.py](../scripts/analysis/plot_framework.py)与[plot_training_dynamics.py](../scripts/analysis/plot_training_dynamics.py)按实测记录出图。[plot_pareto.py](../scripts/analysis/plot_pareto.py)与[plot_mechanism.py](../scripts/analysis/plot_mechanism.py)显式指定 `--step`。
- [paper_tables.py](../scripts/analysis/paper_tables.py)写入[表格源文件](../acl-style-files/observations.tex)。完整数据到齐后加 `--require-all`。更新[正文](../acl-style-files/acl_latex.tex)和图注，再以 latexmk、BibTeX 重新编译并检查引用与排版。
