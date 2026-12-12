# RAD-OPD 训练题池

下列 JSONL 源自 DAPO-Math-17k，保留题目、答案和题面的原始消息。筛选按规范化题面去重，并排除与 MATH-500、AIME 2024–2026、OlympiadBench 和 amc23 的题面重合。数据沿用 Apache License 2.0。[上游数据集](https://huggingface.co/datasets/BytedTsinghua-SIA/DAPO-Math-17k) · [许可证](LICENSE)

| 文件 | 题数 | 筛选条件 |
| --- | ---: | --- |
| [train.jsonl](train.jsonl) | 1094 | 四轮教师独立作答 4 次，至少答对 2 次 |
| [short_train.jsonl](short_train.jsonl) | 435 | `train.jsonl` 的顺序子集，至少 2 条教师回答在 4,096 个新 token 内答对并正常 EOS |
| [short_train_8k.jsonl](short_train_8k.jsonl) | 823 | `train.jsonl` 的顺序子集，至少 2 条教师回答在 8,192 个新 token 内答对并正常 EOS |

默认训练用 8K 子集，按文件顺序每步取 4 题，96 步共使用前 384 题。[默认配置](../../configs/rad_opd.json)

每行包含 `id`、`messages`、`answer` 和 `problem_sha256`。`id` 使用 DAPO 原始 UUID，历史教师记录中的 Parquet 行号可通过映射查回。[导出校验](export_report.json) · [旧 ID 映射](legacy_id_map.json)
