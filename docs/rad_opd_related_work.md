# RAD-OPD 相关工作

## 动态早退与缺失的深轮 KV

设历史 token 在第 $e$ 轮退出。之后的 token 执行到第 $d>e$ 轮时，逐轮独立的缓存中缺少该历史 token 的第 $d$ 轮 KV。Ragged KV 按需读取它最后执行的第 $e$ 轮 KV，并保留早退前已经计算的逐轮 KV。这个策略叫作 `last-exited cache` 或 `KV reuse`。Huginn 已在测试时自适应推理中采用最后可用 KV，CDB 将这条规则用于循环模型的动态批处理。CDB 的 Ouro 早退实验将最低退出深度设为 2，GSM8K 上表现良好的工作点约为 2.5 轮。[Huginn，§6.1](https://arxiv.org/abs/2502.05171) · [CDB，§4.2、附录 E.2](https://arxiv.org/abs/2608.09444)

*Do Halting Heads Really Save Compute in Looped Language Models?* 将缺失位置的处理分为屏蔽、复制退出隐状态再计算 KV、直接复用退出轮 KV。对 Ouro-1.4B 的 `τ=0.05`，直接复用与保持首 token 可见的方案在 bit-per-byte 上接近，但平均执行轮数从 2.65 升至 2.83。作者自行预训练的循环模型则能用直接复用找回屏蔽缺失位置所损失的大部分性能。普通 Transformer 的 CALM 也研究了同一个自回归依赖，在跳过层中使用历史 token 的早退隐状态构造所需表示。[Halting Heads，附录 E.5–E.6](https://arxiv.org/abs/2610.32246) · [CALM，§3.2–3.3](https://arxiv.org/abs/2207.07061)

## 让训练适应实际缓存

*Enabling Dynamic Computation in Looped LMs* 提出 **Ragged-aware training**，交替执行 dense 训练步与 Ragged 训练步。在 Ragged 步，从当前退出门采样每个 token 的退出深度，按部署时的缓存规则进行前向，并在退出轮计算真实下一 token 的交叉熵。该方法在从头训练的 160M Ouro 上改善了全局退出先验模型的 Ragged PPL，图 5 的工作点约为 3 轮。AdaPonderLM 也把最后可用 KV 的复用放进训练前向，并共同学习每轮的停止门控。其 Pythia 模型覆盖 70M–410M 参数的预训练和最高 2.8B 参数的继续预训练。[Ragged KV，§5、Fig. 5](https://arxiv.org/abs/2610.09013) · [AdaPonderLM，Fig. 2](https://arxiv.org/abs/2603.01914)

*Practice Makes Fluent* 从预训练 Ouro 出发，用冻结初始模型的终轮预测监督浅轮，另加入终轮锚定损失，并联合训练退出门。其 Crafter 实验有实际 Ragged KV 解码，Ouro-1.4B 在新世界的平均成就数为 8.02，SFT 基线为 7.19，Ragged 组平均执行 2.52 轮。其语言模型实验包含 MATH-500，采用 dense readout，深度指标记录所选读出轮次。[FLUENT，§4.2、§4.5](https://arxiv.org/abs/2611.33722)

跨轮缓存也可用固定的写入和读取规则来训练。*The Surprising Effectiveness of Shared Memory in Looped Transformers* 在预训练时让首轮写入共享 KV，深轮读取这份记忆并保留各自的局部窗口。*Architectures and KV Replay for Depth-Recurrent Language Models* 让指定轮次写入 KV，其余轮次计算自身的 query 并复用已写入的 KV。MELT 从预训练 Ouro 出发，使用门控把各轮信息合入共享缓存，再以分块训练和注意力对齐蒸馏适配，在 MATH-500、AIME 等任务上验证了这套缓存结构。[Shared Memory](https://arxiv.org/abs/2610.02383) · [KV Replay](https://arxiv.org/abs/2611.19446) · [MELT](https://arxiv.org/abs/2605.07721)

## 历史 KV 的成熟度与长生成稳定性

DAS 分别干预历史前缀的 Key 和 Value，发现保留满深 Value 能明显提高浅轮草稿质量。该方法让浅轮 query 读取已经验证的满深 Value，并用满深模型验证草稿。TaH2 采用另一种动态注意力规则，让当前轮查询可见的历史实际执行状态，并联合后训练主干与退出决策器，在 AIME 上报告更好的精度与解码算量关系。[DAS](https://arxiv.org/abs/2609.34538) · [TaH2，§4、附录 A.2.1](https://arxiv.org/abs/2609.35748)

*Looped Latent Attention* 研究 Ouro 跨轮 KV 的压缩重建。用教师前缀拟合缓存编码器后，即使逐 token 对齐误差较低，长生成仍容易无法给出最终答案。再用学生自身生成的前缀做在策略蒸馏，4× 压缩下的 MATH-500 准确率从 43% 提高到 66%。这表明缓存误差可随模型访问的生成前缀变化而累积，也解释了为何验证缓存适配时需要测完整生成与答案提取率。[Looped Latent Attention，§6、Fig. 7、Table 4](https://arxiv.org/abs/2607.15456)

## RAD-OPD 的问题定位

LoopOPD 在学生生成的前缀上，用终轮教师监督较浅轮次。RAD-OPD 把这一监督应用到学生真实 Ragged KV rollout 的退出轨迹上。冻结满深教师在相同文本前缀上用完整逐轮 KV 打分，学生沿实际退出深度重放，并保留跨轮 KV 复用路径的梯度。训练更新 Ouro-Thinking 的共享主干，冻结原生退出门。[LoopOPD](https://arxiv.org/abs/2610.10623) · [RAD-OPD 主方案](rad_opd_current_plan.md)

这组工作的直接衔接点是 Ragged-aware 交叉熵训练对缓存条件的匹配，以及在策略蒸馏对真实生成前缀的覆盖。本文关心低实际深度下的数学 Pass@1、生成截断和总 token-loop。将原生 Ouro KV、Ragged KV 与固定浅轮放在同一评测中，可以分别观察在相同读出规则下更换缓存的影响，以及动态分配深度能否在相近总算量下提高准确率。[Ragged-aware training](https://arxiv.org/abs/2610.09013) · [验证设计](rad_opd_current_plan.md#6-验证设计)
