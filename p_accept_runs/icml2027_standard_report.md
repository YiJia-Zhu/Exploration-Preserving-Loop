# P-Accept Evaluation Report: RAD-OPD: Ragged-Aware Dynamic On-Policy Distillation for  Early Exit in Looped Language Models

> **Protocol Status:** `STANDARD PROTOCOL VERIFIED` · `K=10` `topic_matched` peers · `M=3` permutations · vision `ON` · bidirectional A/B+B/A pairwise `ON` · mean topic similarity `0.122` · Peer sources arXiv Verified 7 · arXiv Preprint 3

## Executive Verdict & Positioning

### Positioning: **Reject**  |  $P(\text{Accept}) = \mathbf{0.5\%}$ *(90% CI: [0.2%, 2.1%])*  |  Single-Shot Lottery $P_{\text{1-shot}} = \mathbf{4.3\%}$

```text
[ ★ REJECT ★ ] ── [ Borderline Reject ] ── [ Borderline Accept ] ── [ Accept ] ── [ Strong Accept ]
```

> **Takeaway:** Substantially below prior-year accepted peers; major technical or empirical rework is recommended before submission.

| Metric | Value | Interpretation |
| :--- | :--- | :--- |
| **$P(\text{Accept})$ (Oracle Consensus Merit)** | **0.5%** *(90% CI: 0.2%–2.1%)* | **0.02×** the ICML base rate (26.9%) — de-noised probability of clearing the consensus bar ($s^* > \tau^*$, removing committee lottery noise $v_v/m_v$) |
| **Single-Shot Committee Lottery ($P_{\text{1-shot}}$)** | **4.3%** *(90% CI: 2.6%–8.0%)* | Expected single-submission outcome under noisy $m$-reviewer committee variance ($v_v/m_v$; Arbuzov et al., 2026) |
| **Positioning Tier** | **Reject** (`-4.26` log-odds lift) | Cutoffs at ICML: Rej `<12.4%` · B-Rej `<30.4%` · B-Acc `<58.5%` · Acc `<77.1%` · Strong `≥77.1%` & Stage 2 `>50%` |
| **Target Venue** | **ICML** ($\pi_v = 26.9\%$ · review noise $v=2.85, m=3.5$ ($\gamma_v=0.970$)) | Benchmarked against $K = 10$ accepted ICML 2026 peers ($M = 3$ permutations) |
| **Offline Evaluator** | `host-subagent:gemini-4-neon` | Host subagent isolated mode (fresh prompt-isolated subagents; no web search) |
| **Signal Breakdown** | Listwise `0.3%` · Direct Pairwise `1.6%` | Fused with pairwise weight $\alpha_{pw} = 0.35$ |
| **Expected Scientific Contribution ($U_{harm}$)** | **`8.9%`** ($V=7\%$, $H=13\%$) | Supermodular $V \times H$ index preventing spotless zero-delta toys from outscoring imperfect real work |
| **Peer Alignment (Sanity Check)** | **68.8%** (`D=+0.38`, 11/16 pairs) | Gate `PASS` (INCONCLUSIVE) · exact perm `p=0.2667` (Spotlight `#3.7` · Poster `#6.0`) |

---

## Dimension Standing vs. 10 Accepted ICML 2026 Peers

| Dimension | Peer Percentile | Visual Standing | Mean Rank (of 11) | Assessment |
| :--- | :---: | :--- | :---: | :--- |
| **Novelty** | **6.7%** | `█░░░░░░░░░░░` | 10.33 | Needs strengthening |
| **Methodology** | **13.3%** | `██░░░░░░░░░░` | 9.67 | Needs strengthening |
| **Experiments** | **13.3%** | `██░░░░░░░░░░` | 9.67 | Needs strengthening |
| **Clarity** | **66.7%** | `████████░░░░` | 4.33 | Above accepted median |
| **Veto Resistance** | **10.0%** | `█░░░░░░░░░░░` | 10.00 | Needs strengthening |
| **Overall** | **10.0%** | `█░░░░░░░░░░░` | 10.00 | Needs strengthening |

- **Plackett-Luce Latent Margin ($\Delta_{PL}$):** `-3.916`
- **Novelty-Prioritized Plackett-Luce Margin ($\Delta_{PL,w}$):** `-3.523`
- **Symmetric Borda Mean ($m$):** `0.2000`
- **Permutation Stability ($\sigma_{perm}$):** `0.100`

---

## Direct Head-to-Head Pairwise Verification (Advocate + Skeptic · SRSWOR)

- **Record vs. SRSWOR Accepted Anchors (`#3 / #7 / #9`):** **0 / 3 wins** (`\hat{Q}_C = 0%`, exact 90% hypergeometric CI `[0%, 60%]`, SE `0.0%`, scoreless binary adjudication) · A/B+B/A swap-consistent `100%`

| Anchor Peer | Outcome | A/B Votes | Verdict Summary |
| :--- | :---: | :---: | :--- |
| `ICML2026_h7WBYYJF1Q` | **LOSS** | `Ref / Ref` | Under Expected Scientific Contribution E[H * Delta V], Paper_B decisively wins because its training-free diffusion-forcing reframing delivers large, verified wall-clock Pareto gains over strong same-constraint adaptive and speculative decoding baselines with strong core claim survival. Paper_A's surviving contribution is primarily diagnostic, as its post-training method fails to advance the compute-matched frontier over zero-training threshold adjustment and lacks causal ablation support for its central algorithmic components. |
| `ICML2026_tAhdexEwnz` | **LOSS** | `Ref / Ref` | Under E[H * Delta V], Paper_B wins because its verified multi-benchmark capability, OOD generalization, and 15x deployment-speedup gains over strong same-constraint rivals (DRAIL, GAIL-family, DP/FP) survive its localized formal and framing caveats, with truncated appendices treated neutrally. By contrast, Paper_A's primary method fails to advance the compute-matched Pareto frontier over simply raising tau on the untrained model and fails to validate its two core algorithmic components in its own controlled ablations, leaving primarily a lower-leverage diagnostic contribution. |
| `ICML2026_5RMsiXvUqS` | **LOSS** | `Ref / Ref` | Under Expected Scientific Contribution E[H * Delta V], Paper_B wins because its verified real-system vLLM latency and token-efficiency gains over same-constraint EAGLE3 across two mainstream LRM families and six benchmarks still yield a nontrivial net Pareto advance even after proportionally discounting its localized reporting, formalization, and data-disclosure caveats. Paper_A's cleaner statistical reporting cannot overcome the fact that RAD-OPD's headline accuracy gains reverse under simple threshold tuning of the untrained baseline, its core algorithmic components lack causal support over simpler ablations, and its surviving diagnostic findings on a single 1.4B model with proxy compute metrics represent a smaller frontier advance. |

- **Context-Isolated 3-Step Arbitration (`Prosecutor → Defender → Judge`):** ACTIVE (v41_full_3step_arbitration) · diagnostic triangle curl ratio `0.11`

---

## Peer-Comparative Diagnostics & Actionable Revisions

- **Champion Defense (`solid`):** RAD-OPD targets post-training adaptation of a pretrained reasoning looped LM to Ragged KV while keeping exit-gate weights frozen, reporting +11.0 to +47.5 pp Pass@1 gains at tau=0.10 across eight held-out benchmarks (nine-task macro average 43.6% vs. 13.8% for original Ouro and LoopOPD at tau=0.10), a ~4x reduction in fixed-prefix KV-substitution KL divergence, and empirical characterization of how depth shifts and response length jointly govern the token-loop Pareto frontier.
- **Veto Risk / Fatal Flaw Audit (`minor`):** At matched ~21K token-loop cost, untrained Original Ouro (tau=0.40) beats RAD-OPD (tau=0.10) by 3.0-15.8 pp across all eight held-out tasks (7/8 CIs exclude zero) and by 4.6 pp on MATH-500 (Table 1, Sec. 5.2, Fig. 3b).

### Stage A Factual Skeleton Audit (`v4_1`)

- **Soft Routing Hypotheses (overridable in Stage C):** `strict_novelty_ruler` · `empirical` · `light_or_medium_compute`
- **Core Claim:** The manuscript proposes Ragged-Aware Dynamic On-Policy Distillation (RAD-OPD), a post-training framework for looped language models that samples multi-threshold on-policy rollouts under last-exited key-value reuse (Ragged KV), replays recorded exit trajectories with differentiable KV indexing, and aligns student exit-depth distributions to a frozen four-loop teacher via response-balanced reverse KL divergence while freezing exit-gate parameters. Evaluated on Ouro-1.4B-Thinking across MATH-500 and eight held-out math, science, and coding benchmarks, RAD-OPD raises low-threshold (tau=0.10) Pass@1 relative to untrained Ouro and LoopOPD at the same threshold, reduces fixed-prefix KV-substitution KL divergence roughly fourfold, and characterizes how executed depth, response length, and higher-threshold baselines jointly determine the accuracy-compute trade-off.
- **P1 Minimal-Baseline Delta:** strong_prior: RAD-OPD (tau=0.10) trails untrained Original Ouro (tau=0.40) by -9.0 pp macro Pass@1 (-3.0 to -15.8 pp across all 8 held-out tasks, 7/8 CIs excluding zero; -4.6 pp on MATH-500) while using +0.2K higher macro token-loop cost (+107 token-loops on MATH-500; -796 on HumanEval [78, 1497], other 7/8 tasks span zero).
- **P2 Assumption Perturbation:** Relaxing the raw-threshold comparison to allow the baseline to adjust its own exit threshold (Original Ouro from tau=0.10 to tau=0.40) reverses the headline ranking: untrained Original Ouro at tau=0.40 achieves 52.6% macro Pass@1 at 20.9K token-loops vs. RAD-OPD (tau=0.10)'s 43.6% at 21.1K token-loops (-9.0 pp; trailing on all 8 held-out tasks by 3.0-15.8 pp). Similarly, evaluating RAD-OPD on token-loop cost rather than raw decode loops removes all tau<=0.10 operating points from the MATH-500 Pareto frontier (Fig. 3b), leaving only tau=0.40 near Fixed-3 and Original tau=0.60.
- **P3 Causal Replacement:** [unsupported] Differentiable Ragged KV replay (backpropagating through indexed reused KV entries): +0.4 pp [-3.0, 4.0] Pass@1 on MATH-500 at update 48 (68.2% vs. 67.8%; 341 vs. 339 solved), +0.087 loops (2.137 vs. 2.051), +308 token-loops (8,240 vs. 7,933); untested at update 128 or tau=0.40.
- **Input Visibility:** body `34755`/`34755` chars (truncated=`False`) · appendix `0` chars

### Where Your Draft Beats Accepted Peers
- [C2 vs strong_prior] 9-benchmark macro Pass@1 (%), 8 held-out paired Pass@1 deltas, mean decode loops, and generation cost (K token-loops): RAD-OPD (tau=0.10) trails untrained Original Ouro (tau=0.40) by -9.0 pp macro Pass@1 (-3.0 to -15.8 pp across all 8 held-out tasks, 7/8 CIs excluding zero; -4.6 pp on MATH-500) while using +0.2K higher macro token-loop cost (+107 token-loops on MATH-500; -796 on HumanEval [78, 1497], other 7/8 tasks span zero).
- [C2 vs strong_prior] 9-benchmark macro Pass@1 (%), mean decode loops, generation cost (K token-loops): At tau=0.10, RAD-OPD outperforms LoopOPD by +29.8 pp macro Pass@1 while executing +0.75 more loops and +7.4K (+54.0%) more token-loops; at tau=0.40, +4.2 pp macro Pass@1 at +0.59 loops and +3.2K (+15.8%) more token-loops.
- [C2 vs naive_one_line] 9-benchmark macro Pass@1 (%), per-task Pass@1, mean decode loops, generation cost (K token-loops): +29.8 pp macro Pass@1 (+37.6 pp [33.2, 42.0] on MATH-500; +11.0 pp BeyondAIME to +47.5 pp AMC23 across all 8 held-out tasks, all CIs excluding zero) at +0.40 loops (+0.24-0.51 on held-out) and +3.8K (+22.0%) macro token-loops.
- [C3 vs strong_prior] 9-benchmark macro Pass@1 (%), 8 held-out Pass@1 delta, mean decode loops, generation cost (K token-loops): Vs. Fixed-3: +1.3 pp macro (+1.2 pp [-1.3, 3.6] on 8 held-out tasks) at -3.5% ([0.9, 6.1]) held-out generation cost (-0.8K macro). Vs. Fixed-4: -2.7 pp macro (7/8 held-out CIs span zero; BeyondAIME drops -14.0 pp [-23.0, -5.0] from 30.0% to 16.0%) at -21.4% to -28.3% fewer token-loops across all 8 held-out tasks (-8.0K macro).

### Highest-Leverage Gaps & Revision Priorities
1. [CONTRADICTED | localized_caveat | C6] At update 48 (eval tau=0.10), Single-Threshold (tau=0.05) reaches 74.2% Pass@1 vs. 68.2% for Four-Threshold (+6.0 pp [2.4, 9.6]) at within-0.5% token-loop cost, while 4K cap also matches/edges out 8K cap at update 96 (Table 2, Sec. 5.4). (Path: Single-threshold training (tau=0.05) beats four-threshold training by +6.0 pp [2.4, 9.6] at update 48 (eval tau=0.10) -> Multi-threshold rollout sampling is not shown to outperform single-threshold distillation at low threshold.)
2. [UNSUPPORTED | localized_caveat | C6] Differentiable Ragged KV replay fails to show a statistically significant accuracy gain over Detach at 48 updates (68.2% vs. 67.8%, +0.4 pp [-3.0, 4.0], +0.087 loops) and is never evaluated at update 128 or tau=0.40 (Table 2, Sec. 5.4). (Path: Detach ablation removes gradient through reused KV -> MATH-500 Pass@1 changes by only +0.4 pp [-3.0, 4.0] at +308 token-loops at update 48 -> Core differentiable KV-reuse mechanism lacks demonstrated accuracy advantage over stop-gradient replay.)
3. [SCOPE_LIMITED | localized_caveat | C2] At matched ~21K token-loop cost, untrained Original Ouro (tau=0.40) beats RAD-OPD (tau=0.10) by 3.0-15.8 pp across all eight held-out tasks (7/8 CIs exclude zero) and by 4.6 pp on MATH-500 (Table 1, Sec. 5.2, Fig. 3b). (Path: RAD-OPD shifts exit distribution deeper at tau=0.10 (2.40 loops, 21.1K cost) -> Untrained Original Ouro at tau=0.40 achieves higher Pass@1 (52.6% vs. 43.6%) at lower average cost (20.9K) -> Low-threshold RAD-OPD does not improve the accuracy-compute Pareto frontier over simply raising tau on the untrained model.)
4. [SCOPE_LIMITED | localized_caveat | C3] Static vs. dynamic comparisons confound precision/backend (BF16 vLLM 0.26 vs. FP32 vLLM-RLT 0.2.0), omit wall-clock latency and KV-copy memory overhead, and omit Original tau=0.60 and Ragged-Aware baselines from held-out benchmarks (Sec. 5.1, Sec. 5.2, Sec. 6). (Path: Fixed-d baselines run BF16 vLLM 0.26 while dynamic policies run FP32 vLLM-RLT 0.2.0 and cost omits latency/memory -> Small accuracy/cost margins vs. Fixed-3 (+1.2 pp [-1.3, 3.6], -3.5% token-loops) and real deployment speedups remain unverified.)

### Blind Comparative Standing Notes
1. Bottom tier: despite commendable statistical rigor and a useful depth-length diagnostic insight, its proposed RAD-OPD method loses across all eight held-out benchmarks to simply raising the untrained model's threshold at matched compute, fails both core causal ablations (Detach null; single-threshold beats multi-threshold), and leaves blank placeholder rows in its main results table.
2. Bottom tier (#10): Exhibits exemplary statistical rigor and verified diagnostic insights on fixed-prefix KV-substitution KL and depth-length Pareto coupling, yet ranks near the bottom because its headline low-threshold method reverses by -9.0 pp across all eight held-out benchmarks against simply raising tau=0.40 on the untrained model at matched cost, both core algorithmic components fail causal ablation, latency is unmeasured, and Table 1 leaves unfinished blank rows.
3. Bottom tier (#9): Exhibits exemplary bootstrap rigor, a verified ~4x fixed-prefix KV-substitution KL reduction, and an honest depth-length Pareto diagnosis, yet sinks below Paper_10 because its proposed RAD-OPD method reverses against untrained Ouro (tau=0.40) at matched compute (-9.0 pp across held-out tasks), fails both core component ablations (Detach null; single-threshold beats multi-threshold), and leaves unfinished blank rows in Table 1.

---

## Reference Pool & Protocol Receipt

| # | Accepted Peer | Tier | Blind Rank | Pages | Topic Sim | Source |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| 1 | Learning to Evict from Key-Value Cache | Poster | `#1.3` | 30 | `0.180` | arXiv Verified |
| 2 | SpecExit: Accelerating Large Reasoning Model via Speculative Exit | Poster | `#9.0` | 17 | `0.121` | arXiv Preprint |
| 3 | Controlling the Risk of Corrupted Contexts for Language Models via Early-Exiting | Poster | `#10.0` | 24 | `0.058` | arXiv Verified |
| 4 | Decomposed On-Policy Distillation for Vision-Language Reasoning: Steering Gradients for Visual Grounding | Spotlight | `#4.7` | 24 | `0.094` | arXiv Verified |
| 5 | Theoretical Guarantees for One-Shot Magnitude Pruning and Compute-Adaptive Early Exit | Poster | `#4.3` | 44 | `0.118` | arXiv Verified |
| 6 | Hybrid Policy Distillation for LLMs | Poster | `#2.0` | 20 | `0.133` | arXiv Verified |
| 7 | Efficient Parallel Samplers for Recurrent-Depth Models and Their Connection to Diffusion Language Models | Spotlight | `#2.7` | 20 | `0.155` | arXiv Preprint |
| 8 | Rethinking Calibration for Early-Exit Neural Networks | Poster | `#6.0` | 18 | `0.133` | arXiv Verified |
| 9 | Adversarial Dual On-Policy Distillation from Expressive Teacher | Poster | `#7.0` | 27 | `0.103` | arXiv Preprint |
| 10 | Stabilizing Recurrent Dynamics for Test-Time Scalable Latent Reasoning in Looped Language Models | Poster | `#8.0` | 13 | `0.124` | arXiv Verified |

---

*Note: Reported $P(\text{Accept})$ is the de-noised Oracle Consensus Merit probability—removing human $m$-reviewer lottery noise ($v_v/m_v$; Arbuzov et al., 2026) to estimate the probability that your manuscript clears the deterministic infinite-reviewer quality bar ($s^* > \tau^*$) while preserving the exact venue base rate $\mathbb{E}[P(\text{Accept})] = \pi_v$. Single-Shot Committee Lottery $P_{\text{1-shot}}$ shows the attenuated single-submission probability including human committee noise.*


This ICML 2027 evaluation uses the ICML 2026 reference pool.
