#!/usr/bin/env python3
"""Compare policy entropy before and after RAD-OPD on the first MATH-500 problem.

Score the saved rollouts with .venv/bin/python and --score, then render with
uv run --no-project --with matplotlib scripts/analysis/rollout_entropy.py
"""

import argparse
import json
import math
import sys
from pathlib import Path
from statistics import correlation, mean


ROOT = Path(__file__).resolve().parents[2]
BASELINES = ROOT / "ep_loop_runs/baselines"
EVALUATION = BASELINES / "rad_opd_ouro_step48_math500_tau015_20261208"
DATA = ROOT / "data/rad_opd_benchmarks/MATH-500/test.jsonl"
ORIGINAL = ROOT / "models/Ouro-1.4B-Thinking"
TRAINING = BASELINES / "rad_opd_ab_four_tau_clip10_step48_20261206/RAD-OPD"
STEP48 = TRAINING / "checkpoints/update_000048/huggingface"
SETUPS = (
    ("Before RAD-OPD", "ouro", ORIGINAL, BASELINES / "rad_opd_ouro_math500_baselines_20261207/ragged.json"),
    ("After RAD-OPD · Step 48", "step48", STEP48, TRAINING / "resolved_config.json"),
)
THRESHOLD = 0.15
WINDOW = 9


def saved_rollout(path, problem_id):
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["id"] == problem_id and row["sample"] == 0 and row["exit_threshold"] == THRESHOLD:
                if (row["policy"] != "ragged" or row["weight_dtype"] != "float32"
                        or len(row["tokens"]) != row["response_tokens"]
                        or row["actual_execution_depths"] != row["actual_student_exit_depths"]
                        or len(row["actual_execution_depths"]) != row["response_tokens"]
                        or row["actual_execution_depths"][0] != row["max_loops"]
                        or any(not 1 <= value <= row["max_loops"] for value in row["actual_execution_depths"])):
                    raise ValueError(f"Invalid FP32 Ragged KV response in {path}")
                return row
    raise ValueError(f"Missing sample 0 for {problem_id} at threshold {THRESHOLD:g} in {path}")


def entropy(backend, states):
    values = []
    for part in states.split(32):
        log_probs = backend.head(part).log_softmax(dim=-1)
        values.extend((-(log_probs.exp() * log_probs).sum(dim=-1)).tolist())
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Nonfinite entropy in the replay")
    return values


def score(max_tokens, cpu_threads):
    sys.path.insert(0, str(ROOT))
    import torch
    from transformers import AutoTokenizer

    from ep_loop.config import load_config
    from ep_loop.data import prompt_ids
    from ep_loop.evaluation_data import load_evaluation_records
    from ep_loop.ouro import load_ouro
    from ep_loop.ragged import replay_trace

    torch.set_num_threads(cpu_threads)
    records, _ = load_evaluation_records(DATA, expected_examples=500, suite="math500", max_questions=1)
    problem = records[0]
    problem_id = problem["id"]
    runs = []
    for label, name, model_path, config_path in SETUPS:
        source = EVALUATION / name / "responses.jsonl"
        row = saved_rollout(source, problem_id)
        model_config = load_config(config_path)["model"]
        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        prompt = prompt_ids(tokenizer, row, model_config["enable_thinking"],
                            model_config["repair_template_newlines"])
        runs.append((label, source, row, prompt))

    _, _, before, before_prompt = runs[0]
    _, _, after, after_prompt = runs[1]
    if (before_prompt != after_prompt or before["problem_sha256"] != problem["problem_sha256"]
            or after["problem_sha256"] != problem["problem_sha256"]
            or before["sampling_seed"] != after["sampling_seed"] or before["max_loops"] != after["max_loops"]):
        raise ValueError("Before and after rows do not describe a paired evaluation")
    count = min(max_tokens, before["response_tokens"], after["response_tokens"])
    if count < WINDOW:
        raise ValueError(f"Need at least {WINDOW} shared token positions")
    config = load_config(TRAINING / "resolved_config.json")
    weight = config["distillation"]["teacher_steering_weight"]
    teacher_loops = config["algorithm"]["teacher_max_loops"]
    first = len(before_prompt) - 1

    def predictor_inputs(row):
        return torch.tensor([before_prompt + row["tokens"][:count - 1]])

    def student_entropy(backend, inputs, row):
        levels = torch.tensor(row["actual_execution_depths"][:count])
        states = replay_trace(backend, inputs, row["max_loops"], first, levels).states[-1]
        return entropy(backend, states)

    print(f"Scoring {problem_id}, sample 0, {count} tokens per rollout on CPU", flush=True)
    with torch.inference_mode():
        teacher, _ = load_ouro(ORIGINAL, "cpu", "none", gradient_checkpointing=False)
        teacher.model.eval()
        panels = []
        for label, source, row, _ in runs:
            inputs = predictor_inputs(row)
            trace = teacher.response_trace(inputs, teacher_loops, first)
            dense = trace.states[-1]
            target = torch.add(dense, dense - trace.states[0], alpha=weight)
            panels.append({
                "label": label, "source": str(source.relative_to(ROOT)),
                "response_tokens": row["response_tokens"], "correct": row["correct"],
                "teacher_entropy": entropy(teacher, target),
            })
            if row is before:
                panels[-1]["student_entropy"] = student_entropy(teacher, inputs, row)
            print(f"Scored the frozen teacher on {label}", flush=True)
        del teacher
        student, _ = load_ouro(STEP48, "cpu", "none", gradient_checkpointing=False)
        student.model.eval()
        panels[-1]["student_entropy"] = student_entropy(student, predictor_inputs(after), after)

    return {
        "problem_id": problem_id, "sample": 0, "sampling_seed": before["sampling_seed"],
        "threshold": THRESHOLD, "teacher_loops": teacher_loops, "teacher_weight": weight,
        "scorer": "PyTorch FP32 replay on CPU", "panels": panels,
    }


def smoothed(values):
    return [mean(values[i:i + WINDOW]) for i in range(len(values) - WINDOW + 1)]


def draw(metrics, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "STIXGeneral", "font.size": 11})
    figure, axes = plt.subplots(1, 2, figsize=(10.6, 4.6), sharex=True, sharey=True)
    figure.subplots_adjust(left=0.085, right=0.98, bottom=0.26, top=0.765, wspace=0.07)
    figure.text(0.085, 0.945, "MATH-500 · First problem", fontsize=20, weight="bold", va="top")
    figure.text(0.085, 0.854, rf"{metrics['problem_id']}   •   sample {metrics['sample']}   •   "
                rf"Ragged KV $\tau={metrics['threshold']:.2f}$", color="#425763")
    for axis, panel in zip(axes, metrics["panels"], strict=True):
        teacher = smoothed(panel["teacher_entropy"])
        student = smoothed(panel["student_entropy"])
        offset = WINDOW // 2 + 1
        positions = range(offset, offset + len(teacher))
        gap = mean(abs(t - s) for t, s in zip(teacher, student, strict=True))
        rho = correlation(teacher, student)
        axis.fill_between(positions, teacher, student, color="#EDAC74", alpha=0.65, label="Entropy gap")
        axis.plot(positions, teacher, color="#A03932", linewidth=1.45, label="Extrapolated teacher")
        axis.plot(positions, student, color="#225B87", linewidth=1.45, label="Student")
        axis.set(title=panel["label"], xlabel="Response token position")
        axis.text(0.98, 0.96, rf"$\rho$ = {rho:.3f}" f"\nMAE = {gap:.3f}", transform=axis.transAxes,
                  ha="right", va="top", fontsize=10,
                  bbox=dict(facecolor="white", edgecolor="#C6D0D6", pad=4))
        axis.set_axisbelow(True)
        axis.grid(color="#E8EDF0", linewidth=0.75)
        print(f"{panel['label']} | smoothed Pearson r={rho:.4f}, entropy MAE={gap:.4f} nats")
    axes[0].set(ylabel="Predictive entropy (nats)", xlim=(1, len(metrics["panels"][0]["teacher_entropy"])))
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.083), ncol=3, frameon=False)
    figure.text(0.5, 0.049, f"{WINDOW}-token centered moving average. Each panel uses its own student rollout. "
                rf"Frozen {metrics['teacher_loops']}-loop teacher with extrapolation $w={metrics['teacher_weight']:g}$.",
                ha="center", fontsize=9.5, color="#425763")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=300)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score", action="store_true", help="Compute FP32 replay entropies on CPU")
    parser.add_argument("--max-tokens", type=int, default=500)
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument("--metrics", type=Path, default=EVALUATION / "first_problem_entropy.json")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_suffix(".png"))
    args = parser.parse_args()
    if args.score:
        values = score(args.max_tokens, args.cpu_threads)
        args.metrics.parent.mkdir(parents=True, exist_ok=True)
        args.metrics.write_text(json.dumps(values, indent=2) + "\n")
        print(f"Saved entropy scores to {args.metrics}")
    else:
        draw(json.loads(args.metrics.read_text()), args.output)


if __name__ == "__main__":
    main()
