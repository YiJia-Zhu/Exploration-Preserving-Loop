#!/usr/bin/env python3
"""Plot per-update RAD-OPD training metrics from a completed run.

Run with Matplotlib installed, or use
uv run --no-project --with matplotlib scripts/analysis/training_metrics.py
"""

import argparse
import json
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUN = ROOT / "ep_loop_runs/baselines/rad_opd_ab_four_tau_clip10_step48_20261206/RAD-OPD"
RED = "#A03932"
BLUE = "#225B87"
GREEN = "#4E7869"
GRAY = "#8B9BA4"


def render(rows, config, output):
    plt.rcParams.update({
        "font.family": "STIXGeneral",
        "font.size": 10,
        "text.color": "#172833",
        "axes.labelcolor": "#172833",
        "axes.titlesize": 13,
        "xtick.color": "#334550",
        "ytick.color": "#334550",
    })
    figure, axes = plt.subplots(2, 3, figsize=(11.5, 6.5), sharex=True)
    figure.subplots_adjust(left=0.075, right=0.982, top=0.785, bottom=0.13, wspace=0.34, hspace=0.4)
    figure.text(0.075, 0.945, "RAD-OPD training", fontsize=22, weight="bold", va="top")
    steps = [row["update"] for row in rows]
    rollout = config["rollout"]
    optimization = config["optimization"]
    weight = config["distillation"]["teacher_steering_weight"]
    thresholds = ", ".join(f"{value:.2f}" for value in config["algorithm"]["rad_tau"]["per_rollout"])
    figure.text(0.075, 0.857,
                f"{steps[-1]} updates   •   {rollout['prompts_per_batch']} problems × "
                f"{rollout['responses_per_prompt']} rollouts per update   •   "
                rf"Training $\tau$ = ({thresholds})   •   Teacher $w$ = {weight:g}" "\n"
                f"AdamW   •   LR {optimization['learning_rate']:g}   •   "
                f"Gradient clip {optimization['gradient_clip_norm']:g}   •   "
                f"{rollout['max_new_tokens']:,} rollout token cap",
                fontsize=9.5, color="#425763", linespacing=1.4, va="center")

    loss, grad, time, depth, length, stops = axes.flat
    for axis, title, label in (
        (loss, "Training loss", "Reverse KL (nats / token)"),
        (grad, "Gradient norm", "L2 norm before clipping"),
        (time, "Update time", "Minutes before checkpoint save"),
        (depth, "Rollout decode depth", "Mean actual decode depth"),
        (length, "Rollout length", "Mean new tokens / response"),
        (stops, "Rollout stops", "Share of responses"),
    ):
        axis.set(title=title, ylabel=label, xlim=(steps[0] - 1, steps[-1] + 1))
        axis.grid(axis="y", color="#E8EDF0", linewidth=0.75)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["left", "bottom"]].set_color("#26343D")
        axis.tick_params(direction="out", length=3, color="#647580", pad=4)

    losses = [row["mean_response_loss"] for row in rows]
    window = 8
    loss.plot(steps, losses, color=RED, alpha=0.38, linewidth=1.15, label="Per update")
    loss.plot(steps[window - 1:], [mean(losses[i - window:i]) for i in range(window, len(rows) + 1)],
              color=RED, linewidth=2, label=f"{window}-update trailing mean")
    loss.legend(loc="upper right", frameon=False, fontsize=8.5)

    grad.plot(steps, [row["gradient_norm"] for row in rows], color=BLUE, linewidth=1.5)
    time.plot(steps, [row["seconds"] / 60 for row in rows], color=BLUE, linewidth=1.5)
    depth.plot(steps, [row["mean_rollout_decode_depth"] for row in rows], color=GREEN, linewidth=1.5)
    length.plot(steps, [row["response_tokens"] / row["responses"] for row in rows],
                color=GREEN, linewidth=1.5)
    for field, label, color in (
        ("truncated_responses", "Token cap", GREEN),
        ("repetition_stopped_responses", "Repetition", GRAY),
    ):
        stops.plot(steps, [row[field] / row["responses"] for row in rows],
                   color=color, linewidth=1.5, label=label)
    stops.set_ylim(bottom=0)
    stops.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    stops.legend(loc="upper right", frameon=False, fontsize=8.5)

    figure.supxlabel("Optimizer step", y=0.045, fontsize=11)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=300)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_suffix(".png"))
    args = parser.parse_args()
    source = args.run_dir / "metrics.jsonl"
    rows = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
    config = json.loads((args.run_dir / "resolved_config.json").read_text())
    updates = config["optimization"]["updates"]
    if updates < 1 or [row["update"] for row in rows] != list(range(1, updates + 1)):
        raise ValueError(f"Expected one record per update from 1 through {updates} in {source}")
    render(rows, config, args.output)
    print(f"Plotted training metrics for {len(rows)} updates to {args.output}")


if __name__ == "__main__":
    main()
