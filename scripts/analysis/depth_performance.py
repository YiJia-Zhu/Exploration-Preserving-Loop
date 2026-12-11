#!/usr/bin/env python3
"""Plot the measured MATH-500 depth and compute trade-offs.

Run with Matplotlib installed, or use
uv run --no-project --with matplotlib scripts/analysis/depth_performance.py
"""

import argparse
import json
from pathlib import Path
from typing import NamedTuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[2]
BASELINE = "rad_opd_ouro_math500_baselines_20261207"
STEP48_MATH500 = "rad_opd_ab_four_tau_clip10_math500_step32_step48_20261206/step48"
STEP48_W0_MATH500 = "rad_opd_w0_4k_step48_math500_188_20261209/results"
TAU015 = "rad_opd_ouro_step48_math500_tau015_20261208"
TAU010 = "rad_opd_step48_fixed_ouro_step48_tau010_math500_20261208"
STEP48_W025_LABEL = "RAD-OPD Step 48 (w=0.25)"
STEP48_W0_LABEL = "RAD-OPD Step 48 (w=0, 4K train)"

SERIES = {
    "Original Ouro": (
        "#225B87",
        (f"{BASELINE}/ragged", f"{BASELINE}/static2", f"{BASELINE}/dense4",
         f"{TAU010}/ouro_tau010", f"{TAU015}/ouro"),
    ),
    STEP48_W025_LABEL: (
        "#A03932",
        (STEP48_MATH500, f"{TAU010}/step48_tau010", f"{TAU015}/step48",
         f"{TAU010}/step48_static2", f"{TAU010}/step48_dense4"),
    ),
    STEP48_W0_LABEL: (
        "#18745C",
        tuple(f"{STEP48_W0_MATH500}/{mode}" for mode in
              ("ragged_tau_0.10", "ragged_tau_0.40", "static2", "dense4")),
    ),
}

# Annotation offsets in points, with the measured marker positions unchanged.
DEPTH_OFFSETS = {
    "Original Ouro": {0.10: (0, 8), 0.15: (0, -13), 0.20: (0, -13), 0.40: (0, 8)},
    STEP48_W025_LABEL: {0.10: (-22, -3), 0.15: (0, 12), 0.20: (-1, 9), 0.40: (15, 7)},
    STEP48_W0_LABEL: {0.10: (0, -12), 0.40: (0, 9)},
}
COMPUTE_OFFSETS = {
    "Original Ouro": {0.40: (-15, -11)},
    STEP48_W025_LABEL: {0.10: (-5, -13), 0.40: (-9, -10)},
    STEP48_W0_LABEL: {0.10: (13, -12), 0.40: (17, 11)},
}
FIXED_MARKER_SIZES = {"Original Ouro": 9, STEP48_W025_LABEL: 5.5, STEP48_W0_LABEL: 12}


class Point(NamedTuple):
    threshold: float | None
    depth: float
    token_loops: float
    pass_at_1: float


def load_series(runs_dir):
    all_series = {}
    dataset_hashes = set()
    for label, (_, directories) in SERIES.items():
        points = []
        seen = set()
        for directory in directories:
            source = runs_dir / directory / "responses.summary.json"
            report = json.loads(source.read_text())
            settings = report["settings"]
            if settings["max_new_tokens"] != 8192 or settings["samples_per_problem"] != 1:
                raise ValueError(f"Expected one 8K completion per problem in {source}")
            dataset_hashes.add(report["data"]["sha256"])
            for stats in report["results"].values():
                scores = stats["benchmarks"]["MATH-500"]
                if scores["problems"] != 500 or scores["completions"] != 500:
                    raise ValueError(f"Expected all 500 MATH-500 problems in {source}")
                threshold = stats.get("exit_threshold")
                depth = stats["mean_decode_depth"] if "mean_decode_depth" in stats else stats["mean_actual_depth"]
                key = (threshold, depth if threshold is None else None)
                if key in seen:
                    raise ValueError(f"Duplicate evaluation point for {label} in {source}")
                seen.add(key)
                points.append(Point(threshold, depth, stats["executed_token_loops"] / 500,
                                    100 * scores["pass_at_1"]))
        all_series[label] = points
    if len(dataset_hashes) != 1:
        raise ValueError("Expected a common MATH-500 dataset across all summaries")
    return all_series


def plot_panel(axis, all_series, *, by_compute):
    def x(point):
        return point.token_loops / 1000 if by_compute else point.depth

    offsets = COMPUTE_OFFSETS if by_compute else DEPTH_OFFSETS
    for label, points in all_series.items():
        color = SERIES[label][0]
        ragged = sorted((point for point in points if point.threshold is not None),
                        key=lambda point: point.depth)
        fixed = sorted(point for point in points if point.threshold is None)
        axis.plot([x(point) for point in ragged], [point.pass_at_1 for point in ragged],
                  color=color, linewidth=1.85, linestyle="none" if by_compute else "-",
                  marker="o", markersize=6, markeredgewidth=0.7,
                  markeredgecolor="white", zorder=4)
        if fixed:
            axis.plot([x(point) for point in fixed], [point.pass_at_1 for point in fixed],
                      color=color, alpha=0.85, linewidth=1.05,
                      linestyle="none" if by_compute else "--", marker="s",
                      markersize=FIXED_MARKER_SIZES[label],
                      markerfacecolor="none", markeredgewidth=1.15, zorder=3)
        for point in ragged:
            axis.annotate(f"{point.threshold:.2f}", (x(point), point.pass_at_1),
                          xytext=offsets[label].get(point.threshold, (0, 8)),
                          textcoords="offset points", color=color, ha="center",
                          va="center", fontsize=8.5)

    # The original and trained fixed-depth points lie close to each other.
    fixed = [point for point in all_series["Original Ouro"] if point.threshold is None]
    for point in fixed:
        static_two = point.depth == 2
        name = "Static 2-Loop" if static_two else "Dense 4-Loop"
        if static_two:
            offset = (10, -10 if by_compute else 13)
        else:
            offset = (-23, 14) if by_compute else (-8, 11)
        axis.annotate(name, (x(point), point.pass_at_1),
                      xytext=offset, textcoords="offset points", ha="left" if static_two else "right",
                      va="center", color="#3F4F59", fontsize=8.5)
    axis.grid(color="#E8EDF0", linewidth=0.75)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#26343D")
    axis.tick_params(direction="out", length=3, color="#647580", pad=4)
    if by_compute:
        axis.set(title="Total computation", xlabel="Mean token-loops per problem (thousands)",
                 xlim=(6.15, 11.95), xticks=(6.5, 7.5, 8.5, 9.5, 10.5, 11.5))
    else:
        axis.set(title="Decode depth", xlabel="Mean actual decode depth", xlim=(1.87, 4.13),
                 xticks=(2, 2.5, 3, 3.5, 4))


def render(all_series, output):
    plt.rcParams.update({
        "font.family": "STIXGeneral",
        "text.color": "#172833",
        "axes.labelcolor": "#172833",
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "xtick.color": "#334550",
        "ytick.color": "#334550",
        "font.size": 10,
    })
    figure, axes = plt.subplots(1, 2, figsize=(10.4, 4.6), sharey=True)
    figure.subplots_adjust(left=0.081, right=0.978, top=0.79, bottom=0.26, wspace=0.13)
    figure.text(0.081, 0.945, "MATH-500", fontsize=22, weight="bold", va="top")
    figure.text(0.081, 0.866,
                "Ouro-1.4B-Thinking   •   500 problems   •   8K evaluation cap   •   one sample per problem",
                fontsize=9.5, color="#425763")

    plot_panel(axes[0], all_series, by_compute=False)
    plot_panel(axes[1], all_series, by_compute=True)
    axes[0].set(ylabel="Pass@1 (%)", ylim=(35, 92), yticks=(40, 50, 60, 70, 80, 90))

    handles = [Line2D([], [], color=color, linewidth=2, label=label)
               for label, (color, _) in SERIES.items()]
    handles += [
        Line2D([], [], color="#596974", marker="o", label="Ragged KV"),
        Line2D([], [], color="#596974", linestyle="--", marker="s",
               markerfacecolor="white", label="Fixed-depth KV"),
    ]
    figure.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.09),
                  ncol=len(handles), frameon=False, fontsize=9.5)
    figure.text(0.5, 0.057, r"Point labels give the exit threshold $\tau$. "
                "Token-loops include prefill and decode. "
                "Ragged KV uses FP32 vLLM-RLT. Fixed depth uses BF16 official vLLM.",
                ha="center", fontsize=8.5, color="#485C69")

    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=300)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "ep_loop_runs" / "baselines")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_suffix(".png"))
    args = parser.parse_args()
    series = load_series(args.runs_dir)
    render(series, args.output)
    print(f"Plotted {sum(map(len, series.values()))} measured points to {args.output}")


if __name__ == "__main__":
    main()
