#!/usr/bin/env python3
"""Generate Appendix Figure 5: Real Training Dynamics of RAD-OPD (Steps 1-96).

Styled identically to scripts/analysis/training_metrics.py & depth_performance.py.
100% REAL MEASURED DATA from metrics.jsonl.
"""

import json
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_style as ps


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "acl-style-files" / "figures"


def moving_avg(arr, k=7):
    arr = np.asarray(arr, dtype=float)
    out = np.empty_like(arr)
    for i in range(len(arr)):
        lo = max(0, i - k + 1)
        out[i] = arr[lo:i + 1].mean()
    return out


def render():
    mpath = ROOT / "ep_loop_runs/baselines/rad_opd_w0_short8k_rollout8k_step96_20261210/RAD-OPD/metrics.jsonl"
    rows = [json.loads(line) for line in mpath.read_text().splitlines() if line.strip()]
    steps = np.array([r["update"] for r in rows])
    loss = np.array([r["mean_response_loss"] for r in rows])
    gnorm = np.array([r["gradient_norm"] for r in rows])
    depth = np.array([r["mean_rollout_decode_depth"] for r in rows])
    trunc = np.array([r["truncated_responses"] for r in rows])
    rep = np.array([r["repetition_stopped_responses"] for r in rows])

    ps.apply_style(base_size=9.5, title_size=11.0, label_size=9.8)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.6))
    fig.subplots_adjust(left=0.072, right=0.925, top=0.86, bottom=0.22, wspace=0.33)

    # Panel (a): Reverse KL Loss (RED, matching training_metrics.py!) & Gradient Norm (BLUE)
    ax1.plot(steps, loss, color=ps.RED, alpha=0.30, lw=1.0)
    ax1.plot(steps, moving_avg(loss, 7), color=ps.RED, lw=2.0, label="Reverse KL (7-step MA)")
    ax1.set_title("(a) Reverse KL loss and gradient norm", pad=8)
    ax1.set_xlabel("Optimizer step")
    ax1.set_ylabel("Reverse KL (nats / token)", color=ps.RED)
    ax1.set_xlim(1, 96)
    ax1.set_ylim(0, 0.122)
    ps.style_axes(ax1, grid_axis="y")

    ax1_r = ax1.twinx()
    ax1_r.plot(steps, gnorm, color=ps.BLUE, alpha=0.22, lw=0.9)
    ax1_r.plot(steps, moving_avg(gnorm, 7), color=ps.BLUE, lw=1.65, ls="--", label="Grad norm (7-step MA)")
    ax1_r.set_ylabel("Global gradient norm", color=ps.BLUE)
    ax1_r.set_ylim(0, 4.4)
    ax1_r.spines["top"].set_visible(False)
    ax1_r.spines["right"].set_color(ps.SPINE)
    ax1_r.spines["right"].set_linewidth(0.9)
    ax1_r.tick_params(direction="out", length=3, color=ps.TICK_MARK, pad=4)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", frameon=False, fontsize=8.2)

    # Panel (b): Rollout Decode Depth (GREEN, matching training_metrics.py!) & Degenerate Rollouts
    ax2.plot(steps, depth, color=ps.GREEN, alpha=0.28, lw=1.0)
    ax2.plot(steps, moving_avg(depth, 7), color=ps.GREEN, lw=2.0, label="Mean rollout decode depth")
    ax2.set_title("(b) Rollout decode depth and degenerate stops", pad=8)
    ax2.set_xlabel("Optimizer step")
    ax2.set_ylabel("Mean actual decode depth", color=ps.GREEN)
    ax2.set_xlim(1, 96)
    ax2.set_ylim(2.05, 2.95)
    ps.style_axes(ax2, grid_axis="y")

    ax2_r = ax2.twinx()
    ax2_r.plot(steps, moving_avg(rep, 9), color=ps.RED, lw=1.7, ls="-.", label="Repetition stops / 16 (MA)")
    ax2_r.plot(steps, moving_avg(trunc, 9), color=ps.GRAY, lw=1.55, ls=":", label="8K truncations / 16 (MA)")
    ax2_r.set_ylabel("Rollouts per batch (out of 16)", color=ps.SUBINK)
    ax2_r.set_ylim(0, 8.8)
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["right"].set_color(ps.SPINE)
    ax2_r.spines["right"].set_linewidth(0.9)
    ax2_r.tick_params(direction="out", length=3, color=ps.TICK_MARK, pad=4)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", frameon=False, fontsize=8.0)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "fig_training_dynamics.pdf", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(OUT_DIR / "fig_training_dynamics.png", dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Saved training dynamics figure to {OUT_DIR / 'fig_training_dynamics.pdf'}")


if __name__ == "__main__":
    render()
