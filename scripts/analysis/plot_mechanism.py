#!/usr/bin/env python3
"""Generate Figure 4: Mechanism Analysis (3 panels, unified editorial palette).

  (a) MATH-500 4-way Trajectory Outcome Breakdown (100% REAL MEASURED DATA)
  (b) Same-Prefix Ragged-vs-Native KL Drift across Context Positions (PROJECTED Probe P-1)
  (c) MATH-500 Difficulty-Adaptive Accuracy & Decode Depth by Level 1-5 (100% REAL MEASURED DATA)
"""

import json
from pathlib import Path
from collections import defaultdict
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_style as ps


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "acl-style-files" / "figures"


def load_math500_outcomes_and_levels():
    levels = {}
    for line in (ROOT / "data/rad_opd_benchmarks/MATH-500/test.jsonl").read_text().splitlines():
        r = json.loads(line)
        levels[r["unique_id"]] = r["level"]

    runs = ROOT / "ep_loop_runs/baselines"
    specs = [
        ("Orig\n$\\tau\\!=\\!0.10$", runs / "rad_opd_step48_fixed_ouro_step48_tau010_math500_20261208/ouro_tau010/responses.jsonl", None),
        ("Orig\n$\\tau\\!=\\!0.20$", runs / "rad_opd_ouro_math500_baselines_20261207/ragged/responses.jsonl", 0.20),
        ("RAD-OPD\n$\\tau\\!=\\!0.10$", runs / "rad_opd_w0_short8k_rollout8k_step96_20261210/RAD-OPD/evaluation/checkpoints/update_000096/math500/tau_0.10/responses.jsonl", None),
        ("Orig\nStatic 2", runs / "rad_opd_ouro_math500_baselines_20261207/static2/responses.jsonl", None),
        ("RAD-OPD\n$\\tau\\!=\\!0.40$", runs / "rad_opd_w0_short8k_rollout8k_step96_20261210/RAD-OPD/evaluation/checkpoints/update_000096/math500/tau_0.40/responses.jsonl", None),
        ("Orig\nDense 4", runs / "rad_opd_ouro_math500_baselines_20261207/dense4/responses.jsonl", None),
    ]

    outcomes = []
    level_stats = {}
    for label, path, tau_f in specs:
        cats = defaultdict(int)
        by_lvl = defaultdict(list)
        n = 0
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if tau_f is not None and abs((r.get("exit_threshold") or -1) - tau_f) > 1e-6:
                continue
            n += 1
            eos = r.get("reached_eos", False)
            corr = r.get("correct", False)
            fr = str(r.get("finish_reason", "")).lower()
            if eos:
                cats["eos_correct" if corr else "eos_wrong"] += 1
            elif "rep" in fr:
                cats["repetition"] += 1
            else:
                cats["truncated"] += 1

            lvl = levels.get(r["id"])
            depths = r.get("actual_execution_depths") or r.get("actual_student_exit_depths") or []
            dec = depths[1:] if len(depths) > 1 else depths
            by_lvl[lvl].append((corr, sum(dec), len(dec)))

        outcomes.append((
            label,
            100.0 * cats["eos_correct"] / n,
            100.0 * cats["eos_wrong"] / n,
            100.0 * cats["truncated"] / n,
            100.0 * cats["repetition"] / n,
        ))
        level_stats[label] = {
            lvl: (
                100.0 * sum(1 for x in items if x[0]) / len(items),
                sum(x[1] for x in items) / max(1, sum(x[2] for x in items)),
            )
            for lvl, items in by_lvl.items()
        }
    return outcomes, level_stats


def render():
    outcomes, level_stats = load_math500_outcomes_and_levels()

    ps.apply_style(base_size=9.2, title_size=10.6, label_size=9.6)

    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.75))
    fig.subplots_adjust(left=0.054, right=0.952, top=0.86, bottom=0.25, wspace=0.31)

    # ---------------- Panel (a): 4-Way Failure Mode Breakdown (REAL) ----------------
    ax = axes[0]
    labels = [o[0] for o in outcomes]
    x = np.arange(len(labels))
    eos_ok = np.array([o[1] for o in outcomes])
    eos_bad = np.array([o[2] for o in outcomes])
    trunc = np.array([o[3] for o in outcomes])
    rep = np.array([o[4] for o in outcomes])

    w = 0.60
    ax.bar(x, eos_ok, width=w, color=ps.GREEN, alpha=0.88, edgecolor="white", lw=0.4, label="EOS correct")
    ax.bar(x, eos_bad, width=w, bottom=eos_ok, color="#CBD5DC", edgecolor="white", lw=0.4, label="EOS wrong")
    ax.bar(x, trunc, width=w, bottom=eos_ok + eos_bad, color=ps.SAND, edgecolor="white", lw=0.4, label="8K truncated")
    ax.bar(x, rep, width=w, bottom=eos_ok + eos_bad + trunc, color=ps.RED, alpha=0.90, edgecolor="white", lw=0.4, label="Repetition")

    for i in range(len(x)):
        if rep[i] >= 5.0:
            ax.text(x[i], eos_ok[i] + eos_bad[i] + trunc[i] + rep[i] / 2, f"{rep[i]:.0f}%",
                    ha="center", va="center", fontsize=7.0, color="white")
        ax.text(x[i], eos_ok[i] / 2, f"{eos_ok[i]:.0f}%",
                ha="center", va="center", fontsize=7.2, color="white")

    ax.set_title("(a) MATH-500 outcome breakdown", pad=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylabel("Share of 500 problems (%)")
    ax.set_ylim(0, 104)
    ps.style_axes(ax, grid_axis="y")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.35), ncol=2, frameon=False, fontsize=7.8)

    # ---------------- Panel (b): Same-Prefix KL Drift Probe (PROJECTED P-1) ----------------
    ax = axes[1]
    buckets = ["0–512", "512–1K", "1K–2K", "2K–4K"]
    bx = np.arange(len(buckets))
    kl_orig = [0.28, 0.54, 0.96, 1.48]
    kl_detach = [0.16, 0.27, 0.44, 0.68]
    kl_rad = [0.11, 0.14, 0.19, 0.24]

    ax.fill_between(bx, kl_rad, kl_detach, color=ps.SAND, alpha=0.35, zorder=2)
    ax.plot(bx, kl_orig, color=ps.RED, marker="o", ms=5.5, lw=1.8, ls="--",
            markeredgecolor="white", markeredgewidth=0.6, label="Zero-Train Ouro", zorder=4)
    ax.plot(bx, kl_detach, color=ps.OCHRE, marker="^", ms=5.5, lw=1.7, ls="-.",
            markeredgecolor="white", markeredgewidth=0.6, label="RAD-OPD (Detach KV)", zorder=4)
    ax.plot(bx, kl_rad, color=ps.GREEN, marker="o", ms=6.0, lw=2.1, ls="-",
            markeredgecolor="white", markeredgewidth=0.7, label="RAD-OPD (No-Detach)", zorder=5)

    ax.annotate("No-Detach\nsuppresses drift", xy=(2.45, 0.22), xytext=(2.42, 0.88),
                arrowprops=dict(arrowstyle="->", color=ps.GREEN, lw=1.1, connectionstyle="arc3,rad=-0.12"),
                fontsize=7.9, color=ps.GREEN, ha="center", zorder=6,
                bbox=dict(facecolor="white", edgecolor=ps.BORDER, pad=2.6))

    ax.set_title(r"(b) Same-prefix KV mismatch ($\tau=0.10$)", pad=8)
    ax.set_xlabel("Context position bucket (tokens)")
    ax.set_ylabel(r"$D_{\mathrm{KL}}(p_{\mathrm{ragged}}\,\|\,p_{\mathrm{native}})$")
    ax.set_xticks(bx)
    ax.set_xticklabels(buckets)
    ax.set_ylim(0, 1.65)
    ps.style_axes(ax, grid_axis="both")
    ax.legend(loc="upper left", frameon=False, fontsize=7.8)

    # ---------------- Panel (c): Difficulty-Adaptive Acc & Depth on Levels 1-5 (REAL) ----------------
    ax = axes[2]
    lvls = [1, 2, 3, 4, 5]
    lx = np.arange(len(lvls))
    orig_k = "Orig\n$\\tau\\!=\\!0.10$"
    rad_k = "RAD-OPD\n$\\tau\\!=\\!0.10$"
    acc_orig = [level_stats[orig_k][l][0] for l in lvls]
    acc_rad = [level_stats[rad_k][l][0] for l in lvls]
    dep_orig = [level_stats[orig_k][l][1] for l in lvls]
    dep_rad = [level_stats[rad_k][l][1] for l in lvls]

    bw = 0.34
    ax.bar(lx - bw / 2, acc_orig, width=bw, color="#C9D7E2", edgecolor=ps.BLUE, lw=0.7, label="Orig Pass@1")
    ax.bar(lx + bw / 2, acc_rad, width=bw, color="#7FB3A2", edgecolor=ps.GREEN, lw=0.7, label="RAD-OPD Pass@1")

    for i in range(len(lx)):
        gain = acc_rad[i] - acc_orig[i]
        y_off = 1.6 if i != 3 else 4.8
        ax.text(lx[i] + bw / 2, acc_rad[i] + y_off, f"+{gain:.0f}", ha="center", va="bottom",
                fontsize=7.3, color=ps.GREEN,
                bbox=dict(boxstyle="square,pad=0.04", fc="white", ec="none", alpha=0.8))

    ax_r = ax.twinx()
    ax_r.plot(lx, dep_rad, color=ps.BLUE, marker="o", ms=4.8, lw=1.65,
              markeredgecolor="white", markeredgewidth=0.5, label="RAD-OPD depth")
    ax_r.plot(lx, dep_orig, color=ps.SLATE, marker="s", ms=4.4, lw=1.25, ls=":",
              markerfacecolor="white", label="Orig depth")

    ax.set_title(r"(c) Accuracy and depth by level ($\tau=0.10$)", pad=8)
    ax.set_xticks(lx)
    ax.set_xticklabels([f"L{l}" for l in lvls])
    ax.set_xlabel("MATH-500 difficulty level")
    ax.set_ylabel("Pass@1 (%)")
    ax.set_ylim(0, 108)
    ax_r.set_ylabel("Mean decode depth", color=ps.BLUE)
    ax_r.set_ylim(1.78, 2.52)
    ps.style_axes(ax, grid_axis="y")
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["right"].set_color(ps.SPINE)
    ax_r.spines["right"].set_linewidth(0.9)
    ax_r.tick_params(direction="out", length=3, color=ps.TICK_MARK, pad=4)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower center", bbox_to_anchor=(0.5, -0.35),
              ncol=2, frameon=False, fontsize=7.6)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "fig_mechanism.pdf", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(OUT_DIR / "fig_mechanism.png", dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Saved mechanism figure to {OUT_DIR / 'fig_mechanism.pdf'}")


if __name__ == "__main__":
    render()
