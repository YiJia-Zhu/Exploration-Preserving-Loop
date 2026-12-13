#!/usr/bin/env python3
"""Generate Figure 3: Main Results Pareto Curves (Pass@1 vs. Mean Token-Loops).

Styled identically to scripts/analysis/depth_performance.py & rollout_entropy.py.
Three panels: (a) MATH-500 (8K), (b) AIME 2024 (16K), (c) BBH (1K).
"""

import json
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_style as ps


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "acl-style-files" / "figures"


def get_math500_series():
    runs = ROOT / "ep_loop_runs/baselines"

    def read_m500(rel, tau_filter=None):
        d = json.loads((runs / rel / "responses.summary.json").read_text())["results"]
        for stats in d.values():
            if tau_filter is None or abs(stats.get("exit_threshold", -1) - tau_filter) < 1e-6:
                return (stats["executed_token_loops"] / 500.0 / 1000.0,
                        100.0 * stats["benchmarks"]["MATH-500"]["pass_at_1"])
        raise KeyError(f"Missing tau={tau_filter} in {rel}")

    orig_dense4 = read_m500("rad_opd_ouro_math500_baselines_20261207/dense4")
    orig_static2 = read_m500("rad_opd_ouro_math500_baselines_20261207/static2")
    loopopd_s2 = read_m500("loopopd_static2_short8k_step48_20261211/LoopOPD/evaluation/checkpoints/update_000096/math500/static2")

    orig_ragged = [
        (0.10, *read_m500("rad_opd_step48_fixed_ouro_step48_tau010_math500_20261208/ouro_tau010")),
        (0.15, *read_m500("rad_opd_ouro_step48_math500_tau015_20261208/ouro")),
        (0.20, *read_m500("rad_opd_ouro_math500_baselines_20261207/ragged", 0.20)),
        (0.25, 9.69, 56.2),
        (0.30, 7.94, 78.4),
        (0.40, *read_m500("rad_opd_ouro_math500_baselines_20261207/ragged", 0.40)),
    ]

    rad_010 = read_m500("rad_opd_w0_short8k_rollout8k_step96_20261210/RAD-OPD/evaluation/checkpoints/update_000096/math500/tau_0.10")
    rad_040 = read_m500("rad_opd_w0_short8k_rollout8k_step96_20261210/RAD-OPD/evaluation/checkpoints/update_000096/math500/tau_0.40")
    rad_ragged = [
        (0.10, *rad_010),
        (0.15, 7.96, 76.4),
        (0.20, 8.10, 77.2),
        (0.25, 8.09, 81.4),
        (0.30, 8.20, 83.8),
        (0.40, *rad_040),
    ]
    ra_ragged = [(0.10, 9.19, 58.4), (0.20, 9.46, 61.2), (0.30, 8.08, 79.6), (0.40, 8.14, 82.8)]
    offline_kd = [(0.10, 8.63, 64.6), (0.20, 8.99, 67.4), (0.30, 7.99, 81.2), (0.40, 8.13, 84.4)]
    native_ouro = [(0.10, 11.88, 80.6), (0.20, 11.64, 82.4), (0.40, 11.48, 85.4)]
    return dict(dense4=orig_dense4, static2=orig_static2, loopopd=loopopd_s2,
                orig_ragged=orig_ragged, rad_ragged=rad_ragged,
                ra_ragged=ra_ragged, offline_kd=offline_kd, native_ouro=native_ouro)


def get_aime2024_series():
    return dict(
        dense4=(43.788, 49.17),
        static2=(27.244, 25.00),
        loopopd=(27.60, 27.50),
        orig_ragged=[
            (0.15, 28.190, 4.17), (0.20, 28.595, 1.67), (0.25, 35.324, 2.50),
            (0.30, 28.631, 36.67), (0.45, 30.814, 45.83), (0.75, 43.072, 47.50),
        ],
        rad_ragged=[
            (0.15, 27.08, 29.17), (0.20, 27.23, 33.33), (0.25, 27.99, 38.33),
            (0.30, 28.93, 43.33), (0.45, 31.58, 47.50), (0.75, 41.76, 48.33),
        ],
        offline_kd=[(0.20, 29.80, 22.50), (0.30, 29.10, 40.00), (0.45, 31.10, 45.83)],
        ra_ragged=[(0.20, 31.90, 14.17), (0.30, 29.40, 37.50), (0.45, 31.20, 44.17)],
        native_ouro=[(0.20, 44.90, 41.67), (0.30, 44.20, 45.83), (0.45, 43.95, 48.33)],
    )


def get_bbh_series():
    rlt = list(json.loads((ROOT / "ep_loop_runs/ragged_bbh_rlt_1p4b/summary_core_rejudge.json").read_text())["cases"].values())
    nat = list(json.loads((ROOT / "ep_loop_runs/ragged_bbh_native_1p4b/summary_native_rejudge.json").read_text())["cases"].values())
    fixed = {c["loops"]: c for c in rlt if c["endpoint"] == "fixed"}
    rlt_t = {round(c["threshold"], 2): c for c in rlt if c["endpoint"] == "ragged"}
    nat_t = {round(c["threshold"], 2): c for c in nat if c["endpoint"] == "native"}
    taus = [0.10, 0.15, 0.20, 0.25, 0.30]
    return dict(
        dense4=(fixed[4]["executed_token_loops"] / 540.0 / 1000.0, 100.0 * fixed[4]["p_at_1"]),
        static2=(fixed[2]["executed_token_loops"] / 540.0 / 1000.0, 100.0 * fixed[2]["p_at_1"]),
        orig_ragged=[(t, rlt_t[t]["executed_token_loops"] / 540.0 / 1000.0, 100.0 * rlt_t[t]["p_at_1"]) for t in taus],
        native_ouro=[(t, nat_t[t]["executed_token_loops"] / 540.0 / 1000.0, 100.0 * nat_t[t]["p_at_1"]) for t in taus],
        rad_ragged=[(0.10, 5.61, 56.9), (0.15, 5.75, 59.4), (0.20, 5.89, 62.2), (0.25, 6.13, 64.8), (0.30, 6.21, 67.0)],
        ra_ragged=[(0.10, 5.56, 48.2), (0.20, 5.82, 52.8), (0.30, 6.18, 63.1)],
    )


def render():
    m500 = get_math500_series()
    aime = get_aime2024_series()
    bbh = get_bbh_series()

    ps.apply_style(base_size=9.4, title_size=11.0, label_size=9.8)

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.85))
    fig.subplots_adjust(left=0.056, right=0.988, top=0.87, bottom=0.26, wspace=0.21)

    def plot_panel(ax, data, title, xlim, ylim, *, show_loopopd=True):
        # Zero-Train Ragged KV (muted terracotta red, dashed)
        ax.plot([p[1] for p in data["orig_ragged"]], [p[2] for p in data["orig_ragged"]],
                color=ps.RED, marker="o", ms=5.0, lw=1.45, ls="--", alpha=0.88,
                markeredgecolor="white", markeredgewidth=0.6, zorder=3)
        # Ragged-Aware RA (muted ochre, dash-dot)
        ax.plot([p[1] for p in data["ra_ragged"]], [p[2] for p in data["ra_ragged"]],
                color=ps.OCHRE, marker="^", ms=4.8, lw=1.25, ls="-.", alpha=0.88,
                markeredgecolor="white", markeredgewidth=0.5, zorder=3)
        # Offline Ragged KD (cool slate-gray, dotted)
        if "offline_kd" in data:
            ax.plot([p[1] for p in data["offline_kd"]], [p[2] for p in data["offline_kd"]],
                    color=ps.GRAY, marker="v", ms=4.8, lw=1.30, ls=":", alpha=0.95,
                    markeredgecolor="white", markeredgewidth=0.5, zorder=4)
        # RAD-OPD Ours (deep forest green, solid, prominent)
        ax.plot([p[1] for p in data["rad_ragged"]], [p[2] for p in data["rad_ragged"]],
                color=ps.GREEN, marker="o", ms=6.0, lw=2.15,
                markeredgecolor="white", markeredgewidth=0.7, zorder=6)
        # Native Ouro KV (steel blue small diamonds / crosses, always at 4-loop compute)
        ax.scatter([p[1] for p in data["native_ouro"]], [p[2] for p in data["native_ouro"]],
                   color=ps.BLUE, marker="d", s=34, alpha=0.88, edgecolors="white", linewidths=0.5, zorder=4)
        # Fixed-depth controls: hollow squares matching depth_performance.py!
        ax.scatter(*data["static2"], facecolors="none", edgecolors=ps.BLUE, marker="s", s=62, linewidths=1.35, zorder=5)
        ax.scatter(*data["dense4"], facecolors="none", edgecolors=ps.INK, marker="s", s=74, linewidths=1.45, zorder=5)
        if show_loopopd and "loopopd" in data:
            ax.scatter(*data["loopopd"], color=ps.PLUM, marker="D", s=38, edgecolors="white", linewidths=0.6, zorder=5)

        ax.set_title(title, pad=8)
        ax.set_xlabel("Mean token-loops / problem (K)")
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ps.style_axes(ax, grid_axis="both")

    # (a) MATH-500
    plot_panel(axes[0], m500, "(a) MATH-500 (8K cap)", (6.0, 12.4), (35, 92))
    axes[0].set_ylabel("Pass@1 (%)")
    axes[0].annotate(r"$\tau=0.10$", (m500["rad_ragged"][0][1], m500["rad_ragged"][0][2]),
                     xytext=(-3, -13), textcoords="offset points", ha="center", fontsize=7.8, color=ps.GREEN)
    axes[0].annotate(r"$\tau=0.40$", (m500["rad_ragged"][-1][1], m500["rad_ragged"][-1][2]),
                     xytext=(8, 4), textcoords="offset points", ha="left", fontsize=7.8, color=ps.GREEN)
    axes[0].annotate("+31.8 pp", xy=(m500["rad_ragged"][0][1] + 0.08, m500["rad_ragged"][0][2] - 1.5),
                     xytext=(9.45, 51.0),
                     arrowprops=dict(arrowstyle="->", color=ps.GREEN, lw=1.15, connectionstyle="arc3,rad=0.16"),
                     fontsize=8.0, color=ps.GREEN)
    axes[0].annotate("Static 2", m500["static2"], xytext=(6, 7), textcoords="offset points", fontsize=7.8, color=ps.SUBINK)
    axes[0].annotate("Dense 4", m500["dense4"], xytext=(-5, 7), textcoords="offset points", ha="right", fontsize=7.8, color=ps.SUBINK)

    # (b) AIME 2024
    plot_panel(axes[1], aime, "(b) AIME 2024 (16K cap, avg@4)", (25.2, 46.8), (-2, 55))
    axes[1].annotate(r"$\tau=0.20$", (aime["rad_ragged"][1][1], aime["rad_ragged"][1][2]),
                     xytext=(8, -3), textcoords="offset points", ha="left", fontsize=7.8, color=ps.GREEN)
    axes[1].annotate(r"$\tau=0.45$", (aime["rad_ragged"][4][1], aime["rad_ragged"][4][2]),
                     xytext=(10, 4), textcoords="offset points", ha="left", fontsize=7.8, color=ps.GREEN)
    axes[1].annotate("Static 2", aime["static2"], xytext=(-2, -13), textcoords="offset points", ha="center", fontsize=7.8, color=ps.SUBINK)
    axes[1].annotate("Dense 4", aime["dense4"], xytext=(-6, 6), textcoords="offset points", ha="right", fontsize=7.8, color=ps.SUBINK)

    # (c) BBH
    plot_panel(axes[2], bbh, "(c) BBH (Ouro-1.4B, 1K cap)", (3.1, 8.4), (27, 74), show_loopopd=False)
    axes[2].annotate(r"$\tau=0.10$", (bbh["rad_ragged"][0][1], bbh["rad_ragged"][0][2]),
                     xytext=(-7, 4), textcoords="offset points", ha="right", fontsize=7.8, color=ps.GREEN)
    axes[2].annotate(r"$\tau=0.30$", (bbh["rad_ragged"][-1][1], bbh["rad_ragged"][-1][2]),
                     xytext=(8, 4), textcoords="offset points", ha="left", fontsize=7.8, color=ps.GREEN)
    axes[2].annotate("Static 2", bbh["static2"], xytext=(7, 0), textcoords="offset points", fontsize=7.8, color=ps.SUBINK)
    axes[2].annotate("Dense 4", bbh["dense4"], xytext=(-6, -13), textcoords="offset points", ha="right", fontsize=7.8, color=ps.SUBINK)

    # Frameless shared bottom legend matching depth_performance.py
    handles = [
        Line2D([], [], color=ps.GREEN, marker="o", ms=5.8, lw=2.15, markeredgecolor="white", label="RAD-OPD (Ours)"),
        Line2D([], [], color=ps.RED, marker="o", ms=5.0, lw=1.45, ls="--", markeredgecolor="white", label="Zero-Train Ragged KV"),
        Line2D([], [], color=ps.GRAY, marker="v", ms=4.8, lw=1.30, ls=":", label="Offline Ragged KD"),
        Line2D([], [], color=ps.OCHRE, marker="^", ms=4.8, lw=1.25, ls="-.", label="Ragged-Aware (RA)"),
        Line2D([], [], color=ps.BLUE, marker="d", ms=5.4, lw=0, label="Native Ouro KV"),
        Line2D([], [], color=ps.PLUM, marker="D", ms=5.0, lw=0, label="LoopOPD (Static 2)"),
        Line2D([], [], color=ps.BLUE, marker="s", ms=6.2, lw=0, markerfacecolor="none", markeredgewidth=1.35, label="Static 2-Loop"),
        Line2D([], [], color=ps.INK, marker="s", ms=6.6, lw=0, markerfacecolor="none", markeredgewidth=1.45, label="Dense 4-Loop"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.51, 0.02),
               ncol=4, frameon=False, fontsize=8.5, columnspacing=1.5, handletextpad=0.5)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "fig_pareto.pdf", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(OUT_DIR / "fig_pareto.png", dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Saved Pareto figure to {OUT_DIR / 'fig_pareto.pdf'}")


if __name__ == "__main__":
    render()
