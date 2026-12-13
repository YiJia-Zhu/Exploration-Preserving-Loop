#!/usr/bin/env python3
"""Generate Figure 1: Problem Motivation — Accuracy Cliff & Compute Rebound.

Styled identically to scripts/analysis/depth_performance.py & rollout_entropy.py.
100% REAL MEASURED DATA from ep_loop_runs/.
"""

import json
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_style as ps


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "acl-style-files" / "figures"


def load_bbh_data():
    rlt = list(json.loads((ROOT / "ep_loop_runs/ragged_bbh_rlt_1p4b/summary_core_rejudge.json").read_text())["cases"].values())
    nat = list(json.loads((ROOT / "ep_loop_runs/ragged_bbh_native_1p4b/summary_native_rejudge.json").read_text())["cases"].values())
    taus = [0.10, 0.15, 0.20, 0.25, 0.30]
    rlt_by_t = {round(c["threshold"], 2): c for c in rlt if c["endpoint"] == "ragged"}
    nat_by_t = {round(c["threshold"], 2): c for c in nat if c["endpoint"] == "native"}
    fixed_by_l = {c["loops"]: c for c in rlt if c["endpoint"] == "fixed"}
    return {
        "taus": taus,
        "ragged_p1": [100 * rlt_by_t[t]["p_at_1"] for t in taus],
        "native_p1": [100 * nat_by_t[t]["p_at_1"] for t in taus],
        "dense4_p1": 100 * fixed_by_l[4]["p_at_1"],
        "static2_p1": 100 * fixed_by_l[2]["p_at_1"],
    }


def load_math500_motivation():
    runs = ROOT / "ep_loop_runs/baselines"
    sources = {
        0.10: (runs / "rad_opd_step48_fixed_ouro_step48_tau010_math500_20261208/ouro_tau010/responses.summary.json", None),
        0.15: (runs / "rad_opd_ouro_step48_math500_tau015_20261208/ouro/responses.summary.json", None),
        0.20: (runs / "rad_opd_ouro_math500_baselines_20261207/ragged/responses.summary.json", 0.20),
        0.40: (runs / "rad_opd_ouro_math500_baselines_20261207/ragged/responses.summary.json", 0.40),
    }
    out = {}
    for tau, (p, match_tau) in sources.items():
        for stats in json.loads(p.read_text())["results"].values():
            if match_tau is None or abs(stats.get("exit_threshold", -1) - match_tau) < 1e-6:
                out[tau] = {
                    "pass1": 100 * stats["benchmarks"]["MATH-500"]["pass_at_1"],
                    "tok_loops_k": stats["executed_token_loops"] / 500.0 / 1000.0,
                }
                break
    dense_s = list(json.loads((runs / "rad_opd_ouro_math500_baselines_20261207/dense4/responses.summary.json").read_text())["results"].values())[0]
    static_s = list(json.loads((runs / "rad_opd_ouro_math500_baselines_20261207/static2/responses.summary.json").read_text())["results"].values())[0]
    out["dense4"] = {
        "pass1": 100 * dense_s["benchmarks"]["MATH-500"]["pass_at_1"],
        "tok_loops_k": dense_s["executed_token_loops"] / 500.0 / 1000.0,
    }
    out["static2"] = {
        "pass1": 100 * static_s["benchmarks"]["MATH-500"]["pass_at_1"],
        "tok_loops_k": static_s["executed_token_loops"] / 500.0 / 1000.0,
    }
    return out


def render():
    bbh = load_bbh_data()
    m500 = load_math500_motivation()

    ps.apply_style(base_size=9.8, title_size=11.4, label_size=10.2)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.85))
    fig.subplots_adjust(left=0.068, right=0.930, top=0.87, bottom=0.25, wspace=0.27)

    # ---------------- Panel (a): BBH Accuracy Cliff ----------------
    taus = bbh["taus"]
    # Warm apricot sand shading matching rollout_entropy.png!
    ax1.fill_between(taus, bbh["ragged_p1"], bbh["native_p1"], color=ps.SAND, alpha=0.42, zorder=2)
    ax1.plot(taus, bbh["native_p1"], color=ps.BLUE, marker="o", ms=5.8, lw=1.85,
             markeredgecolor="white", markeredgewidth=0.7, zorder=4)
    ax1.plot(taus, bbh["ragged_p1"], color=ps.RED, marker="o", ms=5.8, lw=1.85,
             markeredgecolor="white", markeredgewidth=0.7, zorder=4)

    ax1.axhline(bbh["dense4_p1"], color=ps.SLATE, ls="--", lw=1.05, alpha=0.85)
    ax1.text(0.304, bbh["dense4_p1"] - 1.2, f"Dense 4-Loop ({bbh['dense4_p1']:.1f}%)",
             ha="right", va="top", fontsize=8.2, color=ps.SUBINK)
    ax1.axhline(bbh["static2_p1"], color=ps.GRAY, ls=":", lw=1.15, alpha=0.95)
    ax1.text(0.093, bbh["static2_p1"] + 0.9, f"Static 2-Loop ({bbh['static2_p1']:.1f}%)",
             ha="left", va="bottom", fontsize=8.2, color=ps.SUBINK)

    y_nat_020 = bbh["native_p1"][2]
    y_rag_020 = bbh["ragged_p1"][2]
    ax1.annotate("", xy=(0.20, y_rag_020 + 1.1), xytext=(0.20, y_nat_020 - 1.1),
                 arrowprops=dict(arrowstyle="<->", color=ps.RED, lw=1.25))
    ax1.text(0.206, (y_nat_020 + y_rag_020) / 2, "−25.0 pp\nKV-reuse gap",
             ha="left", va="center", fontsize=8.6, color=ps.RED)

    ax1.set_title("(a) BBH: Pure KV-reuse cliff (Ouro-1.4B)", pad=8)
    ax1.set_xlabel(r"Exit threshold $\tau$")
    ax1.set_ylabel("Pass@1 (%)")
    ax1.set_xticks(taus)
    ax1.set_xticklabels([f"{t:.2f}" for t in taus])
    ax1.set_xlim(0.085, 0.315)
    ax1.set_ylim(28, 74)
    ps.style_axes(ax1, grid_axis="both")

    # ---------------- Panel (b): MATH-500 Collapse & Compute Rebound ----------------
    labels = [r"$\tau=0.10$", r"$\tau=0.15$", r"$\tau=0.20$", r"$\tau=0.40$", "Static 2", "Dense 4"]
    x = np.arange(len(labels))
    pass1_vals = [m500[0.10]["pass1"], m500[0.15]["pass1"], m500[0.20]["pass1"],
                  m500[0.40]["pass1"], m500["static2"]["pass1"], m500["dense4"]["pass1"]]
    compute_vals = [m500[0.10]["tok_loops_k"], m500[0.15]["tok_loops_k"], m500[0.20]["tok_loops_k"],
                    m500[0.40]["tok_loops_k"], m500["static2"]["tok_loops_k"], m500["dense4"]["tok_loops_k"]]

    bar_colors = [ps.RED, ps.RED, ps.RED, ps.BLUE, ps.SAGE, ps.SLATE]
    bars = ax2.bar(x - 0.16, pass1_vals, width=0.32, color=bar_colors, alpha=0.86,
                   edgecolor="white", linewidth=0.6)
    for bx, bv in zip(bars, pass1_vals):
        ax2.text(bx.get_x() + bx.get_width() / 2, bv + 1.5, f"{bv:.1f}",
                 ha="center", va="bottom", fontsize=7.9, color=ps.INK,
                 bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.85))

    ax2_r = ax2.twinx()
    ax2_r.plot(x[:4] + 0.16, compute_vals[:4], color=ps.INK, marker="o", ms=5.2, lw=1.65,
               markerfacecolor="white", markeredgewidth=1.35, zorder=5)
    ax2_r.scatter(x[4:] + 0.16, compute_vals[4:], color=ps.INK, marker="s", s=34,
                  facecolors="white", edgecolors=ps.INK, linewidths=1.25, zorder=5)
    for xi, cv in zip(x, compute_vals):
        off = 0.50 if xi != 1 else 0.72
        ax2_r.text(xi + 0.16, cv + off, f"{cv:.1f}K", ha="center", va="bottom",
                   fontsize=7.7, color=ps.SUBINK)

    ax2_r.axhline(m500["dense4"]["tok_loops_k"], color=ps.SLATE, ls="--", lw=0.95, alpha=0.6)
    ax2_r.annotate("Compute rebound\n(11.5K > Dense 4)",
                   xy=(2 + 0.16, compute_vals[2] + 0.15), xytext=(0.65, 13.0),
                   arrowprops=dict(arrowstyle="->", color=ps.RED, lw=1.1, connectionstyle="arc3,rad=-0.12"),
                   fontsize=8.2, color=ps.RED, ha="center",
                   bbox=dict(facecolor="white", edgecolor=ps.BORDER, pad=3.2))

    ax2.set_title("(b) MATH-500: Collapse and compute rebound", pad=8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.4)
    ax2.set_ylabel("Pass@1 (%)")
    ax2.set_ylim(0, 106)
    ax2_r.set_ylabel("Mean token-loops / problem (K)", color=ps.INK)
    ax2_r.set_ylim(0, 15.0)
    ps.style_axes(ax2, grid_axis="y")
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["right"].set_color(ps.SPINE)
    ax2_r.spines["right"].set_linewidth(0.9)
    ax2_r.tick_params(direction="out", length=3, color=ps.TICK_MARK, pad=4)

    # Frameless bottom legends matching depth_performance.py & rollout_entropy.py
    handles_a = [
        Line2D([], [], color=ps.BLUE, marker="o", ms=5.5, lw=1.85, markeredgecolor="white", label="Native Ouro KV (full 4-loop KV)"),
        Line2D([], [], color=ps.RED, marker="o", ms=5.5, lw=1.85, markeredgecolor="white", label="Zero-Train Ragged KV"),
        Patch(facecolor=ps.SAND, alpha=0.5, label="KV-reuse accuracy gap"),
        Line2D([], [], color=ps.INK, marker="o", ms=5.2, lw=1.65, markerfacecolor="white", markeredgewidth=1.35, label="Mean token-loops (K)"),
    ]
    fig.legend(handles=handles_a, loc="lower center", bbox_to_anchor=(0.50, 0.03),
               ncol=4, frameon=False, fontsize=8.8, columnspacing=1.5)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "fig_motivation.pdf", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(OUT_DIR / "fig_motivation.png", dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Saved motivation figure to {OUT_DIR / 'fig_motivation.pdf'}")


if __name__ == "__main__":
    render()
