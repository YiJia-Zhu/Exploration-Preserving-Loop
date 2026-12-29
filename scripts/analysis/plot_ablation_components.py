"""Plot component-decomposition Pareto trade-off on MATH-500 (Update 128),
ablating distillation (w/o OPD), Layer-0 refresh (w/o L0), and train-time
refresh (w/o Train L0) against Full (RAD-OPD-L0) across executed decode loops
and generation cost."""

from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import numpy as np

import paper_style as ps

ROOT = Path(__file__).resolve().parents[2]
PARETO_JSON = ROOT / "acl-style-files" / "figures" / "main_pareto_data.json"
METRICS_JSON = ROOT / "ep_loop_runs" / "ablate_20261228" / "metrics.json"
HIGH_JSON = ROOT / "ep_loop_runs" / "ablate_20261228" / "high.json"
FIG_DIR = ROOT / "acl-style-files" / "figures"

COL_WO_OPD = "#2A8C7D"       # Teal (matches fig_analysis_probe.pdf)
COL_WO_L0 = ps.BLUE          # #457EAC (matches fig_main_pareto & fig_analysis_probe)
COL_WO_TRAIN_L0 = "#6F5596"  # Muted academic plum/violet
COL_FULL = "#B82236"         # Academic crimson (matches RAD-OPD-L0 everywhere)
COL_REF = "#7A8892"          # Neutral slate for Fixed-2/3 reference


def pt_from_metrics(d, key, label):
    r = d[key]
    return {
        "label": label,
        "acc": 100.0 * r["pass_at_1"],
        "depth": float(r["avg_loop"]),
        "cost_k": float(r["cost"]) / 1000.0,
    }


def main():
    pareto = json.loads(PARETO_JSON.read_text())
    metrics = json.loads(METRICS_JSON.read_text())
    high = json.loads(HIGH_JSON.read_text())

    fixed_ref = [p for p in pareto["original_fixed"] if p["key"] in ("of2", "of3")]

    orig_l0_pts = [
        pt_from_metrics(metrics, "原始 + L0 τ=0.1", ".10"),
        pt_from_metrics(metrics, "原始 + L0 τ=0.254", ".254"),
        pt_from_metrics(metrics, "原始 + L0 τ=0.4", ".40"),
    ]
    rad_pts = [p for p in pareto["rad_opd"]
               if p["key"] in ("r_0.0001", "r_0.001", "r_0.005", "r10", "r40")]
    infer_l0_pts = [
        pt_from_metrics(metrics, "旧 128 + L0 τ=0.1", ".10"),
        pt_from_metrics(metrics, "旧 128 + L0 τ=0.254", ".254"),
        pt_from_metrics(high, "四阈值 128 仅推理开启刷新 τ=0.40", ".40"),
    ]
    full_l0_pts = list(pareto["rad_opd_refresh"])
    full_l0_pts.sort(key=lambda p: p["depth"])

    ps.apply_style(base_size=9.4, title_size=10.0, label_size=9.8)
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.30), sharey=True)
    fig.subplots_adjust(left=0.075, right=0.988, bottom=0.20, top=0.83, wspace=0.07)

    series = [
        ("w/o OPD", orig_l0_pts, COL_WO_OPD, "-.", "D", 4.1, 1.25, 0.90, 4),
        ("w/o L0", rad_pts, COL_WO_L0, "-", "^", 4.3, 1.15, 0.85, 3),
        ("w/o Train L0", infer_l0_pts, COL_WO_TRAIN_L0, ":", "s", 4.1, 1.25, 0.90, 4),
        ("Full (Ours)", full_l0_pts, COL_FULL, "-", "*", 7.2, 1.65, 1.00, 6),
    ]

    # Hand-tuned micro-offsets (dx_pt, dy_pt, ha, va) to prevent any overlap
    off_depth = {
        ("w/o OPD", ".10"): (-5, 3, "right", "bottom"),
        ("w/o OPD", ".254"): (-4, 5, "right", "bottom"),
        ("w/o OPD", ".40"): (0, 6, "center", "bottom"),
        ("w/o L0", "$10^{-4}$"): (4, -4, "left", "top"),
        ("w/o L0", "$10^{-3}$"): (4, -5, "left", "top"),
        ("w/o L0", ".005"): (4, -5, "left", "top"),
        ("w/o L0", ".10"): (3, -6, "left", "top"),
        ("w/o L0", ".40"): (-3, 5, "right", "bottom"),
        ("w/o Train L0", ".10"): (3, 5, "left", "bottom"),
        ("w/o Train L0", ".254"): (4, -5, "left", "top"),
        ("w/o Train L0", ".40"): (0, 0, "center", "center"),  # coincides with w/o L0 .40
        ("Full (Ours)", ".10"): (-3, 5, "center", "bottom"),
        ("Full (Ours)", ".25"): (-4, 4, "right", "bottom"),
        ("Full (Ours)", ".254"): (-2, 6, "center", "bottom"),
        ("Full (Ours)", ".26"): (2, -9, "left", "top"),
        ("Full (Ours)", ".40"): (-2, 6, "center", "bottom"),
        ("Full (Ours)", ".50"): (-1, 6, "center", "bottom"),
        ("Full (Ours)", ".60"): (0, 6, "center", "bottom"),
    }

    off_cost = {
        ("w/o OPD", ".10"): (5, -4, "left", "top"),
        ("w/o OPD", ".254"): (4, -5, "left", "top"),
        ("w/o OPD", ".40"): (-2, 6, "center", "bottom"),
        ("w/o L0", "$10^{-4}$"): (4, -4, "left", "top"),
        ("w/o L0", "$10^{-3}$"): (4, -5, "left", "top"),
        ("w/o L0", ".005"): (4, -5, "left", "top"),
        ("w/o L0", ".10"): (4, -5, "left", "top"),
        ("w/o L0", ".40"): (-3, 5, "right", "bottom"),
        ("w/o Train L0", ".10"): (-1, 6, "center", "bottom"),
        ("w/o Train L0", ".254"): (-2, -6, "right", "top"),
        ("w/o Train L0", ".40"): (0, 0, "center", "center"),  # coincides with w/o L0 .40
        ("Full (Ours)", ".10"): (-2, 5, "center", "bottom"),
        ("Full (Ours)", ".25"): (-5, 0, "right", "center"),
        ("Full (Ours)", ".254"): (-2, 6, "center", "bottom"),
        ("Full (Ours)", ".26"): (-4, 5, "right", "bottom"),
        ("Full (Ours)", ".40"): (-2, 6, "right", "bottom"),
        ("Full (Ours)", ".50"): (-1, 6, "center", "bottom"),
        ("Full (Ours)", ".60"): (0, 6, "center", "bottom"),
    }

    for panel_idx, (ax, xkey, xlabel, xlim, xticks, offsets) in enumerate([
        (axes[0], "depth", "(a) Mean executed decode loops", (1.36, 3.24), [1.5, 2.0, 2.5, 3.0], off_depth),
        (axes[1], "cost_k", "(b) Generation cost (K token-loops)", (5.00, 8.80), [5, 6, 7, 8], off_cost),
    ]):
        ps.style_box_axes(ax, grid_axis="both")
        ax.grid(color="#ECEFF2", linestyle="--", linewidth=0.55)

        # Reference Fixed-2 / Fixed-3 dashed line + markers
        rx = [p[xkey] for p in fixed_ref]
        ry = [p["acc"] for p in fixed_ref]
        ax.plot(rx, ry, color=COL_REF, linestyle="--", linewidth=0.85, alpha=0.65, zorder=2)
        ax.scatter(rx, ry, marker="s", s=22, color=COL_REF, edgecolors="white",
                   linewidths=0.5, alpha=0.85, zorder=3)
        for p in fixed_ref:
            ax.annotate(p["label"], (p[xkey], p["acc"]), xytext=(3, -5),
                        textcoords="offset points", fontsize=6.4, color=COL_REF,
                        ha="left", va="top")

        for name, pts, color, ls, marker, ms, lw, alpha, zo in series:
            xs = [p[xkey] for p in pts]
            ys = [p["acc"] for p in pts]
            ax.plot(xs, ys, color=color, linestyle=ls, linewidth=lw, alpha=alpha, zorder=zo)
            ax.plot(
                xs, ys, linestyle="none",
                marker=marker, markersize=ms, color=color,
                markeredgecolor="white" if name.startswith("Full") else color,
                markeredgewidth=0.45 if name.startswith("Full") else 0.3,
                alpha=alpha, zorder=zo + 0.2,
            )
            for p in pts:
                dx, dy, ha, va = offsets.get((name, p["label"]), (3, 3, "left", "bottom"))
                if dx == 0 and dy == 0:
                    continue
                is_ours = name.startswith("Full")
                fs = 6.3 if is_ours else 5.8
                ax.annotate(
                    p["label"], (p[xkey], p["acc"]),
                    xytext=(dx, dy), textcoords="offset points",
                    fontsize=fs, fontweight="normal", color=color,
                    alpha=0.95 if is_ours else 0.82,
                    ha=ha, va=va, zorder=zo + 1,
                )

        # Compact "Better" arrow in top-left corner
        ax.annotate(
            "", xy=(0.03, 0.93), xytext=(0.12, 0.93),
            xycoords="axes fraction",
            arrowprops=dict(arrowstyle="->", color="#7F8E99", lw=0.75),
        )
        ax.text(0.13, 0.93, "Better", transform=ax.transAxes,
                fontsize=6.5, style="italic", color="#687883", va="center", ha="left")

        ax.set_xlim(xlim)
        ax.set_ylim(61.0, 91.5)
        ax.set_xticks(xticks)
        ax.set_yticks([65, 70, 75, 80, 85, 90])
        ax.set_xlabel(xlabel, labelpad=3.5)

    axes[0].set_ylabel("MATH-500 Pass@1 (%)", labelpad=3.5)

    handles = [
        mlines.Line2D([], [], color=COL_REF, ls="--", marker="s", ms=4.2, lw=0.85, label="Fixed-2/3 (Ref.)"),
        mlines.Line2D([], [], color=COL_WO_OPD, ls="-.", marker="D", ms=4.2, lw=1.25, label="w/o OPD"),
        mlines.Line2D([], [], color=COL_WO_L0, ls="-", marker="^", ms=4.5, lw=1.15, label="w/o L0"),
        mlines.Line2D([], [], color=COL_WO_TRAIN_L0, ls=":", marker="s", ms=4.2, lw=1.25, label="w/o Train L0"),
        mlines.Line2D([], [], color=COL_FULL, ls="-", marker="*", ms=7.2, lw=1.65, label="Full (Ours)"),
    ]
    leg = fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.53, 0.99),
        ncol=5, frameon=False, fontsize=7.8,
        columnspacing=1.05, handlelength=1.7, handletextpad=0.38,
    )
    for txt in leg.get_texts():
        if txt.get_text().startswith("Full"):
            txt.set_fontweight("semibold")
            txt.set_color(COL_FULL)

    for ext in ("pdf", "png"):
        out = FIG_DIR / f"fig_ablation_components.{ext}"
        fig.savefig(out, dpi=300 if ext == "png" else None)
    plt.close(fig)
    print("Saved", FIG_DIR / "fig_ablation_components.pdf")


if __name__ == "__main__":
    main()
