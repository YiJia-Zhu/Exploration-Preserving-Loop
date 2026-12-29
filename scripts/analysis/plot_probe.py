"""Plot five-curve fixed-prefix KV perturbation probe (Figure 4a),
matching fig_analysis_loop1.pdf typography, box axes, and canvas size."""

from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import paper_style as ps

ROOT = Path(__file__).resolve().parents[2]
PROBE_JSON = ROOT / "ep_loop_runs" / "ablate_20261228" / "probe.json"
FIG_DIR = ROOT / "acl-style-files" / "figures"

# Color & marker palette harmonized with fig_analysis_loop1.pdf and fig_main_pareto.pdf
SERIES_SPEC = [
    ("step0",             "Original",      ps.YELLOW_LINE, "--", "o", 4.6, 1.65, 4),
    ("step0_refresh_l1",  "Original + L1", "#8C7D6B",      ":",  "s", 4.0, 1.35, 3),
    ("step128",           "RAD-OPD",       ps.BLUE,        "-",  "^", 4.9, 1.60, 5),
    ("step0_refresh_l0",  "Original + L0", "#2A8C7D",      "-.", "D", 3.9, 1.35, 5),
    ("step128_refresh_l0","RAD-OPD-L0",    "#B82236",      "-",  "*", 6.8, 1.80, 6),
]


def main():
    data = json.loads(PROBE_JSON.read_text())
    bins = data["bins"]
    x = np.arange(len(bins))

    ps.apply_style(base_size=12.5, title_size=13.0, label_size=12.8)
    fig, ax = plt.subplots(figsize=(3.05, 2.55), layout="constrained")
    ps.style_box_axes(ax, grid_axis="y")

    for key, label, color, ls, marker, ms, lw, zo in SERIES_SPEC:
        y = [b["mean_ci95"][key][0] for b in bins]
        ax.plot(
            x, y,
            color=color, linestyle=ls, linewidth=lw,
            marker=marker, markersize=ms,
            markeredgewidth=0.5, markeredgecolor="white" if key == "step128_refresh_l0" else color,
            label=label, zorder=zo,
        )

    ax.set_xticks(x, ["0–0.5k", "0.5–1k", "1–1.5k", "1.5–2k"], fontsize=9.8)
    ax.set(
        xlabel="Decode position",
        ylabel="Mean KL (nats)",
        xlim=(-0.22, 3.22),
        ylim=(0.0, 0.285),
    )
    ax.set_yticks([0.00, 0.10, 0.20])

    # Place compact 2-column legend in the empty middle band (0.065–0.155 nats)
    ax.legend(
        loc="center",
        bbox_to_anchor=(0.50, 0.435),
        ncol=2,
        frameon=True,
        framealpha=0.94,
        edgecolor=ps.BORDER,
        fontsize=7.6,
        handlelength=1.45,
        handletextpad=0.32,
        columnspacing=0.60,
        borderpad=0.25,
        labelspacing=0.22,
    )

    for ext in ("pdf", "png"):
        out = FIG_DIR / f"fig_analysis_probe.{ext}"
        fig.savefig(out, dpi=300 if ext == "png" else None)
    plt.close(fig)
    print("Saved", FIG_DIR / "fig_analysis_probe.pdf")


if __name__ == "__main__":
    main()
