"""Unified editorial plotting style for all RAD-OPD paper figures.

Directly matches the muted, journal-grade visual language of
scripts/analysis/depth_performance.py and scripts/analysis/rollout_entropy.py.
"""

import matplotlib.pyplot as plt

# Core editorial palette (exact hexes from depth_performance.py / rollout_entropy.py / training_metrics.py)
BLUE = "#225B87"       # Steel blue (Base / Native / Teacher)
RED = "#A03932"        # Muted terracotta crimson (Zero-train collapse / Loss / Backward grad)
GREEN = "#18745C"      # Deep forest emerald (RAD-OPD Ours)
SAGE = "#4E7869"       # Soft sage green (Secondary green / EOS / auxiliary)
SAND = "#EDAC74"       # Warm apricot sand (Shaded gap / subtle warm fill)
OCHRE = "#B87A3D"      # Muted ochre/bronze (Static 2 / Detach / RA)
SLATE = "#596974"      # Neutral slate (Fixed baselines / secondary series)
GRAY = "#8B9BA4"       # Light cool gray (Muted baselines / truncation)
PLUM = "#6A4C7A"       # Muted plum (Offline KD / LoopOPD accent)

# Typography & structural chrome
INK = "#172833"        # Primary text / labels
SUBINK = "#425763"     # Subtitles / secondary annotations
TICK = "#334550"       # Axis tick labels
SPINE = "#26343D"      # Axis spines
TICK_MARK = "#647580"  # Tick marks
GRID = "#E8EDF0"       # Subtle gridlines
BORDER = "#C6D0D6"     # Subtle box border

# Subtle paper washes for schematic diagrams
BG_NEUTRAL = "#F8FAFB"
BG_GREEN = "#EEF5F2"
BG_BLUE = "#EFF4F8"
BG_SAND = "#FBF3EB"
BG_RED = "#F9F0EF"


def apply_style(base_size=10.0, title_size=11.8, label_size=10.5):
    plt.rcParams.update({
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": base_size,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.titlesize": title_size,
        "axes.labelsize": label_size,
        "xtick.color": TICK,
        "ytick.color": TICK,
        "xtick.labelsize": base_size - 0.8,
        "ytick.labelsize": base_size - 0.8,
    })


def style_axes(ax, *, grid_axis="both"):
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.75)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE)
    ax.spines["bottom"].set_color(SPINE)
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)
    ax.tick_params(direction="out", length=3, color=TICK_MARK, pad=4)
