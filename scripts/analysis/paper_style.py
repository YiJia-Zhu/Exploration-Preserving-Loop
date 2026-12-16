"""Unified plotting style matched to fig_framework_kv.pdf and ACL/EMNLP ref_paper layouts."""

import matplotlib.pyplot as plt

# Framework-matched Blue & Yellow palette (Blue = good / RAD-OPD / full depth; Yellow = original / baseline)
BLUE_DARK = "#245075"    # Deep steel-navy (strong RAD-OPD / Loop 4 / crisp bar edges)
BLUE = "#457EAC"         # Crisp steel blue (primary good / RAD-OPD / Fixed / Native Full 4-Loop KV)
BLUE_MID = "#669BC2"     # Medium sky-steel (secondary blue series / Loop 3)
BLUE_LIGHT = "#C3DDF0"   # Soft ice-blue fill (Loop 2 / matches framework executed cells)
NAVY = BLUE_DARK

YELLOW = "#F2CA52"       # Clean warm academic yellow (Original bar fill / Loop 1 shallow exit)
YELLOW_LINE = "#D99B16"  # Rich golden-yellow (high-contrast line & marker for Original / comparison)
YELLOW_DARK = "#A37008"  # Deep gold-ochre (crisp edge & text annotations for yellow bars)
YELLOW_LIGHT = "#FDF4D7" # Pale cream-yellow highlight wash

# Semantic aliases kept for compatibility across scripts
TEAL = BLUE_MID
TEAL_LIGHT = BLUE_LIGHT
RED = YELLOW_LINE
RED_LIGHT = YELLOW_LIGHT
AMBER = YELLOW_LINE
AMBER_BAR = YELLOW
AMBER_DARK = YELLOW_DARK
AMBER_LIGHT = YELLOW_LIGHT

# Neutral chrome aliases
GREEN = BLUE
SAGE = BLUE_MID
SAND = YELLOW
OCHRE = YELLOW_LINE
SLATE = "#627482"
GRAY = "#95A4AF"
PLUM = "#7A5B7A"

# Typography & structural chrome (crisp boxed style matching ref_paper figures)
INK = "#16242E"
SUBINK = "#435562"
TICK = "#2D3E4A"
SPINE = "#2A3842"
TICK_MARK = "#4A5A66"
GRID = "#E6ECEF"
BORDER = "#B8C5CE"

# Subtle paper washes
BG_NEUTRAL = "#F6F9FB"
BG_GREEN = "#EBF5F6"
BG_BLUE = "#EEF4F8"
BG_SAND = "#FBF3E4"
BG_RED = "#FAF0F1"


def apply_style(base_size=10.5, title_size=11.5, label_size=11.0):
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
        "legend.frameon": True,
        "legend.framealpha": 0.94,
        "legend.edgecolor": BORDER,
        "legend.facecolor": "white",
    })


def style_box_axes(ax, *, grid_axis="y"):
    """Full-box axes matching ref_paper (EMNLP/ACL 2026) figure formatting."""
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linestyle="--", linewidth=0.65)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color(SPINE)
        ax.spines[side].set_linewidth(0.85)
    ax.tick_params(direction="out", length=2.8, width=0.8, color=SPINE, pad=2.5)


def style_axes(ax, *, grid_axis="both"):
    style_box_axes(ax, grid_axis=grid_axis)
