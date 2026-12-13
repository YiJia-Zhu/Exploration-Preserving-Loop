#!/usr/bin/env python3
"""Generate Figure 2: Overview of RAD-OPD framework (editorial muted style).

Outputs:
  acl-style-files/figures/fig_framework.pdf
  acl-style-files/figures/fig_framework.png
"""

from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_style as ps


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "acl-style-files" / "figures"


def draw_box(ax, x, y, w, h, title="", subtitle="", fc=ps.BG_NEUTRAL, ec=ps.BORDER,
             lw=1.15, radius=0.014, title_color=ps.INK, sub_color=ps.SUBINK,
             title_size=9.2, sub_size=7.8, bold=True, zorder=3, ls="-"):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.004,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder
    )
    ax.add_patch(box)
    if title and subtitle:
        ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold" if bold else "normal",
                color=title_color, zorder=zorder + 1)
        ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center",
                fontsize=sub_size, color=sub_color, zorder=zorder + 1)
    elif title:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold" if bold else "normal",
                color=title_color, zorder=zorder + 1)
    return box


def draw_arrow(ax, x1, y1, x2, y2, color=ps.SLATE, lw=1.35, ls="-",
               rad=0.0, head=10, zorder=5):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=f"-|>,head_length={head*0.5},head_width={head*0.30}",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=zorder
    )
    ax.add_patch(arr)
    return arr


def render():
    ps.apply_style(base_size=9.5, title_size=10.5, label_size=9.5)

    fig, ax = plt.subplots(figsize=(11.6, 3.85))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # ---- Three Stage Container Panels ----
    p1 = FancyBboxPatch((0.012, 0.085), 0.305, 0.845,
                        boxstyle="round,pad=0.006,rounding_size=0.016",
                        facecolor="#FCFDFE", edgecolor=ps.BORDER, linewidth=1.1, zorder=1)
    ax.add_patch(p1)
    ax.text(0.1645, 0.895, "(a) Multi-Threshold On-Policy Rollout",
            ha="center", va="center", fontsize=10.2, fontweight="bold", color=ps.INK, zorder=2)

    p2 = FancyBboxPatch((0.340, 0.085), 0.355, 0.845,
                        boxstyle="round,pad=0.006,rounding_size=0.016",
                        facecolor="#FFFFFF", edgecolor=ps.GREEN, linewidth=1.35, zorder=1)
    ax.add_patch(p2)
    ax.text(0.5175, 0.895, "(b) Differentiable No-Detach Ragged Replay",
            ha="center", va="center", fontsize=10.2, fontweight="bold", color=ps.GREEN, zorder=2)

    p3 = FancyBboxPatch((0.718, 0.085), 0.270, 0.845,
                        boxstyle="round,pad=0.006,rounding_size=0.016",
                        facecolor="#FCFDFE", edgecolor=ps.BORDER, linewidth=1.1, zorder=1)
    ax.add_patch(p3)
    ax.text(0.853, 0.895, "(c) Frozen-Teacher Alignment",
            ha="center", va="center", fontsize=10.2, fontweight="bold", color=ps.INK, zorder=2)

    # ==========================================================
    # PANEL (a): Multi-Threshold On-Policy Rollout
    # ==========================================================
    draw_box(ax, 0.032, 0.72, 0.265, 0.125,
             title="8K Budget-Screened Pool",
             subtitle=r"Problem $x$ (4-loop teacher passes $\geq$2/4)",
             fc=ps.BG_SAND, ec=ps.OCHRE, lw=1.05, title_color=ps.INK, title_size=8.9, sub_size=7.6)

    draw_box(ax, 0.032, 0.48, 0.265, 0.145,
             title=r"Current Student $\pi_\theta$ (vLLM-RLT)",
             subtitle="Ragged KV (LAST_EXITED) · Frozen Exit Gate",
             fc=ps.BG_GREEN, ec=ps.GREEN, lw=1.15, title_color=ps.GREEN, title_size=8.9, sub_size=7.4)

    draw_arrow(ax, 0.1645, 0.72, 0.1645, 0.625, color=ps.SLATE, lw=1.25)

    taus = [r"$\tau=0.10$", r"$\tau=0.20$", r"$\tau=0.30$", r"$\tau=0.40$"]
    chip_w = 0.060
    gap = 0.0085
    start_x = 0.032
    for idx, tlabel in enumerate(taus):
        cx = start_x + idx * (chip_w + gap)
        draw_box(ax, cx, 0.295, chip_w, 0.095,
                 title=tlabel, fc="#F3F6F8", ec=ps.GRAY, lw=0.9,
                 radius=0.009, title_color=ps.INK, title_size=7.7, bold=True)
        draw_arrow(ax, 0.1645, 0.48, cx + chip_w / 2, 0.39, color=ps.SLATE, lw=0.95, head=7.5)

    draw_box(ax, 0.032, 0.11, 0.265, 0.120,
             title=r"Rollout Trajectories $(y_{x,\tau},\,\mathbf{r})$",
             subtitle=r"Tokens + exit depths $r_j$ · Mask repetitive suffix",
             fc=ps.BG_NEUTRAL, ec=ps.SLATE, lw=1.05, title_size=8.6, sub_size=7.4)

    for idx in range(4):
        cx = start_x + idx * (chip_w + gap)
        draw_arrow(ax, cx + chip_w / 2, 0.295, 0.1645, 0.23, color=ps.SLATE, lw=0.9, head=7)

    # ==========================================================
    # PANEL (b): Differentiable No-Detach Ragged Replay Grid
    # ==========================================================
    ax.text(0.5175, 0.84,
            r"Effective KV at loop $d$: $(K^{\mathrm{eff}}_{j,d}, V^{\mathrm{eff}}_{j,d}) = (K_j^{(\min(d, r_j))}, V_j^{(\min(d, r_j))})$",
            ha="center", va="center", fontsize=8.0, color=ps.SUBINK, zorder=3)

    cols = [r"Prompt", r"$y_1$ ($r_1\!=\!1$)", r"$y_2$ ($r_2\!=\!2$)", r"$y_3$ ($r_3\!=\!4$)"]
    exits = [4, 1, 2, 4]
    gx0, gy0 = 0.402, 0.255
    cw, ch = 0.060, 0.112
    gx_gap, gy_gap = 0.014, 0.022

    for d in range(1, 5):
        yc = gy0 + (d - 1) * (ch + gy_gap) + ch / 2
        ax.text(gx0 - 0.014, yc, f"Loop {d}", ha="right", va="center",
                fontsize=7.9, color=ps.TICK, zorder=3)

    for j, clabel in enumerate(cols):
        xc = gx0 + j * (cw + gx_gap) + cw / 2
        ax.text(xc, gy0 - 0.032, clabel, ha="center", va="center",
                fontsize=7.8, color=ps.INK, fontweight="bold" if j > 0 else "normal", zorder=3)

    cell_centers = {}
    for j, rj in enumerate(exits):
        for d in range(1, 5):
            x = gx0 + j * (cw + gx_gap)
            y = gy0 + (d - 1) * (ch + gy_gap)
            cell_centers[(j, d)] = (x + cw / 2, y + ch / 2)
            if d <= rj:
                if j == 0:
                    fc, ec, txt, tcol = "#EDF1F4", ps.GRAY, f"KV$^{{({d})}}$", ps.TICK
                elif d == rj:
                    fc, ec, txt, tcol = "#DCECE6", ps.GREEN, f"Exit\nKV$^{{({d})}}$", ps.GREEN
                else:
                    fc, ec, txt, tcol = "#F3F8F6", "#8FB8A9", f"KV$^{{({d})}}$", ps.SAGE
                box = FancyBboxPatch((x, y), cw, ch,
                                     boxstyle="round,pad=0.002,rounding_size=0.007",
                                     facecolor=fc, edgecolor=ec, linewidth=1.2 if d == rj else 0.85, zorder=3)
                ax.add_patch(box)
                ax.text(x + cw / 2, y + ch / 2, txt, ha="center", va="center",
                        fontsize=6.9, fontweight="bold" if d == rj else "normal",
                        color=tcol, linespacing=1.05, zorder=4)
            else:
                box = FancyBboxPatch((x, y), cw, ch,
                                     boxstyle="round,pad=0.002,rounding_size=0.007",
                                     facecolor=ps.BG_SAND, edgecolor=ps.SAND,
                                     linewidth=1.0, linestyle="--", zorder=2)
                ax.add_patch(box)
                ax.text(x + cw / 2, y + ch / 2, f"Reuse\nKV$^{{({rj})}}$",
                        ha="center", va="center", fontsize=6.6, color="#8D5D28",
                        linespacing=1.05, zorder=3)

    c_y1_1 = cell_centers[(1, 1)]
    c_y1_4 = cell_centers[(1, 4)]
    c_y2_2 = cell_centers[(2, 2)]
    c_y3_4 = cell_centers[(3, 4)]

    # Forward KV reuse arrows (muted ochre)
    draw_arrow(ax, c_y1_1[0] - 0.008, c_y1_1[1] + ch / 2 + 0.003,
               c_y1_4[0] - 0.008, c_y1_4[1] - ch / 2 - 0.003,
               color=ps.OCHRE, lw=1.25, ls="-", rad=0.0, head=8, zorder=6)
    draw_arrow(ax, c_y1_4[0] + cw / 2 + 0.002, c_y1_4[1] + 0.012,
               c_y3_4[0] - cw / 2 - 0.002, c_y3_4[1] + 0.012,
               color=ps.OCHRE, lw=1.25, ls="-", rad=-0.08, head=8, zorder=6)

    # Backward No-Detach gradient flow (muted terracotta red dashed)
    draw_arrow(ax, c_y3_4[0] - cw / 2 - 0.002, c_y3_4[1] - 0.014,
               c_y1_1[0] + cw / 2 + 0.002, c_y1_1[1] + 0.012,
               color=ps.RED, lw=1.6, ls="--", rad=0.18, head=9.5, zorder=7)
    draw_arrow(ax, c_y3_4[0] - cw / 2 - 0.002, c_y3_4[1] - 0.025,
               c_y2_2[0] + cw / 2 + 0.002, c_y2_2[1] + 0.008,
               color=ps.RED, lw=1.4, ls="--", rad=0.14, head=8.5, zorder=7)

    # Legend strip inside Panel (b) bottom
    ax.plot([0.365, 0.392], [0.155, 0.155], color=ps.OCHRE, lw=1.45, ls="-")
    ax.text(0.398, 0.155, "Forward KV Reuse", ha="left", va="center", fontsize=7.5, color="#8D5D28")
    ax.plot([0.525, 0.552], [0.155, 0.155], color=ps.RED, lw=1.55, ls="--")
    ax.text(0.558, 0.155, "No-Detach Grad Flow", ha="left", va="center", fontsize=7.5, color=ps.RED, fontweight="bold")
    ax.text(0.5175, 0.110,
            "Downstream error backpropagates through reused KV to train shallow loops",
            ha="center", va="center", fontsize=7.3, style="italic", color=ps.SUBINK)

    # ==========================================================
    # PANEL (c): Frozen Teacher & Reverse KL
    # ==========================================================
    draw_box(ax, 0.738, 0.66, 0.230, 0.165,
             title="Frozen 4-Loop Teacher",
             subtitle="Dense per-loop KV on same prefix\n" + r"Target $q^{(4)}_{x,\tau,t}=\mathrm{softmax}(z^{(4)}_{T,t})$",
             fc=ps.BG_BLUE, ec=ps.BLUE, lw=1.15, title_color=ps.BLUE, title_size=8.9, sub_size=7.3)

    draw_box(ax, 0.738, 0.37, 0.230, 0.175,
             title="Response-Equalized Reverse KL",
             subtitle=r"$\mathcal{L}(\theta)=\frac{1}{|\mathcal{R}|}\!\sum\frac{1}{L}\!\sum D_{\mathrm{KL}}(p_\theta^{(\hat{r}_t)}\,\|\,q^{(4)}_t)$",
             fc=ps.BG_RED, ec=ps.RED, lw=1.15, title_color=ps.RED, title_size=8.4, sub_size=7.6)

    draw_box(ax, 0.738, 0.11, 0.230, 0.155,
             title=r"Update Shared Backbone $\theta$",
             subtitle="Exit gate stays frozen · Next batch\nuses updated single student weights",
             fc=ps.BG_GREEN, ec=ps.GREEN, lw=1.15, title_color=ps.GREEN, title_size=8.7, sub_size=7.3)

    draw_arrow(ax, 0.853, 0.66, 0.853, 0.545, color=ps.BLUE, lw=1.3)
    draw_arrow(ax, 0.853, 0.37, 0.853, 0.265, color=ps.RED, lw=1.3)

    # ==========================================================
    # INTER-PANEL CONNECTING ARROWS (routed cleanly in gutters)
    # ==========================================================
    draw_arrow(ax, 0.317, 0.17, 0.340, 0.45, color=ps.SLATE, lw=1.45, rad=-0.12)
    draw_arrow(ax, 0.695, 0.46, 0.738, 0.46, color=ps.GREEN, lw=1.45)
    ax.text(0.716, 0.495, r"$p_\theta^{(\hat{r}_t)}$", ha="center", va="bottom",
            fontsize=8.3, color=ps.GREEN, fontweight="bold")

    # Top gutter: same prefix -> Frozen Teacher
    ax.plot([0.297, 0.326, 0.326, 0.853], [0.18, 0.18, 0.962, 0.962], color=ps.BLUE, lw=1.15, ls=":", zorder=6)
    draw_arrow(ax, 0.853, 0.962, 0.853, 0.930, color=ps.BLUE, lw=1.15, ls=":", head=8, zorder=6)
    ax.text(0.588, 0.978, r"Same on-policy student prefix $(x, y_{x,\tau})$ scored by frozen dense 4-loop teacher",
            ha="center", va="center", fontsize=7.6, color=ps.BLUE, style="italic")

    # Bottom gutter: Updated theta -> Student
    ax.plot([0.853, 0.853, 0.1645], [0.085, 0.044, 0.044], color=ps.GREEN, lw=1.25, ls="-.", zorder=6)
    draw_arrow(ax, 0.1645, 0.044, 0.1645, 0.085, color=ps.GREEN, lw=1.25, ls="-.", head=8, zorder=6)
    ax.text(0.518, 0.016, r"Iterative on-policy updates (96 steps) $\longrightarrow$ single student checkpoint sweeps $\tau$ at inference",
            ha="center", va="center", fontsize=7.8, color=ps.GREEN)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "fig_framework.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT_DIR / "fig_framework.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved framework figure to {OUT_DIR / 'fig_framework.pdf'}")


if __name__ == "__main__":
    render()
