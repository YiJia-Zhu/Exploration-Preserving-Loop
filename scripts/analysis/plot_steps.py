"""Plot MATH-500 checkpoint trajectory (replacing the StepResults table)."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from paper_data import PAPER, read
from plot_motivation import save
import paper_style as ps


def render():
    scores = read(PAPER / 'audit.json')['math']
    steps = [0, 96, 128, 160, 192]
    labels = ['0', '96', '128', '160', '192']
    x = np.arange(len(steps))
    sel_idx = 2  # update 128

    def prefix(step):
        return 'base' if step == 0 else f'step{step}'

    def series(mode, field, scale=1.0):
        xs, ys = [], []
        for idx, s in zip(x, steps):
            k = f'{prefix(s)}_{mode}'
            if k in scores:
                xs.append(idx)
                ys.append(scores[k][field] * scale)
        return np.array(xs), np.array(ys)

    ps.apply_style(base_size=11.5, title_size=12.0, label_size=11.8)

    # (a) Pass@1
    fig, ax = plt.subplots(figsize=(3.35, 2.35), layout='constrained')
    ps.style_box_axes(ax, grid_axis='y')
    ax.axvline(sel_idx, color=ps.AMBER, linestyle=':', linewidth=1.25, zorder=1)
    ax.axvspan(sel_idx - 0.18, sel_idx + 0.18, color=ps.AMBER_LIGHT, alpha=0.55, zorder=0)
    for mode, col, mk, ls, lbl in [
        ('dense4', ps.SLATE, '^', '--', 'Fixed-4'),
        ('static2', ps.YELLOW_LINE, 'D', '--', 'Fixed-2'),
        ('tau_0.40', ps.BLUE_DARK, 's', '-', r'Ragged $\tau=0.40$'),
        ('tau_0.10', ps.BLUE_MID, 'o', '-', r'Ragged $\tau=0.10$'),
    ]:
        xs, ys = series(mode, 'correct', 0.2)
        ax.plot(xs, ys, color=col, marker=mk, linestyle=ls,
                linewidth=1.55 if ls == '-' else 1.25,
                markersize=5.0 if ls == '-' else 4.2, label=lbl, zorder=3)
    ax.annotate('79.6', (sel_idx, scores['step128_tau_0.10']['correct'] * 0.2),
                xytext=(-6, 4), textcoords='offset points', ha='right', va='bottom',
                color=ps.BLUE, fontsize=9.0, fontweight='bold')
    ax.annotate('87.0', (sel_idx, scores['step128_tau_0.40']['correct'] * 0.2),
                xytext=(0, 5), textcoords='offset points', ha='center', va='bottom',
                color=ps.BLUE_DARK, fontsize=9.2, fontweight='bold')
    ax.set(xlabel='Training update', ylabel='Pass@1 (%)',
           xlim=(-0.3, 4.35), ylim=(36, 98))
    ax.set_xticks(x, labels)
    ax.set_yticks([40, 55, 70, 85])
    ax.legend(loc='lower right', ncol=2, frameon=True, framealpha=0.95,
              edgecolor=ps.BORDER, fontsize=8.0, handlelength=1.4,
              columnspacing=0.65, handletextpad=0.35, borderpad=0.25)
    save(fig, 'fig_steps_acc')

    # (b) Mean executed decode loops
    fig, ax = plt.subplots(figsize=(3.35, 2.35), layout='constrained')
    ps.style_box_axes(ax, grid_axis='y')
    ax.axvline(sel_idx, color=ps.AMBER, linestyle=':', linewidth=1.25, zorder=1)
    ax.axvspan(sel_idx - 0.18, sel_idx + 0.18, color=ps.AMBER_LIGHT, alpha=0.55, zorder=0)
    ax.axhline(2.0, color=ps.AMBER, linestyle='--', linewidth=1.1, alpha=0.85, zorder=2)
    ax.text(4.25, 2.04, 'Fixed-2', ha='right', va='bottom', color=ps.AMBER, fontsize=8.6)
    for mode, col, mk, lbl, dy in [
        ('tau_0.40', ps.BLUE_DARK, 's', r'Ragged $\tau=0.40$', 7),
        ('tau_0.10', ps.BLUE_MID, 'o', r'Ragged $\tau=0.10$', -13),
    ]:
        xs, ys = series(mode, 'depth', 1.0)
        ax.plot(xs, ys, color=col, marker=mk, linestyle='-', linewidth=1.65,
                markersize=5.2, label=lbl, zorder=4)
        ax.annotate(f'{ys[sel_idx]:.2f}', (sel_idx, ys[sel_idx]),
                    xytext=(0, dy), textcoords='offset points', ha='center',
                    color=col, fontsize=9.2, fontweight='bold')
    ax.set(xlabel='Training update', ylabel='Mean decode loops',
           xlim=(-0.3, 4.35), ylim=(1.85, 3.30))
    ax.set_xticks(x, labels)
    ax.set_yticks([2.0, 2.4, 2.8, 3.2])
    ax.legend(loc='upper left', frameon=True, framealpha=0.95,
              edgecolor=ps.BORDER, fontsize=8.5, handlelength=1.45,
              handletextpad=0.4, borderpad=0.28)
    save(fig, 'fig_steps_depth')

    # (c) Token-loops per answer (k)
    fig, ax = plt.subplots(figsize=(3.35, 2.35), layout='constrained')
    ps.style_box_axes(ax, grid_axis='y')
    ax.axvline(sel_idx, color=ps.AMBER, linestyle=':', linewidth=1.25, zorder=1)
    ax.axvspan(sel_idx - 0.18, sel_idx + 0.18, color=ps.AMBER_LIGHT, alpha=0.55, zorder=0)
    f4_cost = scores['base_dense4']['cost'] / 1000
    f2_cost = scores['base_static2']['cost'] / 1000
    ax.axhline(f4_cost, color=ps.SLATE, linestyle='--', linewidth=1.1, alpha=0.85, zorder=2)
    ax.axhline(f2_cost, color=ps.AMBER, linestyle='--', linewidth=1.1, alpha=0.85, zorder=2)
    ax.text(-0.22, f4_cost + 0.14, 'Orig. Fixed-4', ha='left', va='bottom', color=ps.SLATE, fontsize=8.4)
    ax.text(4.25, f2_cost + 0.14, 'Orig. Fixed-2', ha='right', va='bottom', color=ps.AMBER, fontsize=8.4)
    for mode, col, mk, lbl, dy in [
        ('tau_0.40', ps.BLUE_DARK, 's', r'Ragged $\tau=0.40$', 7),
        ('tau_0.10', ps.BLUE_MID, 'o', r'Ragged $\tau=0.10$', -13),
    ]:
        xs, ys = series(mode, 'cost', 0.001)
        ax.plot(xs, ys, color=col, marker=mk, linestyle='-', linewidth=1.65,
                markersize=5.2, label=lbl, zorder=4)
        ax.annotate(f'{ys[sel_idx]:.2f}k', (sel_idx, ys[sel_idx]),
                    xytext=(0, dy), textcoords='offset points', ha='center',
                    color=col, fontsize=9.2, fontweight='bold')
    ax.set(xlabel='Training update', ylabel='Token-loops / ans (k)',
           xlim=(-0.3, 4.35), ylim=(5.9, 12.4))
    ax.set_xticks(x, labels)
    ax.set_yticks([6, 8, 10, 12])
    ax.legend(loc='upper right', bbox_to_anchor=(0.99, 0.85), frameon=True, framealpha=0.95,
              edgecolor=ps.BORDER, fontsize=8.4, handlelength=1.4,
              handletextpad=0.38, borderpad=0.25)
    save(fig, 'fig_steps_cost')


if __name__ == '__main__':
    render()
