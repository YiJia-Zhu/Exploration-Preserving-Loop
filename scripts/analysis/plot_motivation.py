"""Plot measured depth and accuracy for untrained early exits."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import paper_style as ps
from paper_data import PAPER, ROOT, RUNS, read, require

OUT_DIR = ROOT/'acl-style-files/figures'


def save(fig, name, folder=OUT_DIR):
    folder.mkdir(parents=True,exist_ok=True)
    for extension in ('pdf','png'):
        fig.savefig(folder/f'{name}.{extension}',bbox_inches='tight',dpi=240,pad_inches=.04)
    plt.close(fig)


def render_math(groups):
    ps.apply_style(base_size=12.5, title_size=13.0, label_size=12.8)
    fig, ax = plt.subplots(figsize=(3.05, 2.55), layout='constrained')
    ps.style_box_axes(ax, grid_axis='y')

    fixed_modes = [('static2', 'Fixed-2', (-4, 8)), ('dense4', 'Fixed-4', (-34, -17))]
    fx = [groups['base_' + m]['depth'] for m, _, _ in fixed_modes]
    fy = [groups['base_' + m]['correct'] / 5 for m, _, _ in fixed_modes]
    ax.plot(fx, fy, color=ps.BLUE, linestyle='--', linewidth=1.6, marker='s',
            markersize=5.2, label='Fixed', zorder=3)
    for (m, label, xy), x, y in zip(fixed_modes, fx, fy):
        ax.annotate(label, (x, y), xytext=xy, textcoords='offset points',
                    color=ps.BLUE, fontsize=10.2)

    rag_modes = [('tau_0.10', '0.10', (-8, -13)), ('tau_0.15', '0.15', (-4, 7)),
                 ('tau_0.20', '0.20', (5, -11)), ('tau_0.40', '0.40', (6, -3))]
    rx = [groups['base_' + m]['depth'] for m, _, _ in rag_modes]
    ry = [groups['base_' + m]['correct'] / 5 for m, _, _ in rag_modes]
    ax.plot(rx, ry, color=ps.YELLOW_LINE, linestyle='-', linewidth=1.7, marker='o',
            markersize=5.2, label='Ragged KV', zorder=4)
    for (m, label, xy), x, y in zip(rag_modes, rx, ry):
        ax.annotate(label, (x, y), xytext=xy, textcoords='offset points',
                    color=ps.YELLOW_DARK, fontsize=9.8)

    lo, hi = (groups['base_' + m]['correct'] / 5 for m in ('tau_0.10', 'static2'))
    ax.annotate('', (2.0, hi - 1.5), (2.0, lo + 1.5),
                arrowprops=dict(arrowstyle='<->', color=ps.SLATE, lw=1.1))
    ax.text(2.19, 60.5, f'{hi - lo:.1f}\npp', color=ps.SLATE,
            ha='center', va='center', fontsize=9.8, linespacing=0.95)

    ax.set(xlabel='Mean decode loops', ylabel='Pass@1 (%)',
           xlim=(1.76, 4.24), ylim=(33, 94))
    ax.set_xticks([2.0, 2.5, 3.0, 3.5, 4.0])
    ax.set_yticks([40, 50, 60, 70, 80, 90])
    ax.legend(loc='lower right', frameon=True, framealpha=0.95,
              edgecolor=ps.BORDER, fontsize=9.6, handlelength=1.6,
              borderpad=0.32, labelspacing=0.28)
    save(fig, 'fig_motivation_math')


def render_bbh(bbh):
    ps.apply_style(base_size=12.5, title_size=13.0, label_size=12.8)
    fig, ax = plt.subplots(figsize=(3.05, 2.55), layout='constrained')
    ps.style_box_axes(ax, grid_axis='y')

    for policy, color, marker, ls, label in [
        ('native', ps.BLUE, 's', '--', 'Native Full 4-Loop KV'),
        ('ragged', ps.YELLOW_LINE, 'o', '-', 'Ragged KV'),
    ]:
        group = sorted([r for r in bbh if r['endpoint'] == policy], key=lambda x: x['threshold'])
        x = np.array([r['threshold'] for r in group])
        require(list(x) == [.1, .15, .2, .25, .3], policy)
        y = [100 * r['p_at_1'] for r in group]
        ax.plot(x, y, color=color, linestyle=ls, linewidth=1.65, marker=marker,
                markersize=5.2, label=label, zorder=3 if policy == 'native' else 4)

    gap = 100 * sum((1 if r['endpoint'] == 'native' else -1) * r['p_at_1']
                    for r in bbh if r['threshold'] == .2)
    ax.annotate('', (0.20, 64.4), (0.20, 42.4),
                arrowprops=dict(arrowstyle='<->', color=ps.SLATE, lw=1.1))
    ax.text(0.193, 53.5, f'{gap:.1f} pp', ha='right', va='center',
            color=ps.SLATE, fontsize=10.0)

    ax.set(xlabel=r'Exit threshold $\tau$', ylabel='Pass@1 (%)',
           xlim=(0.08, 0.32), ylim=(35, 86))
    ax.set_xticks([0.10, 0.15, 0.20, 0.25, 0.30])
    ax.set_xticklabels(['0.10', '0.15', '0.20', '0.25', '0.30'])
    ax.set_yticks([40, 50, 60, 70, 80])
    ax.legend(loc='upper left', ncol=1, frameon=True, framealpha=0.95,
              edgecolor=ps.BORDER, fontsize=9.2, handlelength=1.5,
              handletextpad=0.45, borderpad=0.3, labelspacing=0.25)
    save(fig, 'fig_motivation_bbh')


def render():
    # Once the extended sweep exists, never overwrite the paper with the earlier subset.
    from plot_frontier import WORK, render as render_sweep
    if (WORK / 'summary.json').is_file():
        return render_sweep(OUT_DIR)
    groups = read(PAPER/'audit.json')['math']
    bbh = []
    for path in ('ragged_bbh_rlt_1p4b/summary_core_rejudge.json',
                 'ragged_bbh_native_1p4b/summary_native_rejudge.json'):
        bbh.extend(read(RUNS/path)['cases'].values())
    require(all(r['questions']==135 and r['completions']==540 for r in bbh), 'BBH coverage')
    render_math(groups)
    render_bbh(bbh)


if __name__ == '__main__':
    render()
