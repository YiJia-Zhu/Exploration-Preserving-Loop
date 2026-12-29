"""Plot the merged two-panel MATH-500 accuracy-compute trade-off figure (Figure 3).

Combines the full Original Ouro sweep (tau in [0.05, 0.90]), LoopOPD (Fixed-2/4 and Ragged),
RAD-OPD (7 thresholds from tau=1e-5 to 0.40), and refined RAD-OPD-L0 operating points on both
decode-loop and generation-cost axes with thin, clean lines and compact micro-labels.

Usage:
    python scripts/analysis/plot_main_pareto.py
    python scripts/analysis/plot_main_pareto.py --refresh-json path/to/refresh_math.json
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

import paper_style as ps

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / 'acl-style-files/figures'
DATA_PATH = OUT_DIR / 'main_pareto_data.json'


def load_points(data_path=DATA_PATH, refresh_json=None):
    data = json.loads(Path(data_path).read_text())
    if refresh_json is not None:
        refresh_pts = []
        for entry in json.loads(Path(refresh_json).read_text()):
            refresh_pts.append({
                'key': entry.get('key', f"ref_{entry['label']}"),
                'tau': float(entry.get('tau', 0.0)),
                'label': entry['label'],
                'acc': float(entry['acc']),
                'depth': float(entry['depth']),
                'cost_k': float(entry['cost_k']),
            })
    else:
        refresh_pts = list(data.get('rad_opd_refresh', []))
    return data, refresh_pts


def _place(ax, x, y, text, spec, *, color, fontsize, weight='normal', alpha=1.0, zorder=7):
    """Place a compact label hugging (x, y) with explicit alignment (dx, dy, ha, va)."""
    dx, dy, ha, va = spec
    ax.annotate(
        text, (x, y),
        xytext=(dx, dy),
        textcoords='offset points',
        ha=ha,
        va=va,
        fontsize=fontsize,
        color=color,
        fontweight=weight,
        alpha=alpha,
        zorder=zorder,
    )


def draw_main_pareto(data, refresh_pts=None, out_dir=OUT_DIR):
    ps.apply_style(base_size=9.0, title_size=9.6, label_size=9.3)
    fig, axes = plt.subplots(1, 2, figsize=(6.35, 2.50), sharey=True)
    fig.subplots_adjust(left=0.082, right=0.988, bottom=0.180, top=0.815, wspace=0.068)

    # Refined, airy three-tier visual hierarchy:
    # 1. Background baselines: ultra-thin low-opacity reference lines;
    # 2. RAD-OPD (no refresh): thin, restrained steel-blue;
    # 3. RAD-OPD-L0 (Ours): crisp academic crimson, clean line + small star markers (no heavy blob).
    c_static = '#7E8E99'
    c_orig = '#CE9624'
    c_orig_txt = '#9A6C0A'
    c_loop = '#8E738E'
    c_rad = '#4A7CA6'
    c_rad_txt = '#376287'
    c_refresh = '#B82236'
    c_refresh_halo = '#E8909B'

    panel_specs = [
        (axes[0], 'depth', '(a) Mean executed decode loops', (1.20, 4.16), 0.5),
        (axes[1], 'cost_k', '(b) Generation cost (K token-loops)', (4.95, 11.62), 1.0),
    ]

    # Very tight offsets (2.2-3.4 pt) so micro-labels sit neatly beside smaller markers
    labels = {
        'depth': {
            'of2': (3.0, -2.4, 'left', 'top'),
            'of3': (2.6, -2.6, 'left', 'top'),
            'of4': (-2.4, 2.6, 'right', 'bottom'),
            'o05': (0.0, -2.8, 'center', 'top'),
            'o20': (2.8, -0.3, 'left', 'center'),
            'o40': (0.4, 2.8, 'center', 'bottom'),
            'o60': (0.0, 2.8, 'center', 'bottom'),
            'l10': (-2.6, -0.3, 'right', 'center'),
            'l40': (0.0, 3.0, 'center', 'bottom'),
            'r_1e-05': (3.0, 0.0, 'left', 'center'),
            'r_0.0001': (3.0, -2.0, 'left', 'top'),
            'r_0.001': (3.0, -2.2, 'left', 'top'),
            'r_0.005': (-0.6, -3.2, 'center', 'top'),
            'r05': (2.6, -2.6, 'left', 'top'),
            'r10': (2.8, -1.8, 'left', 'top'),
            'r40': (-1.8, 3.0, 'right', 'bottom'),
            'ref_0.10': (-2.6, 2.8, 'right', 'bottom'),
            'ref_0.25': (-3.4, 0.4, 'right', 'bottom'),
            'ref_0.254': (-2.4, 3.4, 'right', 'bottom'),
            'ref_0.26': (1.4, 3.4, 'center', 'bottom'),
            'ref_0.40': (2.4, -2.6, 'left', 'top'),
            'ref_0.50': (0.0, 3.2, 'center', 'bottom'),
            'ref_0.60': (2.6, -2.8, 'left', 'top'),
        },
        'cost_k': {
            'of2': (3.0, -2.4, 'left', 'top'),
            'of3': (2.6, -2.6, 'left', 'top'),
            'of4': (-2.4, 2.6, 'right', 'bottom'),
            'o05': (-2.6, 1.6, 'right', 'bottom'),
            'o20': (0.0, -2.8, 'center', 'top'),
            'o40': (-1.2, 2.8, 'right', 'bottom'),
            'o60': (0.0, 2.8, 'center', 'bottom'),
            'l10': (-2.6, -0.3, 'right', 'center'),
            'l40': (0.0, 3.0, 'center', 'bottom'),
            'r_1e-05': (3.0, 0.0, 'left', 'center'),
            'r_0.0001': (3.0, 0.0, 'left', 'center'),
            'r_0.001': (3.0, -0.8, 'left', 'top'),
            'r_0.005': (2.8, -2.4, 'left', 'top'),
            'r05': (3.0, -2.0, 'left', 'top'),
            'r10': (3.0, -0.4, 'left', 'center'),
            'r40': (-1.6, 3.0, 'right', 'bottom'),
            'ref_0.10': (-2.0, 2.8, 'center', 'bottom'),
            'ref_0.25': (-3.6, -0.4, 'right', 'center'),
            'ref_0.254': (-3.2, 3.2, 'right', 'bottom'),
            'ref_0.26': (0.0, 3.4, 'center', 'bottom'),
            'ref_0.40': (-2.4, 3.0, 'right', 'bottom'),
            'ref_0.50': (-0.4, 3.2, 'center', 'bottom'),
            'ref_0.60': (1.6, 3.0, 'left', 'bottom'),
        },
    }

    of4 = next(p for p in data['original_fixed'] if p['key'] == 'of4')

    for ax, field, xlabel, xlim, xstep in panel_specs:
        ps.style_box_axes(ax, grid_axis='y')
        ax.set_xlim(*xlim)
        ax.set_ylim(35.0, 93.0)
        ax.set_xlabel(xlabel, labelpad=3.2)
        ax.xaxis.set_major_locator(MultipleLocator(xstep))
        ax.yaxis.set_major_locator(MultipleLocator(10))

        # Subtle teacher ceiling guide line (Fixed-4)
        ax.axhline(of4['acc'], color=ps.BORDER, lw=0.55, ls=':', alpha=0.40, zorder=1)

        # 1. Background: LoopOPD Fixed-2/4
        lf = data['loopopd_fixed']
        ax.plot([p[field] for p in lf], [p['acc'] for p in lf],
                color=c_loop, ls=':', lw=0.55, alpha=0.18, zorder=2)
        ax.scatter([p[field] for p in lf], [p['acc'] for p in lf],
                   marker='D', s=10, color='white', edgecolors=c_loop,
                   lw=0.65, alpha=0.34, zorder=3)

        # 2. Background: Original Fixed-2/3/4
        st = data['original_fixed']
        ax.plot([p[field] for p in st], [p['acc'] for p in st],
                color=c_static, ls='--', lw=0.65, alpha=0.28, zorder=2)
        ax.scatter([p[field] for p in st], [p['acc'] for p in st],
                   marker='s', s=12, color=c_static, edgecolors='white',
                   lw=0.4, alpha=0.48, zorder=3)
        for p in st:
            if p['key'] in labels[field]:
                _place(ax, p[field], p['acc'], p['label'], labels[field][p['key']],
                       color=c_static, fontsize=4.3, weight='bold', alpha=0.60, zorder=5)

        # 3. Background: LoopOPD Ragged
        lp = data['loopopd_ragged']
        ax.plot([p[field] for p in lp], [p['acc'] for p in lp],
                color=c_loop, ls='-', lw=0.55, alpha=0.16, zorder=2)
        ax.scatter([p[field] for p in lp], [p['acc'] for p in lp],
                   marker='^', s=12, color=c_loop, edgecolors='white',
                   lw=0.35, alpha=0.38, zorder=3)
        for p in lp:
            if p['key'] in labels[field]:
                _place(ax, p[field], p['acc'], p['label'], labels[field][p['key']],
                       color=c_loop, fontsize=4.1, alpha=0.48, zorder=5)

        # 4. Background: Original Ragged sweep
        orig = data['original_ragged']
        ax.plot([p[field] for p in orig], [p['acc'] for p in orig],
                color=c_orig, ls='-', lw=0.65, alpha=0.22, zorder=3)
        ax.scatter([p[field] for p in orig], [p['acc'] for p in orig],
                   marker='o', s=12, color=c_orig, edgecolors='white',
                   lw=0.35, alpha=0.46, zorder=4)
        for p in orig:
            if p['key'] in labels[field]:
                _place(ax, p[field], p['acc'], p['label'], labels[field][p['key']],
                       color=c_orig_txt, fontsize=4.2, alpha=0.55, zorder=5)

        # 5. Midground: RAD-OPD (without Layer-0 refresh) — clean thin steel-blue
        rad = data['rad_opd']
        rxs = [p[field] for p in rad]
        rys = [p['acc'] for p in rad]
        ax.plot(rxs, rys, color=c_rad, ls='-', lw=0.95, alpha=0.62,
                solid_capstyle='round', zorder=6)
        ax.scatter(rxs, rys, marker='o', s=16, color=c_rad,
                   edgecolors='white', lw=0.5, alpha=0.76, zorder=7)
        for p in rad:
            if p['key'] in labels[field]:
                _place(ax, p[field], p['acc'], p['label'], labels[field][p['key']],
                       color=c_rad_txt, fontsize=4.3, weight='normal', alpha=0.74, zorder=8)

        # 6. FOREGROUND: RAD-OPD-L0 (Ours) — crisp, restrained crimson highlight
        if refresh_pts:
            rpts = sorted(refresh_pts, key=lambda d: d.get('tau', d[field]))
            fxs = [d[field] for d in rpts]
            fys = [d['acc'] for d in rpts]
            ax.plot(fxs, fys, color=c_refresh_halo, ls='-', lw=3.0, alpha=0.18,
                    solid_capstyle='round', zorder=9)
            ax.plot(fxs, fys, color=c_refresh, ls='-', lw=1.45, alpha=0.95,
                    solid_capstyle='round', zorder=10)
            ax.scatter(fxs, fys, marker='*', s=46, color=c_refresh,
                       edgecolors='white', lw=0.55, zorder=11)
            for d in rpts:
                if d.get('key') == 'ref_0.254':
                    ax.scatter([d[field]], [d['acc']], marker='*', s=64, color=c_refresh,
                               edgecolors='white', lw=0.7, zorder=12)
                spec = labels[field].get(d.get('key', ''), (0.0, 3.4, 'center', 'bottom'))
                _place(ax, d[field], d['acc'], d['label'], spec,
                       color=c_refresh, fontsize=4.7, weight='bold', alpha=0.96, zorder=13)

        # Subtle Pareto direction cue in upper-left corner
        ax.annotate('Better', xy=(0.025, 0.965), xytext=(0.105, 0.922),
                    xycoords='axes fraction', textcoords='axes fraction',
                    arrowprops=dict(arrowstyle='->', color=ps.SUBINK, lw=0.65, alpha=0.58),
                    fontsize=5.6, color=ps.SUBINK, alpha=0.66, style='italic',
                    ha='left', va='top')

    axes[0].set_ylabel('MATH-500 Pass@1 (%)', labelpad=3.2)

    handles = [
        Line2D([], [], color=c_static, ls='--', lw=0.75, alpha=0.52, marker='s', ms=3.3,
               mfc=c_static, mec='white', label='Original Fixed-2/3/4'),
        Line2D([], [], color=c_loop, ls=':', lw=0.7, alpha=0.45, marker='D', ms=3.2,
               mfc='white', mec=c_loop, mew=0.7, label='LoopOPD Fixed-2/4'),
        Line2D([], [], color=c_orig, ls='-', lw=0.8, alpha=0.50, marker='o', ms=3.4,
               mfc=c_orig, mec='white', label='Original Ragged'),
        Line2D([], [], color=c_loop, ls='-', lw=0.7, alpha=0.42, marker='^', ms=3.4,
               mfc=c_loop, mec='white', label='LoopOPD Ragged'),
        Line2D([], [], color=c_rad, ls='-', lw=1.05, alpha=0.75, marker='o', ms=3.8,
               mfc=c_rad, mec='white', label='RAD-OPD'),
    ]
    if refresh_pts:
        handles.append(
            Line2D([], [], color=c_refresh, ls='-', lw=1.45, alpha=0.95, marker='*', ms=6.2,
                   mfc=c_refresh, mec='white', label='RAD-OPD-L0 (Ours)')
        )

    leg = fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.535, 1.012),
                     ncol=3, frameon=False, fontsize=7.0,
                     handlelength=1.45, columnspacing=1.0, handletextpad=0.36,
                     labelspacing=0.30)
    for txt in leg.get_texts():
        if 'RAD-OPD-L0' in txt.get_text():
            txt.set_fontweight('bold')
            txt.set_color(c_refresh)
        elif txt.get_text() == 'RAD-OPD':
            txt.set_color(c_rad_txt)

    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(out_dir / f'fig_main_pareto.{ext}', dpi=260, facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default=str(DATA_PATH))
    parser.add_argument('--refresh-json', default=None)
    parser.add_argument('--out-dir', default=str(OUT_DIR))
    args = parser.parse_args()
    data, refresh_pts = load_points(args.data, args.refresh_json)
    draw_main_pareto(data, refresh_pts=refresh_pts, out_dir=Path(args.out_dir))
    print(f'Wrote {Path(args.out_dir) / "fig_main_pareto.pdf"} and .png ({len(refresh_pts)} refresh pts)')


if __name__ == '__main__':
    main()
