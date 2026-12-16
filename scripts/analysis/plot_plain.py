"""Draw paired changes from verified plain-prompt groups, without fitting a curve."""
import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
from matplotlib.lines import Line2D

import paper_style as ps

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "ep_loop_runs/nonthinking_20261216/summary.json"
DEST = ROOT / "docs/figures/ouro_plain_pairs.png"
ORDER = ("r10", "r20", "r30", "r40", "f2", "f4")
LABEL = {m: f"τ = {int(m[1:])/100:.2f}" for m in ORDER if m.startswith("r")}
LABEL.update(f2="固定两轮", f4="固定四轮")


def render(dest, preview, step=48):
    if step == 128:
        data = json.loads((ROOT / 'ep_loop_runs/plain128_20261216/eval/comparison.json').read_text())
        modes = ("f4", "f2", "r10", "r40")
        assert set(data) == {f"{suite}/{mode}" for suite in ("math", "bbh") for mode in modes}
        pairs = []
        for suite in ("math", "bbh"):
            for mode in modes:
                row = data[f"{suite}/{mode}"]
                assert row["student"]["label"] == "s128" and row["student"]["mode"] == mode
                assert row["student"]["suite"] == suite
                pairs.append(dict(suite=suite, student=mode, delta=row["vs_base"]))
        return draw_pairs(dest, pairs, "RAD-OPD Step 128 减原始权重。准确率向右更好，解码轮数和总算量向左更省。两侧均在同一张 H100 上评测。")
    report = json.loads(SOURCE.read_text())
    pairs = [p for p in report["pairs"] if p["student"] == p["base"]]
    pairs.sort(key=lambda p: (("bbh", "math", "bbh270").index(p["suite"]), ORDER.index(p["student"])))
    if not preview:
        assert len(pairs) == 13 and len(report["groups"]) == 29
        assert {p["student"] for p in pairs if p["suite"] == "math"} == set(ORDER)
    assert pairs and report["bootstrap_replicates"] == 10000
    draw_pairs(dest, pairs, "RAD-OPD Step 48 减原始权重。准确率向右更好，解码轮数和总算量向左更省。MATH-500 的 0.10 和 0.40 为补测。")


def draw_pairs(dest, pairs, subtitle):
    plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 10,
                         "text.color": ps.INK, "axes.unicode_minus": False})
    n = len(pairs)
    height = 2.5 + n * .43
    fig = plt.figure(figsize=(12.5, height), facecolor="white")
    fig.text(.032, 1 - .37/height, "非 Thinking Ouro-1.4B  /  同一推理设置下的配对变化",
             fontsize=16, weight="bold")
    fig.text(.032, 1 - .70/height, subtitle,
             fontsize=10.2, color=ps.SUBINK)
    bottom, top = .98/height, 1 - 1.34/height
    table = fig.add_axes([.03, bottom, .95, top-bottom])
    table.set(xlim=(0, 1), ylim=(n-.5, -.5))
    table.axis("off")
    for i, pair in enumerate(pairs):
        if pair["student"] == "r20":
            table.axhspan(i-.49, i+.49, color=ps.BG_BLUE, lw=0)
        if i and pairs[i-1]["suite"] != pair["suite"]:
            table.axhline(i-.5, color=ps.BORDER, lw=.9)
        if i == 0 or pairs[i-1]["suite"] != pair["suite"]:
            title = {"bbh": "BBH", "math": "MATH-500", "bbh270": "BBH 复核"}[pair["suite"]]
            table.text(.008, i, title, va="center", weight="bold", fontsize=10)
        table.text(.103, i, LABEL[pair["student"]], va="center", fontsize=9.7)
    titles = ["P@1 变化（百分点）", "平均解码轮数变化", "每条回答的 token-loop 变化"]
    for j, (key, fmt) in enumerate(zip(("p1", "depth", "cost"), ("+.2f", "+.3f", "+,.1f"))):
        left = .215 + .259*j
        ax = fig.add_axes([left, bottom, .188, top-bottom], facecolor="none")
        bounds = [max(abs(x) for x in p["delta"][key]) for p in pairs]
        limit = max(max(bounds)*1.09, [.25, .005, 1.][j])
        ax.set(xlim=(-limit, limit), ylim=(n-.5, -.5), yticks=[])
        ax.set_title(titles[j], size=10.5, color=ps.INK, pad=10, fontweight="bold")
        for side in ax.spines.values():
            side.set_visible(False)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, symmetric=True))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.3f}".rstrip("0").rstrip(".")))
        ax.grid(axis="x", color=ps.GRID, lw=.75)
        ax.tick_params(axis="x", labelsize=8.5, pad=6, length=0, colors=ps.SUBINK)
        ax.axvline(0, lw=1, color=ps.TICK_MARK, zorder=2)
        for i, pair in enumerate(pairs):
            point, lo, hi = pair["delta"][key]
            sign = 1 if j == 0 else -1
            better = min(lo*sign, hi*sign) > 0
            worse = max(lo*sign, hi*sign) < 0
            color = ps.GREEN if better else ps.RED if worse else ps.SLATE
            ax.plot([lo, hi], [i, i], color=color, lw=1.65, zorder=3, solid_capstyle="round")
            ax.scatter([point], [i], color=color, edgecolor="white", s=36, linewidth=.7, zorder=4)
            label = "0" if math.isclose(point, 0, abs_tol=1e-10) else format(point, fmt)
            ax.text(1.26, i, label, transform=ax.get_yaxis_transform(), ha="right", va="center",
                    color=color, fontsize=9.2)
    legend = [Line2D([], [], marker="o", lw=1.6, ms=5, color=c, label=t)
              for c, t in [(ps.GREEN, "改善"), (ps.RED, "退化"), (ps.SLATE, "区间含零")]]
    fig.legend(handles=legend, loc="lower left", bbox_to_anchor=(.026, .14/height),
               frameon=False, ncol=3, columnspacing=1.2, fontsize=9)
    fig.text(.345, .275/height, "横线为按题配对重采样 10,000 次的单项 95% 区间。BBH 按任务分层。总算量包含提示和解码。",
             color=ps.SUBINK, fontsize=9)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", type=int, choices=(48, 128), default=48)
    parser.add_argument("--preview", type=Path, help="write an intermediate plot to a separate path")
    args = parser.parse_args()
    dest128 = DEST.with_name("ouro_plain128_pairs.png")
    if args.preview and args.preview.resolve() in (DEST, dest128):
        parser.error("Use a separate output for previews")
    dest = DEST if args.step == 48 else dest128
    render(args.preview or dest, args.preview is not None, args.step)
