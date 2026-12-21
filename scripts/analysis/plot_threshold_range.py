"""Draw the MATH-500 checkpoint comparison for the wider rollout thresholds.

Use --source ep_loop_runs/tau4_eval_20261221/math to rebuild the public CSV
from verified sample scores. Without --source, only the CSV is needed.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import paper_style as ps


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "docs/figures/rad_threshold_range.csv"
FIGURE = ROOT / "acl-style-files/figures/fig_threshold_range.pdf"
STEPS = (96, 128)
# The two shared thresholds and Fixed-2 use the same shapes as the main trajectory plots.
POLICIES = {
    "0.00001": ("u", r"$\tau=10^{-5}$", "^", ps.SLATE, "-."),
    "0.10": ("a", r"$\tau=0.10$", "o", "#287fb3", "-"),
    "0.40": ("b", r"$\tau=0.40$", "s", ps.BLUE_DARK, "-"),
    "Fixed-2": ("f", "Fixed-2", "D", ps.YELLOW_DARK, "--"),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export_scores(source):
    result = json.loads((source / "result.json").read_text())
    verified = json.loads((source / "verified.json").read_text())
    assert sha(source / "result.json") == verified["sha256"]
    assert result["total"] == verified["total"] == 4000 and not result["warnings"]
    rows, reference = [], None
    for step in STEPS:
        for policy, (code, *_) in POLICIES.items():
            key = f"n{step:03d}{code}"
            group = result["groups"][key]["MATH-500"]
            path = source / f"{key}_MATH-500.jsonl"
            assert sha(path) == group["scores_sha256"]
            scores = [json.loads(line) for line in path.read_text().splitlines()]
            ids = [(s["id"], s["sample"], s["seed"]) for s in scores]
            if reference is None:
                reference = ids
            assert ids == reference and len({i[0] for i in ids}) == len(scores) == 500
            assert all(s["sample"] == 0 and s["benchmark"] == "MATH-500" for s in scores)
            n = len(scores)
            tokens = sum(s["length"] for s in scores)
            depth = sum(s["decode"] for s in scores) / (tokens - n)
            length = tokens / n
            correct = sum(s["correct"] for s in scores)
            assert group["correct"] == correct and math.isclose(group["depth"], depth)
            assert math.isclose(group["generation_cost"], length * depth)
            rows.append(dict(update=step, policy=policy, n=n, correct=correct,
                             depth=depth, length=length, generation_cost=length * depth))
    with DATA.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def measurements():
    values = {}
    with DATA.open() as stream:
        for row in csv.DictReader(stream):
            key = (int(row["update"]), row["policy"])
            assert key not in values and int(row["n"]) == 500
            depth, length, cost = map(float, (row["depth"], row["length"], row["generation_cost"]))
            assert math.isclose(depth * length, cost, rel_tol=1e-12)
            assert row["policy"] != "Fixed-2" or depth == 2
            values[key] = (int(row["correct"]) / 5, depth, length, cost / 1000)
    assert set(values) == {(s, policy) for s in STEPS for policy in POLICIES}
    return values


def draw(values):
    ps.apply_style(base_size=8, title_size=8.8)
    fig, axes = plt.subplots(1, 4, figsize=(6.3, 2.04))
    fig.subplots_adjust(left=.012, right=.988, bottom=.126, top=.755, wspace=.15)
    series = {}
    for policy, (_, label, marker, color, style) in POLICIES.items():
        series[policy] = dict(label=label, color=color, marker=marker, ls=style,
                              ms=4.7, markeredgewidth=.55, markeredgecolor="white", lw=1.35)
    fig.legend(handles=[Line2D([], [], **style) for style in series.values()],
               loc="upper center", bbox_to_anchor=(.5, 1.015), ncol=4, fontsize=9,
               columnspacing=2.1, frameon=False, handlelength=2, handletextpad=.45)
    panels = [
        ("(a)  Pass@1 (%)", ".1f", (21, 90)),
        ("(b)  Decode loops", ".3f", (.84, 2.6)),
        ("(c)  Tokens / answer", ",.0f", (2440, 6030)),
        ("(d)  Cost / answer (K)", ".3f", (5.43, 7.13)),
    ]
    for i, (ax, (title, fmt, bounds)) in enumerate(zip(axes, panels, strict=True)):
        ax.set(xlim=(78, 146), ylim=bounds, xticks=STEPS, yticks=[])
        ax.set_title(title, pad=4)
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="x", length=0, pad=2, labelsize=8.2, colors=ps.SUBINK)
        for x in STEPS:
            ax.axvline(x, color=ps.BORDER, lw=.65, zorder=0)
        for policy, style in series.items():
            ys = [values[x, policy][i] for x in STEPS]
            line, = ax.plot(STEPS, ys, **style)
            if i == 3 and policy in ("0.10", "Fixed-2"):
                line.set_markersize(3.2)
                line.set_markeredgewidth(.45)
            for x, y, sign in zip(STEPS, ys, (-1, 1), strict=True):
                # Separate the two nearly coincident cost labels, keeping the points exact.
                dy = 0
                if i in (0, 2):
                    dy = {"0.40": -1, "Fixed-2": 1}.get(policy, 0) * (1 if i == 2 else -1)
                if i == 3 and x == 128:
                    dy = {"0.10": 4.2, "Fixed-2": -4.2}.get(policy, 0)
                ax.annotate(format(y, fmt), (x, y), xytext=(sign * 4.1, dy),
                            textcoords="offset points", ha="right" if sign < 0 else "left",
                            va="center", fontsize=7.95, color=style["color"],
                            fontweight="bold" if policy == "0.10" else "normal")
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    if args.source:
        export_scores(args.source)
    chart = draw(measurements())
    chart.savefig(FIGURE, metadata={"CreationDate": None})
    chart.savefig(DATA.with_suffix(".png"), dpi=280)
    plt.close(chart)
