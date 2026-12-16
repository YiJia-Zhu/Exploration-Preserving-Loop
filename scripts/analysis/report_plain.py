"""Rebuild the non-Thinking section from complete, independently scored groups."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "ep_loop_runs/nonthinking_20261216"
FULL_MODES = ("f2", "f4", "r10", "r20", "r30", "r40")
ADDED_MATH = ("r10", "r40")
MODES = {
    "bbh": FULL_MODES,
    "math": FULL_MODES,
    "dev": ("r20",),
    "bbh270": ("r20",),
}
LABELS = {"base": "原始", "s16": "Step 16", "s32": "Step 32", "s48": "Step 48"}
SUITES = {"bbh": "BBH", "math": "MATH-500", "dev": "GSM8K 开发集", "bbh270": "BBH 独立复核"}
SEED, REPS = 42, 10_000


def method(mode):
    if mode.startswith("r"):
        return f"Ragged KV {int(mode[1:]) / 100:.2f}"
    return {"f2": "Static 2-Loop", "f4": "Dense 4-Loop"}[mode]


def read_group(path):
    summary = json.loads((path / "summary.json").read_text())
    for name, field in (("answers", "sha256"), ("scores", "scores_sha256")):
        content = (path / (name + ".jsonl")).read_bytes()
        assert hashlib.sha256(content).hexdigest() == summary[field]
    suite = summary["suite"]
    ns = 4 if suite in ("bbh", "bbh270") else 1
    rows = sorted(map(json.loads, content.splitlines()), key=lambda r: (r["id"], r["sample"]))
    assert len(rows) == summary["answers"] == ns * summary["questions"]
    keys = [(r["task"], r["id"], r["sample"], r["seed"]) for r in rows]
    assert len({(k[1], k[2]) for k in keys}) == len(rows)
    tasks, features = [], []
    for i in range(0, len(rows), ns):
        block = rows[i:i+ns]
        assert len({(r["id"], r["task"]) for r in block}) == 1
        assert [r["sample"] for r in block] == list(range(ns))
        tasks.append(block[0]["task"])
        hits = sum(r["correct"] for r in block)
        features.append([hits / ns * 100, 100 * int(hits > 0),
                         sum(r["decode"] for r in block),
                         sum(r["length"] - 1 for r in block),
                         sum(r["cost"] for r in block) / ns])
    return summary, keys, tasks, np.asarray(features, dtype=float)


def draws(tasks, suite):
    """Each row contains multiplicities of the paired question IDs for one resample."""
    rng = np.random.default_rng(SEED)
    strata = defaultdict(list)
    for i, task in enumerate(tasks):
        strata[task if suite in ("bbh", "bbh270") else "all"].append(i)
    if suite in ("bbh", "bbh270"):
        per_task = 5 if suite == "bbh" else 10
        assert len(strata) == 27 and {len(v) for v in strata.values()} == {per_task}
    else:
        assert suite == "math" and len(tasks) == 500
    weights = np.empty((REPS + 1, len(tasks)), dtype=float)
    weights[0] = 1
    for ids in strata.values():
        n = len(ids)
        weights[1:, ids] = rng.multinomial(n, np.full(n, 1 / n), size=REPS)
    return weights


def measurements(weights, features):
    totals = weights @ features
    n = weights.sum(axis=1)
    return dict(p1=totals[:, 0] / n, p4=totals[:, 1] / n,
                depth=totals[:, 2] / totals[:, 3], cost=totals[:, 4] / n)


def difference(student, base, suite):
    out = {}
    for key, values in student.items():
        if suite == "math" and key == "p4":
            continue
        delta = values - base[key]
        lo, hi = np.quantile(delta[1:], [.025, .975])
        out[key] = [float(delta[0]), float(lo), float(hi)]
    return out


def strongest(baselines, student, metric):
    within = [m for m, v in baselines.items() if v[metric][0] <= student[metric][0]]
    if not within:
        return None
    return max(within, key=lambda m: (baselines[m]["p1"][0], -baselines[m][metric][0]))


def compare(groups, suite):
    subset = {k: v for k, v in groups.items() if k[1] == suite}
    if not any(k[0] == "s48" for k in subset):
        return [], []
    _, keys, tasks, _ = next(iter(subset.values()))
    weights = draws(tasks, suite)
    by_label = defaultdict(dict)
    for (label, _, mode), (s, paired, _, features) in subset.items():
        assert keys == paired
        metrics = measurements(weights, features)
        for key in ("p1", "depth", "cost", "p4"):
            if s[key] is not None:
                scale = 100 if key.startswith("p") else 1
                assert np.isclose(metrics[key][0], s[key] * scale)
        by_label[label][mode] = metrics
    base = by_label["base"]
    pairs, budgets = [], []
    for mode, student in by_label["s48"].items():
        for other in ([mode, "r30"] if mode == "r20" else [mode]):
            if other in base:
                pairs.append(dict(suite=suite, student=mode, base=other,
                                  delta=difference(student, base[other], suite)))
        if suite != "bbh270" and set(base) == set(MODES[suite]):
            for metric in ("depth", "cost"):
                other = strongest(base, student, metric)
                budgets.append(dict(suite=suite, metric=metric, student=mode, base=other,
                                    delta=difference(student, base[other], suite) if other else {}))
    return pairs, budgets


def fmt(values, digits):
    if values is None:
        return "—"
    a, lo, hi = values
    return f"{a:+,.{digits}f} [{lo:+,.{digits}f}, {hi:+,.{digits}f}]"


def table(groups, pairs, budgets, audits):
    lines = ["| 权重 | 基准 | 推理方式 | 回答数 | P@1 | P@4 | 实际解码轮数 | 新 token / 回答 | token-loop / 回答 | 截断率 | 复读率 | 未提取数（率） |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    link = "../" + WORK.relative_to(ROOT).as_posix()
    for (label, suite, mode), (s, *_) in groups.items():
        n = s["answers"]
        assert sum(s["finishes"].values()) == n
        p4 = f"{s['p4']:.2%}" if s["p4"] is not None else "—"
        dest = f"{link}/eval/{label}/{suite}/{mode}"
        lines.append(f"| {LABELS[label]} | {SUITES[suite]} | [{method(mode)}]({dest}) | {n} | "
                     f"{s['p1']:.2%} | {p4} | {s['depth']:.3f} | {s['length']:,.1f} | {s['cost']:,.1f} | "
                     f"{s['finishes'].get('length', 0)/n:.2%} | {s['finishes'].get('repetition', 0)/n:.2%} | "
                     f"{s['missing']}（{s['missing']/n:.2%}） |")
    lines += ["", "MATH-500 的 0.10 与 0.40 是首轮结束后追加的探索性对照。开发集、BBH 独立复核和同卡复测单独计数。每条回答的算量包括 prefill 和实际解码。"
              "解码轮数按所有回答的解码 token 加权，排除 prefill 读出的首 token。", "",
              "### 训练导出核验", "", "各行是从训练开始到该步的累计值。冻结门逐参数核对，均与原始权重相同。", "",
              "| 步数 | 回答数 | 生成 token | 有效 token | 新题边界 | 复读停止 | 平均损失 |",
              "|---:|---:|---:|---:|---:|---:|---:|"]
    for a in audits:
        step = a["step"]
        lines.append(f"| [{step}]({link}/audit_step{step}.json) | {a['records']} | {a['tokens']:,} | "
                     f"{a['loss_tokens']:,} | {a['boundary_stops']} | {a['repetitions']} | {a['mean_loss']:.6f} |")
    if pairs:
        lines += ["", "### 学生减原始权重的配对差", "",
                  "主比较为 BBH 两侧 0.20。另列学生 0.20 对原始 0.30。准确率差以百分点计。"
                  "方括号为单项 95% 区间，种子 42，配对重采样 10,000 次。BBH 在 27 个子任务内分别抽题，同题四条一起取。"
                  "MATH-500 按题抽样。每次重新计算总解码轮数与解码 token 数的比值。", "",
                  "| 基准 | Step 48 | 原始 | ΔP@1 | ΔP@4 | Δ实际解码轮数 | Δtoken-loop / 回答 |",
                  "|---|---|---|---:|---:|---:|---:|"]
        for pair in pairs:
            d = pair["delta"]
            lines.append(f"| {SUITES[pair['suite']]} | {method(pair['student'])} | {method(pair['base'])} | "
                         f"{fmt(d['p1'], 2)} | {fmt(d.get('p4'), 2)} | {fmt(d['depth'], 3)} | {fmt(d['cost'], 1)} |")
    if budgets:
        lines += ["", "### 同预算下的实测最优对照", "",
                  "每个基准的原始组全部验收后，分别取不超过学生实际解码轮数或每条回答算量的最高 P@1。"
                  "仅比较实测点，MATH-500 含补测的 0.10 和 0.40。差值按学生减原始计算，准确率差为正表示学生领先。此项属于探索性比较，区间固定选中的对照，未校正选点。", "",
                  "| 基准 | Step 48 | 限制 | 原始最优 | ΔP@1（百分点） | Δ预算用量 |",
                  "|---|---|---|---|---:|---:|"]
        for pair in budgets:
            d = pair["delta"]
            metric = pair["metric"]
            unit, digits = ("解码轮数", 3) if metric == "depth" else ("token-loop", 1)
            choice = method(pair["base"]) if d else "无可比点"
            lines.append(f"| {SUITES[pair['suite']]} | {method(pair['student'])} | {unit} | {choice} | "
                         f"{fmt(d.get('p1'), 2)} | {fmt(d.get(metric), digits)} |")
    lines += ["", f"[完整汇总]({link}/summary.json) · [逐组验收程序](../scripts/analysis/score_plain.py) · "
              "[配对比较与制表](../scripts/analysis/report_plain.py)"]
    return "\n".join(lines)


def replace_section(path, name, value):
    start, end = (f"<!-- {name}:{marker} -->" for marker in ("start", "end"))
    original = path.read_text()
    assert original.count(start) == original.count(end) == 1
    before, rest = original.split(start)
    _, after = rest.split(end)
    new = f"{before}{start}\n{value}\n{end}{after}"
    if new != original:
        tmp = path.with_suffix(".md.tmp")
        tmp.write_text(new)
        assert path.read_text() == original
        tmp.replace(path)


def report(write=False, require_all=False, require_check=False):
    groups, pairs, budgets, audits = {}, [], [], []
    for step in (1, 16, 32, 48):
        path = WORK / f"audit_step{step}.json"
        if path.exists():
            audit = json.loads(path.read_text())
            assert audit["step"] == step and audit["records"] == step * 16
            assert audit["gate_frozen"] and audit["gate_parameters"] == 2049
            audits.append(audit)
    for suite, modes in MODES.items():
        labels = ("base", "s16", "s32") if suite == "dev" else ("base", "s48")
        for label in labels:
            for mode in modes:
                path = WORK / "eval" / label / suite / mode
                if (path / "summary.json").exists():
                    result = read_group(path)
                    assert [result[0][key] for key in ("label", "suite", "mode")] == [label, suite, mode]
                    groups[label, suite, mode] = result
        if suite != "dev":
            p, b = compare(groups, suite)
            pairs.extend(p)
            budgets.extend(b)
    formal = [v[0] for k, v in groups.items() if k[1] in ("bbh", "math")]
    added = [s for s in formal if s["suite"] == "math" and s["mode"] in ADDED_MATH]
    total = sum(s["answers"] for s in formal)
    dev = sum(k[1] == "dev" for k in groups)
    check = sum(k[1] == "bbh270" for k in groups)
    main_pairs = [p for p in pairs if p["suite"] != "bbh270"]
    if require_all:
        assert (len(audits), len(formal), total, dev, len(main_pairs), len(budgets)) == (4, 24, 12480, 3, 14, 24)
        assert len(added) == 4 and all(s["answers"] == 500 for s in added)
    if require_check:
        assert check == 2 and len(pairs) == len(main_pairs) + 1
        original = groups["base", "bbh", "r20"][1]
        independent = groups["base", "bbh270", "r20"][1]
        assert len(independent) == 1080 and not {r[1] for r in original} & {r[1] for r in independent}
    progress = (f"已核验训练导出至 Step {audits[-1]['step']}/48。首轮已验收 {len(formal) - len(added)}/20 组，"
                f"MATH-500 补测已验收 {len(added)}/4 组，共 {total:,}/12,480 条。独立开发集 0.20 对照已验收 {dev}/3 组。"
                f"BBH 独立复核已验收 {check}/2 组。详见[逐组结果](docs/实验数据.md#非-thinking-逐组验收)。")
    if write:
        data = dict(groups=[v[0] for v in groups.values()], training=audits, pairs=pairs,
                    added_math_groups=[f"{s['label']}/math/{s['mode']}" for s in added],
                    budgets=budgets, seed=SEED, bootstrap_replicates=REPS)
        temp = WORK / "summary.tmp"
        temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        temp.replace(WORK / "summary.json")
        replace_section(ROOT / "docs/实验数据.md", "plain-results", table(groups, pairs, budgets, audits))
        replace_section(ROOT / "Ouro-1.4B非Thinking实验计划.md", "plain-progress", progress)
    print(progress)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--require-all", action="store_true")
    parser.add_argument("--require-check", action="store_true")
    report(**vars(parser.parse_args()))
