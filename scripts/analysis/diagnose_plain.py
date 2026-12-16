"""Describe format changes, long completions and exploratory paired contrasts."""
from collections import Counter
import json
import math
from statistics import mean, median
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.analysis.report_plain import WORK, MODES, read_group, draws, measurements, difference


def describe(rows):
    tail = [r for r in rows if r["finish"] == "length"]
    return dict(
        correct=sum(r["correct"] for r in rows), n=len(rows), at_cap=len(tail),
        median_length=median(r["length"] for r in rows),
        median_cost=median(r["cost"] for r in rows),
        mean_prefill=mean(r["cost"] - r["decode"] for r in rows),
        mean_decode=mean(r["decode"] for r in rows),
        cap_fraction_tokens=sum(r["length"] for r in tail) / sum(r["length"] for r in rows),
        cap_fraction_cost=sum(r["cost"] for r in tail) / sum(r["cost"] for r in rows))


def paired(base, student):
    # These subsets condition on model outputs and do not enter the main estimates.
    keys = ("id", "sample", "seed", "task", "target")
    by_question = Counter()
    diffs, parsed, without_cap = [], [], []
    for a, b in zip(base, student, strict=True):
        assert all(a[k] == b[k] for k in keys)
        delta = int(b["correct"]) - int(a["correct"])
        diffs.append(delta)
        by_question[a["id"]] += delta
        if all(r["parsed"] not in (None, "") for r in (a, b)):
            parsed.append(delta)
        if a["finish"] != "length" and b["finish"] != "length":
            without_cap.append((a["cost"], b["cost"], delta))
    return dict(
        wins=diffs.count(1), losses=diffs.count(-1), net=sum(diffs),
        improved_questions=sum(v > 0 for v in by_question.values()),
        worse_questions=sum(v < 0 for v in by_question.values()),
        both_parsed=len(parsed), net_both_parsed=sum(parsed),
        net_remaining=sum(diffs) - sum(parsed), both_below_cap=len(without_cap),
        net_below_cap=sum(x[2] for x in without_cap),
        mean_cost_below_cap=[mean(x[i] for x in without_cap) for i in range(2)])


def same_device():
    """Repeat only the baseline run on the student's GPU. Never pool the two runs."""
    original = WORK / "eval/base/math/r30"
    check = WORK / "h100_check/eval/base/math/r30"
    student = WORK / "eval/s48/math/r30"
    assert (original / "settings.json").read_bytes() == (check / "settings.json").read_bytes()
    summaries, runtimes, answers, metrics, scored = [], [], [], [], []
    for path in (original, check, student):
        settings = json.loads((path / "settings.json").read_text())
        tokenizer = settings.pop("model_hashes")["tokenizer.json"]
        summary, keys, tasks, features = read_group(path)
        if not summaries:
            reference = keys
            expected = (settings, tokenizer)
            weights = draws(tasks, "math")
        assert reference == keys and expected == (settings, tokenizer)
        assert summary["mode"] == "r30" and summary["suite"] == "math"
        summaries.append(summary)
        metrics.append(measurements(weights, features))
        runtime, = map(json.loads, (path / "runtime.jsonl").read_text().splitlines())
        runtimes.append(runtime)
        answers.append({r["id"]: r for r in map(json.loads, (path / "answers.jsonl").read_text().splitlines())})
        scored.append(sorted(map(json.loads, (path / "scores.jsonl").read_text().splitlines()),
                             key=lambda r: r["id"]))
    assert runtimes[1]["gpu"]["uuid"] == runtimes[2]["gpu"]["uuid"] != runtimes[0]["gpu"]["uuid"]
    for key in ("commit", "torch_version", "cuda_version", "attention_backend", "cuda_graphs",
                "weight_dtype", "kv_dtype", "kv_layout", "max_num_seqs",
                "kv_block_size", "max_num_batched_tokens", "prefill_chunk_size", "async_scheduling"):
        assert len({r["runtime"][key] for r in runtimes}) == 1
    assert set(answers[0]) == set(answers[1]) == set(answers[2]) == {k[1] for k in reference}
    return dict(baseline_3090=summaries[0], baseline_h100=summaries[1], student_h100=summaries[2],
                matching_baseline_tokens=sum(x["token_ids"] == answers[1][k]["token_ids"]
                                             for k, x in answers[0].items()),
                change_of_device=difference(metrics[1], metrics[0], "math"),
                baseline_response_counts=paired(scored[0], scored[1]),
                student_response_counts=paired(scored[1], scored[2]),
                student_minus_baseline_h100=difference(metrics[2], metrics[1], "math"))


def main():
    report = json.loads((WORK / "summary.json").read_text())
    assert len(report["groups"]) == 29 and len(report["added_math_groups"]) == 4
    results = {}
    for suite, modes in MODES.items():
        if suite == "dev":
            continue
        data, stats, measures, contrasts = {}, {}, {}, {}
        for mode in modes:
            for label in ("base", "s48"):
                name = f"{label}/{mode}"
                path = WORK / "eval" / label / suite / mode
                s, keys, tasks, features = read_group(path)
                assert s in report["groups"]
                if not data:
                    reference = keys
                    weights = draws(tasks, suite)
                assert keys == reference
                rows = sorted(map(json.loads, (path / "scores.jsonl").open()),
                              key=lambda r: (r["id"], r["sample"]))
                data[name] = rows
                stats[name] = describe(rows)
                measures[name] = measurements(weights, features)
                assert math.isclose(stats[name]["correct"] / len(rows), s["p1"])
                assert math.isclose(stats[name]["mean_prefill"] + stats[name]["mean_decode"], s["cost"])
        pairs = [(f"s48/{m}", f"base/{m}") for m in modes]
        if "r30" in modes:
            pairs += [("s48/r30", "base/f4"), ("base/r30", "base/f4"), ("s48/r30", "s48/f4")]
        if "r10" in modes:
            pairs += [("s48/r10", "base/r20"), ("s48/r40", "base/f4")]
        if suite == "math":
            pairs += [("s48/r20", "base/r10"), ("base/r20", "base/r10"),
                      ("s48/r40", "s48/f4"), ("base/r40", "base/f4"), ("s48/r30", "base/r40")]
        for left, right in pairs:
            estimate = difference(measures[left], measures[right], suite)
            diagnostics = paired(data[right], data[left])
            assert math.isclose(diagnostics["net"] * 100 / len(data[right]), estimate["p1"][0], abs_tol=1e-10)
            contrasts[f"{left} minus {right}"] = dict(
                delta=estimate, response_counts=diagnostics,
                cost_change_pct=100 * (measures[left]["cost"][0] / measures[right]["cost"][0] - 1))
        results[suite] = dict(groups=stats, contrasts=contrasts)
    results["same_device"] = same_device()
    path = WORK / "diagnostics.json"
    path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print(path)


if __name__ == "__main__":
    main()
