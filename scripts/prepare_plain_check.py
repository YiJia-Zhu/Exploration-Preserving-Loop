"""Freeze a single independent BBH follow-up using the same pinned public inputs."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import sys

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.prepare_nonthinking import EXAMPLES, normal, question
from scripts.prepare_ragged_bbh import (
    DEFAULT_CACHE_DIR, DEFAULT_FRONTIER_DIR, DATASET_REVISION, PROMPT_REVISION,
    SEED, TASKS, build_task, write_frozen,
)


def freeze(work):
    data = work / "data"
    cache = DEFAULT_CACHE_DIR / "BBH"
    manifest = json.loads((DEFAULT_FRONTIER_DIR / "manifest.json").read_text())
    original = list(map(json.loads, (data / "bbh.jsonl").open()))
    primary = {q["id"]: q["prompt_sha256"] for q in original}
    assert len(primary) == len(original) == 135
    forbidden = {normal(q["problem"]) for q in original}
    for suite in ("dev", "math", "gsm", "dapo"):
        forbidden.update(normal(q["problem"]) for q in map(json.loads, (data / (suite + ".jsonl")).open()))
    forbidden.update(normal(q) for q in re.findall(r"^Q: (.*)$", EXAMPLES, re.M))
    sources = {}
    for task, evidence in zip(TASKS, manifest["tasks"], strict=True):
        pinned, actual = build_task(task, cache)
        assert actual == evidence
        assert all(primary[q["id"]] == q["prompt_sha256"] for q in pinned)
        prefix = pinned[0]["prompt"].rsplit("\n\nQ: ", 1)[0]
        demos = re.findall(r"(?:^|\n)Q: (.*?)\nA:", prefix, re.S)
        assert len(demos) == 3
        forbidden.update(map(normal, demos))
        path = cache / DATASET_REVISION / task / "test-00000-of-00001.parquet"
        sources[task] = (prefix, pq.read_table(path, columns=["input", "target"]).to_pylist())
    results, indices = [], {}
    for task in TASKS:
        prefix, rows = sources[task]
        eligible = {}
        for i, row in enumerate(rows):
            q = normal(row["input"])
            if q and q not in forbidden and f"{task}/{i}" not in primary:
                eligible.setdefault(q, i)
        selected = sorted(random.Random(SEED).sample(list(eligible.values()), 10))
        indices[task] = selected
        for i in selected:
            problem, answer = rows[i]["input"].strip(), rows[i]["target"].strip()
            assert answer and normal(problem) not in forbidden
            forbidden.add(normal(problem))
            prompt = f"{prefix}\n\nQ: {problem}\nA: Let's think step by step."
            results.append(question(f"{task}/{i}", problem, answer, task, prompt))
    assert Counter(x["task"] for x in results) == dict.fromkeys(TASKS, 10)
    assert len({q["prompt_sha256"] for q in results} | set(primary.values())) == 405
    body = "".join(json.dumps(q, ensure_ascii=False) + "\n" for q in results).encode()
    plan = dict(dataset_revision=DATASET_REVISION, prompt_revision=PROMPT_REVISION,
                primary_sha256=hashlib.sha256((data / "bbh.jsonl").read_bytes()).hexdigest(),
                sha256=hashlib.sha256(body).hexdigest(), questions=270, samples=4,
                labels=["base", "s48"], mode="r20", seed=SEED, per_task_indices=indices,
                method="Random(1234) per task on ordered unique eligible inputs after exclusions")
    write_frozen(data / "bbh270.jsonl", body)
    write_frozen(data / "bbh270_manifest.json", (json.dumps(plan, indent=2) + "\n").encode())
    print(len(results), plan["sha256"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("work", type=Path)
    freeze(cli.parse_args().work)
