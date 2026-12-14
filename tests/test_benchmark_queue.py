"""Preserve per-question seed assignment when workers join a running suite."""
import json
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

from scripts import evaluate_benchmark_suite as suite


def test_late_worker_resume(tmp_path):
    joined = Event()

    class Actor:
        runtime = {"kv_layout": "last_exited"}

        def __init__(self, device):
            self.device = device

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def iter_responses(self, requests):
            for index, request in enumerate(requests):
                if self.device == "a" and index == 1:
                    assert joined.wait(4)
                if self.device == "b":
                    joined.set()
                yield index, dict(token_ids=[request["seed"]], exit_depths=[4],
                                  executed_token_loops=4, finish_reason="stop"), .01

    questions = {"q": dict(benchmark="test", encoded=[1])}
    jobs = {("q", i): 42+i for i in range(40)}
    pending = [key for key in jobs if key[1] % 5]
    settings = dict(max_model_len=4096, dtype="float32", max_new_tokens=5,
                    exit_threshold=.1, temperature=1., top_p=.7)
    out = tmp_path/"responses.jsonl"
    tok = SimpleNamespace(decode=lambda tokens, **kwargs: str(tokens[0]))
    clock = iter([0, 0, 0, 0, *range(35, 10000, 35)])
    with patch.object(suite, "time", SimpleNamespace(monotonic=lambda: next(clock))), \
            patch("ep_loop.fastpath.rlt_actor.RltActor.from_release",
                  side_effect=lambda path, gpu, *args, **kwargs: Actor(gpu)):
        suite.evaluate_ragged(jobs, questions, pending, out, [dict(index="0", uuid="a")],
                              settings, Path("."), tok, False, grow_to=2,
                              claim_idle=lambda count: [dict(index="1", uuid="b")])
    rows = list(map(json.loads, out.read_text().splitlines()))
    assert len(rows) == len(pending)
    assert {r["gpu"] for r in rows} == {"0", "1"}
    assert {(r["id"],r["sample"]): r["sampling_seed"] for r in rows} == {k: jobs[k] for k in pending}
    assert all(r["token_ids"] == [r["sampling_seed"]] for r in rows)


def test_benchmark_limits_on_resume(tmp_path):
    import pytest

    settings = dict(max_new_tokens=16384, max_new_tokens_by_benchmark=suite.BENCHMARK_LIMITS)
    assert {k for k, v in suite.BENCHMARK_LIMITS.items() if v == 8192} == {"HumanEval", "MATH-500"}
    assert sum(v == 16384 for v in suite.BENCHMARK_LIMITS.values()) == 7
    assert suite.generation_limit(dict(max_new_tokens=8192), "AMC23") == 8192
    jobs = {("q", 0): 123}
    path = tmp_path / "responses.jsonl"
    for name in ("AIME2025", "AMC23", "HumanEval", "MATH-500"):
        questions = {"q": dict(benchmark=name)}
        limit = suite.BENCHMARK_LIMITS[name]
        for length in (limit, limit+1):
            row = dict(id="q", sample=0, benchmark=name, token_ids=[1]*length,
                       response_tokens=length, sampling_seed=123)
            path.write_text(json.dumps(row)+"\n")
            if length == limit:
                assert suite.completed_responses(path, jobs, settings, questions)[("q", 0)] == row
            else:
                with pytest.raises(ValueError, match="Invalid generation length"):
                    suite.completed_responses(path, jobs, settings, questions)
