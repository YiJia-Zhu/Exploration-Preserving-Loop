"""Preserve per-question seed assignment when workers join a running suite."""
import json
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from scripts import evaluate_benchmark_suite as suite


@pytest.mark.parametrize("busy", [False, True])
def test_late_worker_resume(tmp_path, busy):
    joined = Event()
    released = []

    class Actor:
        def __init__(self, device):
            self.device = device
            self.runtime = dict(kv_layout="last_exited", kv_block_size=64, kv_storage_depths=4,
                                kv_tokens=7104 if device=="busy" else 78848)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def iter_responses(self, requests):
            assert self.device != "busy"
            for index, request in enumerate(requests):
                if self.device == "a" and index == 1:
                    assert joined.wait(4)
                if self.device == "b":
                    joined.set()
                yield index, dict(token_ids=[request["seed"]], exit_depths=[4],
                                  executed_token_loops=4, finish_reason="stop"), .01

    questions = {"q": dict(benchmark="test", encoded=[1]*2963)}
    jobs = {("q", i): 42+i for i in range(40)}
    pending = [key for key in jobs if key[1] % 5]
    settings = dict(max_model_len=19347, dtype="float32", max_new_tokens=16384,
                    exit_threshold=.1, temperature=1., top_p=.7)
    out = tmp_path/"responses.jsonl"
    tok = SimpleNamespace(decode=lambda tokens, **kwargs: str(tokens[0]))
    clock = iter([0, 0, 0, 0, *range(35, 10000, 35)])
    def claim_idle(count):
        assert count == 1
        if busy and not released:
            return [dict(index="2", uuid="busy")]
        return [dict(index="1", uuid="b")]

    with patch.object(suite, "time", SimpleNamespace(monotonic=lambda: next(clock))), \
            patch("ep_loop.fastpath.rlt_actor.RltActor.from_release",
                  side_effect=lambda path, gpu, *args, **kwargs: Actor(gpu)):
        suite.evaluate_ragged(jobs, questions, pending, out, [dict(index="0", uuid="a")],
                              settings, Path("."), tok, False, grow_to=2,
                              claim_idle=claim_idle, release_idle=released.append)
    assert released == (["2"] if busy else [])
    rows = list(map(json.loads, out.read_text().splitlines()))
    assert len(rows) == len(pending)
    assert {r["gpu"] for r in rows} == {"0", "1"}
    assert {(r["id"],r["sample"]): r["sampling_seed"] for r in rows} == {k: jobs[k] for k in pending}
    assert all(r["token_ids"] == [r["sampling_seed"]] for r in rows)


def test_benchmark_limits_on_resume(tmp_path):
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


def test_saved_dynamic_prefix_keeps_tokens_depths_and_stop_boundary():
    from ep_loop.fastpath.rlt_server import install_prefix_replay, install_repetition_stop

    scheduler = SimpleNamespace(_should_exit=lambda r: r.loops_done == 3)

    def record(request, token, depth):
        request.generated_token_ids.append(token)
        request.exit_depths.append(depth)
        return False

    scheduler._record_token = record
    request = SimpleNamespace(request_id="0", input_token_tensor=None,
                              generated_token_ids=[], exit_depths=[])
    install_repetition_stop(scheduler, {"0": 0})
    depths = [4, 2, 1, 3, 2, 4, 1]
    install_prefix_replay(scheduler, {"0": dict(tokens=[45]*7, depths=depths)})
    for i, depth in enumerate(depths + [3]):
        for d in range(1, depth+1):
            request.loops_done = d
            assert scheduler._should_exit(request) == (d == depth)
        assert scheduler._record_token(request, 12 if i < 7 else 45, depth) == (i == 7)
    assert request.exit_depths == depths + [3]
    assert request.generated_token_ids == [45]*8
    assert request.finish_reason.value == "repetition"


def test_source_must_match_checkpoint_and_protocol(tmp_path):
    import pytest

    settings = dict(max_new_tokens=16384, max_model_len=16484, max_prompt_tokens=100,
                    max_new_tokens_by_benchmark=suite.BENCHMARK_LIMITS,
                    checkpoint_sha256={"weights": "abc"}, exit_threshold=.1)
    source = dict(settings, max_new_tokens=8192, max_model_len=9216)
    source.pop("max_new_tokens_by_benchmark")
    (tmp_path/"settings.json").write_text(json.dumps(source))
    row = dict(id="q", sample=0, benchmark="AMC23", token_ids=[1, 2, 3], response_tokens=3,
               sampling_seed=123, max_loops=4, finish_reason="stop", exit_depths=[4, 2, 3],
               executed_token_loops=405)
    (tmp_path/"responses.jsonl").write_text(json.dumps(row)+"\n")
    jobs = {("q", 0): 123}
    questions = {"q": dict(benchmark="AMC23", encoded=[1]*100)}
    for change in [dict(exit_threshold=.4), dict(checkpoint_sha256={"weights": "def"})]:
        with pytest.raises(ValueError, match="Source settings"):
            suite.prior_responses(tmp_path, dict(settings, **change), questions, jobs)
    assert suite.prior_responses(tmp_path, settings, questions, jobs) == {("q", 0): row}
    assert settings["source_responses_sha256"] == suite.file_digest(tmp_path/"responses.jsonl")
