"""Question-level resampling and measured budget comparisons."""
import numpy as np

from scripts.analysis.report_plain import difference, draws, measurements, strongest


def test_question_resampling_is_stratified():
    tasks = np.repeat(np.arange(27), 5)
    w = draws(tasks, "bbh")
    assert w.shape == (10001, 135)
    assert np.all(w[0] == 1)
    assert np.all(w.reshape(len(w), 27, 5).sum(axis=2) == 5)
    assert np.array_equal(w, draws(tasks, "bbh"))
    independent = draws(np.repeat(np.arange(27), 10), "bbh270")
    assert independent.shape == (10001, 270)
    assert np.all(independent.reshape(len(independent), 27, 10).sum(axis=2) == 10)


def test_depth_is_recomputed_on_paired_resamples():
    w = np.array([[1, 1], [2, 0], [0, 2]])
    data = np.array([[25, 100, 4, 1, 20], [0, 0, 9, 9, 60]])
    student = measurements(w, data)
    assert np.allclose(student["depth"], [1.3, 4, 1])
    assert np.allclose(student["p1"], [12.5, 25, 0])
    assert np.allclose(student["p4"], [50, 100, 0])
    assert np.allclose(student["cost"], [40, 20, 60])
    baseline = measurements(w, data - [0, 0, 0, 0, 10])
    delta = difference(student, baseline, "bbh")
    assert delta["cost"] == [10, 10, 10]
    assert delta["depth"] == [0, 0, 0]
    assert "p4" not in difference(student, baseline, "math")


def test_strongest_measured_point_under_each_budget():
    def point(depth, cost, accuracy):
        return {"depth": [depth], "cost": [cost], "p1": [accuracy]}
    base = {"a": point(2, 2000, 40), "b": point(1.8, 3200, 50), "c": point(3, 1700, 70)}
    student = point(2, 2000, 60)
    assert strongest(base, student, "depth") == "b"
    assert strongest(base, student, "cost") == "c"
    assert strongest(base, point(1.79, 9999, 100), "depth") is None
    assert strongest({"a": base["a"]}, student, "depth") == "a"
