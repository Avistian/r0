"""Repeating the dataset bootstrap checks numerical stability without changing the decision."""

import csv
import io
import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    src = Path(__file__).parents[2] / "docs/verification/issue367/tabicl"
    monkeypatch.setattr(sys, "path", [str(src), *sys.path])
    return import_module("course_precision")


def test_match_the_registered_draws_and_preserve_correlations(study: ModuleType) -> None:
    tasks = np.array(["binary"] * 29 + ["multiclass"] * 7 + ["regression"] * 12)
    cases = np.arange(48, dtype=float) / 100
    scores = np.column_stack([cases, cases + 0.125, cases + 0.125])
    actual = study.sample(tasks, scores, np.random.default_rng(36709), 10000)
    _, registered = study.replay.replicates(tasks, scores)
    np.testing.assert_allclose(actual, registered.mean(1), rtol=0, atol=1e-14)
    np.testing.assert_allclose(actual[:, 1] - actual[:, 0], 0.125, rtol=0, atol=1e-14)
    np.testing.assert_array_equal(actual[:, 1], actual[:, 2])


def test_a_positive_tail_cannot_make_up_for_a_negative_seed(study: ModuleType) -> None:
    stream = io.StringIO()
    writer = csv.writer(stream)
    names = study.replay.NAMES
    columns = [n + "_" + k for n in names for k in "ab"]
    writer.writerow(["number", "task", "constant", "tree", "released", *columns])
    i = 0
    for task, count in study.replay.TASKS.items():
        for _ in range(count):
            i += 1
            writer.writerow([i, task, 1, 1, 1, *[1] * 10, 0.2, 1.1])
    raw = stream.getvalue().encode()
    report = study.audit(raw, blocks=2)
    assert len(report["contrasts"]) == 15
    assert report["draws"] == 20000
    assert report["choice"] == "search"
    assert not report["registered_clear"]
    row = next(x for x in report["contrasts"] if x["higher"] == "search" and x["lower"] == "10000")
    assert row["simultaneous"][0] > 0
    assert not row["both_seeds"]
    assert row["blocks_above_zero"] == 2
    assert not report["diagnostic_clear"]
    assert study.audit(raw, blocks=2) == report
    with pytest.raises(ValueError, match="six"):
        study.audit(raw.replace(b"search_b", b"unknown_b"), blocks=2)


def test_lattice_encloses_the_exact_small_distribution(study: ModuleType) -> None:
    tasks = np.array(["binary", "binary", "multiclass", "regression", "regression"])
    margins = np.array([-0.11, 0.07, 0.01, -0.05, 0.25])
    # Each two-dataset stratum has four equiprobable ordered bootstrap samples.
    exact = np.sort(
        [
            (x + y + 0.02 + u + v) / 6
            for x in margins[:2]
            for y in margins[:2]
            for u in margins[-2:]
            for v in margins[-2:]
        ]
    )
    for p in (0.001, 0.4, 0.95):
        lo, hi = study.lower_bracket(tasks, margins, p, 16384)
        assert lo <= exact[int(len(exact) * p)] <= hi
        assert hi - lo < 0.0001
    assert study.lower_bracket(tasks, margins * 0, 0.3) == [0, 0]
