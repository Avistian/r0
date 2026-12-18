"""Local verification for course_replay."""

import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture
def study(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    root = Path(__file__).parents[2]
    paths = [
        "docs/verification/issue367/tabicl",
        "scripts/mixture366",
        "scripts/mixture367",
        "scripts",
    ]
    monkeypatch.setattr(sys, "path", [*(str(root / p) for p in paths), *sys.path])
    return import_module("course_replay")


def _matrix(study: ModuleType, names: tuple[str, ...]) -> bytes:
    errors = import_module("course_errors")
    tasks = ["binary"] * 29 + ["multiclass"] * 7 + ["regression"] * 12
    panel = [dict(task=t, simple=0.5, boosted_tree=0.3, did=99999) for t in tasks]
    ref = [dict(error=0.2, secret="private") for _ in panel]
    actual = {
        (key, letter, 10000): [
            dict(error=0.1 if key == "search" else 0.4, query_ids=["private"]) for _ in panel
        ]
        for key in names
        for letter in "ab"
    }
    return errors.table(panel, ref, actual, names)


def test_one_pair_per_task_without_private_fields(study: ModuleType) -> None:
    data = _matrix(study, study.NAMES)
    assert b"private" not in data
    assert b"99999" not in data
    assert len(data.splitlines()) == 49
    result = study.analyze(data)
    assert len(result["comparisons"]) == 15
    assert result["ranking"][0] == result["choice"] == "search"
    assert result["clear"] is True
    assert result["scores"]["search"]["mean"] == pytest.approx(2 / 3)
    assert result["references"]["released"] == pytest.approx(3 / 7)
    assert result["references"]["tree"] == pytest.approx(0.25)
    assert result["omit"] == {"search": 48}
    assert result["resample"] == {"search": 10000}


def test_incomplete_pairs_and_bad_errors_never_pass(study: ModuleType) -> None:
    data = _matrix(study, ("10000", "search"))
    assert not study.analyze(data)["clear"]
    for raw in (
        data.replace(b"search_b", b"search_a"),
        data.replace(b"0.5", b"-1.25", 1),
        data.replace(b"0.5", b"nan", 1),
        data.replace(b"binary", b"regression", 1),
        data + data.splitlines(keepends=True)[1],
    ):
        with pytest.raises(ValueError, match="incorrect tasks|nonnegative errors|48 rows"):
            study.analyze(raw)


def test_independent_computation_reproduces_the_paired_decision(study: ModuleType) -> None:
    import random

    score = import_module("matched_rank")
    areas = import_module("course_errors")
    rng = random.Random(11)
    tasks = ["binary"] * 29 + ["multiclass"] * 7 + ["regression"] * 12
    panel = [
        dict(
            task=t,
            did=i,
            imbalanced=i < 16,
            predictors=i * 4,
            missing=i < 6,
            categorical=i % 2,
            simple=1.0,
            boosted_tree=0.3,
        )
        for i, t in enumerate(tasks)
    ]
    ref = [dict(error=0.2) for _ in panel]
    actual = {
        (k, letter, 10000): [
            dict(error=rng.uniform(0.1, 0.7) + (0.32 if k == "search" and i >= 36 else 0))
            for i in range(48)
        ]
        for k in score.NAMES
        for letter in "ab"
    }
    raw = {
        name: [
            [(1 - r["error"]) / (1 + r["error"]) for r in actual[name, letter, 10000]]
            for letter in "ab"
        ]
        for name in score.NAMES
    }
    decision = score.rank(panel, raw)
    data = areas.table(panel, ref, actual, score.NAMES)
    result = study.analyze(data)
    report = dict(
        decision=decision,
        references={"tree": {"gain": 7 / 13}, "released": {"gain": 2 / 3}},
    )
    areas.confirm(result, report)
    decision["contrasts"][0]["bonferroni"]["interval"][0] += 0.01
    with pytest.raises(ValueError, match="interval|different"):
        areas.confirm(result, report)
