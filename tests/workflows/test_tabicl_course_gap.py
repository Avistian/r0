"""Local verification for course_gap."""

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
    return import_module("course_gap")


def _panel(study: ModuleType, incomplete: bool = False) -> bytes:
    names = study.replay.NAMES[:-1] if incomplete else study.replay.NAMES
    columns = [f"{k}_{j}" for k in names for j in "ab"]
    rows = [",".join(["number", "task", "constant", "tree", "released", *columns])]
    for i, t in enumerate(["binary"] * 29 + ["multiclass"] * 7 + ["regression"] * 12):
        loss = dict.fromkeys(columns, 1.0)
        if t == "binary":
            best = "typed" if i < 15 else "blend"
            loss[f"{best}_a"] = loss[f"{best}_b"] = 0.25
        if t == "multiclass":
            loss["pair_a"] = loss["pair_b"] = 1 / 3
        if t == "regression":
            loss["more_a"] = 0.0
        loss["search_a"] = loss["search_b"] = 0.6
        line = [str(i + 1), t, "1", "0.6", "0.25", *(str(loss[k]) for k in columns)]
        rows.append(",".join(line))
    return ("\n".join(rows) + "\n").encode()


def test_choosing_on_query_answers_is_an_upper_bound(study: ModuleType) -> None:
    from hashlib import sha256

    data = _panel(study)
    result = study.analyze(data, sha256(data).hexdigest())
    assert result["diagnostic_only"]
    assert result["best_fixed"] == "search"
    assert result["fixed_score"] == pytest.approx(0.25)
    upper = result["hindsight"]
    assert upper["task"]["macro"] == pytest.approx((0.6 * 15 / 29 + 0.5 + 0.5) / 3)
    assert upper["dataset"]["macro"] == pytest.approx((0.6 + 0.5 + 0.5) / 3)
    assert upper["dataset_seed"]["macro"] == pytest.approx((0.6 + 0.5 + 1) / 3)
    assert upper["dataset"]["delta"]["released"] == pytest.approx(-1 / 15)
    assert upper["dataset_seed"]["delta"]["released"] == pytest.approx(0.1)
    assert upper["dataset"]["below"]["released"] == 19
    assert upper["dataset_seed"]["below"]["released"] == 7


def test_paired_contrasts_preserve_both_seeds_and_task_weights(study: ModuleType) -> None:
    from hashlib import sha256

    data = _panel(study)
    result = study.analyze(data, sha256(data).hexdigest())
    assert result["family_size"] == 12
    contrasts = result["comparisons"]
    row = contrasts["more"]["released"]
    assert row["seeds"] == pytest.approx([1 / 3 - 0.6, -0.6])
    assert row["task"] == pytest.approx(dict(binary=-0.6, multiclass=-0.6, regression=-0.1))
    assert row["interval"] == pytest.approx([1 / 6 - 0.6] * 2)
    assert row["simultaneous"] == pytest.approx(row["interval"])
    varying = contrasts["typed"]["tree"]
    assert varying["wins_both"] == 15
    lower, upper = varying["simultaneous"]
    assert lower < varying["interval"][0] < varying["mean"] < varying["interval"][1] < upper
    assert contrasts["search"]["tree"]["simultaneous"] == pytest.approx([0.0, 0.0])
    assert contrasts["search"]["tree"]["wins_both"] == 0


def test_no_comparison_with_wrong_digest_or_partial_pairs(study: ModuleType) -> None:
    from hashlib import sha256

    data = _panel(study, incomplete=True)
    with pytest.raises(ValueError, match="digest"):
        study.analyze(data, "0" * 64)
    with pytest.raises(ValueError, match="six"):
        study.analyze(data, sha256(data).hexdigest())
