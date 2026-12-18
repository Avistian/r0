"""Local verification for course_rows."""

import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Any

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
    return import_module("course_rows")


def example(k: int = 0) -> tuple[dict[str, Any], dict[str, Any]]:
    view = dict(
        task_type="binary",
        features=[dict(name="soil", kind="categorical"), dict(name="hours", kind="continuous")],
        classes=["ripe", "green"],
        class_provenance="declared",
        context=[
            dict(id=f"a{k}", values=["wet", 11.5]),
            dict(id=f"b{k}", values=[None, 3]),
        ],
        context_targets=["green", "ripe"],
        queries=[dict(id=f"x{k}", values=["dry", 5]), dict(id=f"y{k}", values=["wet", None])],
    )
    return view, dict(query_ids=[f"x{k}", f"y{k}"], query_targets=["ripe", "green"])


def test_typed_missing_and_unseen_probe(study: ModuleType) -> None:
    report = study.inspect([example(k) for k in range(4)], context=2, queries=2)
    assert report["rows"] == 16
    assert report["width"] == 2
    assert report["categorical"] == 1
    assert report["missing_cells"] == 8
    assert report["queries_with_unseen_levels"] == 4


@pytest.mark.parametrize("bad", ["repeated", "leak", "order", "type", "answer", "length", "class"])
def test_corrupt_window_rejected(study: ModuleType, bad: str) -> None:
    views = [example(k) for k in range(4)]
    row, key = views[2]
    if bad == "repeated":
        row["context"][1]["id"] = views[0][0]["queries"][0]["id"]
    elif bad == "leak":
        row["queries"][0]["target"] = "green"
    elif bad == "order":
        key["query_ids"].reverse()
    elif bad == "type":
        row["queries"][0]["values"][0] = 2
    elif bad == "answer":
        key["query_targets"][0] = "unknown"
    elif bad == "length":
        row["context_targets"].pop()
    else:
        row["classes"].reverse()
    reason = {
        "repeated": "row reused",
        "leak": "unlabeled",
        "order": "separate answer key",
        "type": "expected category text",
        "answer": "unexpected task or target",
        "length": "separate answer key",
        "class": "label order changed",
    }
    with pytest.raises(ValueError, match=reason[bad]):
        study.inspect(views, context=2, queries=2)


def test_predictions_require_exact_ids_and_class_order(study: ModuleType) -> None:
    view, key = example()
    output = dict(
        query_ids=["x0", "y0"],
        classes=["ripe", "green"],
        probabilities=[[0.8, 0.2], [0.2, 0.8]],
        predictions=["ripe", "green"],
    )
    report = study.score(view, key, output)
    assert report["constant"] == 0.5
    assert report["model"] == pytest.approx(0.08)
    assert report["skill"] == pytest.approx(21 / 29)
    for invalid in (
        dict(query_ids=["y0", "x0"]),
        dict(classes=["green", "ripe"]),
        dict(probabilities=[[0.9, 0.2]] * 2),
        dict(probabilities=[[float("nan"), 0.2]] * 2),
    ):
        with pytest.raises(ValueError, match="different queries or classes|invalid probability"):
            study.score(view, key, {**output, **invalid})


def test_regression_uses_context_mean_and_rmse(study: ModuleType) -> None:
    view, key = example()
    view.update(task_type="regression", classes=[], class_provenance=None, context_targets=[1, 3])
    key["query_targets"] = [5, 6]
    output = dict(query_ids=["x0", "y0"], predictions=[2, 2])
    report = study.score(view, key, output)
    assert report["constant"] == report["model"] == pytest.approx(12.5**0.5)
    assert report["skill"] == 0
    with pytest.raises(ValueError, match="invalid target prediction"):
        study.score(view, key, dict(output, predictions=[2, float("inf")]))
