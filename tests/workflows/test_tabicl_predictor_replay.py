"""Local verification for predictor_replay."""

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
    return import_module("predictor_replay")


def test_classification_requires_the_right_order_and_every_probability(study: ModuleType):
    expected = dict(query_ids=["a", "b"], classes=["n", "y"], values=[[0.4, 0.6], [0.8, 0.2]])
    actual = dict(
        query_ids=["a", "b"],
        classes=["n", "y"],
        probabilities=expected["values"],
        predictions=["y", "n"],
    )
    study.check(actual, expected)
    for change in (
        dict(query_ids=["b", "a"]),
        dict(classes=["y", "n"]),
        dict(predictions=["n", "y"]),
        dict(probabilities=[[0.400001, 0.599999], [0.8, 0.2]]),
        dict(probabilities=[[0.4, 0.6]]),
    ):
        with pytest.raises(ValueError, match="different"):
            study.check({**actual, **change}, expected)


def test_offline_replay_accepts_only_registered_followups(
    study: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    registered = {"v2-search-a": "v2-10000-a", "v2-search-repeat-b": "v2-10000-b"}
    monkeypatch.setattr(import_module("mixture367.typed_remote"), "BASES", registered)
    assert set(study.choices()) == {"10000", "search"}
    registered["v2-search-repeat-a"] = "v2-10000-a"
    assert set(study.choices()) == {"10000", "search", "search-repeat"}


def test_same_point_prediction_with_wrong_interval_fails(study: ModuleType):
    row = list(range(999))
    expected = dict(query_ids=["q"], classes=[], values=[499.0], bounds=[[49.0, 949.0]])
    levels = [i / 1000 for i in range(1, 1000)]
    actual = dict(query_ids=["q"], predictions=[499.0], levels=levels, quantiles=[row])
    study.check(actual, expected)
    for change in (
        dict(levels=levels[:-1]),
        dict(predictions=[500.0]),
        dict(quantiles=[row[1:] + [999]]),
        dict(quantiles=[row[:-1]]),
    ):
        with pytest.raises(ValueError, match="different"):
            study.check({**actual, **change}, expected)


def test_send_only_inference_fields_to_the_predictor(study: ModuleType):
    from dataclasses import dataclass

    @dataclass
    class Extra:
        context_targets: list[str]
        queries: list[str]
        query_targets: list[str]

    with pytest.raises(ValueError, match="inference fields"):
        study.encode(Extra(["a"], ["b"], ["secret"]))
