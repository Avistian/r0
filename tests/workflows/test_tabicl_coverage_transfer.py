"""Partition a fixed development result without changing its task weights."""

import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    root = Path(__file__).parents[2]
    paths = ["docs/verification/issue367/tabicl", "scripts/mixture367", "scripts"]
    monkeypatch.setattr(sys, "path", [*(str(root / p) for p in paths), *sys.path])
    return import_module("coverage_transfer")


def examples() -> list[dict[str, object]]:
    return [
        dict(task=task, predictors=width, missing=missing)
        for task, width, missing in (
            ("binary", 64, False),
            ("binary", 65, False),
            ("binary", 64, True),
            ("binary", 65, True),
            ("multiclass", 5, False),
            ("regression", 10, False),
        )
    ]


def test_contributions_sum_without_overweighting_frequent_tasks(study: ModuleType) -> None:
    data = examples()
    diff = np.array([[0.1, 0.2, 0.3, 0.4, 0.5, 0.6], [0.2, -0.2, 0.0, 0.0, -0.2, 0.0]])
    result = study.partition(data, diff)
    contributions = result["contributions"]
    assert contributions["missing_wide"]["per_seed"] == pytest.approx([0.4 / 12, 0])
    assert contributions["wide"]["per_seed"] == pytest.approx([0.2 / 12, -0.2 / 12])
    assert contributions["missing"]["per_seed"] == pytest.approx([0.3 / 12, 0])
    assert contributions["complete"]["per_seed"] == pytest.approx(
        [0.1 / 12 + 1.1 / 3, 0.2 / 12 - 0.2 / 3]
    )
    actual = np.sum([a["per_seed"] for a in contributions.values()], axis=0)
    assert actual == pytest.approx(result["all"]["per_seed"])
    assert result["complete_only"]["per_seed"] == pytest.approx([0.4, 0.0])
    assert result["complete_only"]["gain"] == pytest.approx(0.2)


def test_dont_silently_drop_a_task_or_change_group_labels(study: ModuleType) -> None:
    data = examples()
    diff = np.zeros((2, 6))
    with pytest.raises(ValueError, match="paired"):
        study.partition(data, diff[:, :5])
    data[-1]["missing"] = True
    with pytest.raises(ValueError, match="task"):
        study.partition(data, diff)
    data[-1]["missing"] = 0
    with pytest.raises(ValueError, match="descriptor"):
        study.partition(data, diff)
    data[-1]["missing"] = False
    data[-1]["predictors"] = 0
    with pytest.raises(ValueError, match="descriptor"):
        study.partition(data, diff)
