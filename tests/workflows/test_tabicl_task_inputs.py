"""Task-specific counts must describe the examples each learner actually receives."""

import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def profile(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    root = Path(__file__).parents[2]
    paths = ["docs/verification/issue367/tabicl", "scripts/mixture367", "scripts"]
    monkeypatch.setattr(sys, "path", [*(str(root / p) for p in paths), *sys.path])
    return import_module("task_inputs")


def binary() -> SimpleNamespace:
    # Level 34 appears only in the query. A missing value must not create another level.
    return SimpleNamespace(
        task_type="binary",
        classes=("n", "y"),
        context_targets=("n",) * 32 + ("y",),
        features=tuple(SimpleNamespace(kind=k) for k in ("categorical", "continuous")),
        context_count=33,
        query_ids=("q",),
        values=np.array([[i, i % 2] for i in range(34)]),
        tags=np.array([[3, 1]] * 32 + [[0, 1], [3, 1]]),
    )


def test_known_graph_categories_and_explicit_types_stay_separate(profile: ModuleType) -> None:
    view = binary()
    stats = profile.describe(view)
    assert stats["categorical_features"] == stats["known_categories"] == 1
    assert stats["above_32"] == 0
    assert stats["with_missing"] == stats["categorical_with_missing"] == 1
    assert stats["below_10pct"] == stats["categorical_below_20pct"] == 1
    view.tags[-2, 0] = 3
    assert profile.describe(view)["above_32"] == 1
    view.features[0].kind = "continuous"
    view.tags[:, 0] = 1
    stats = profile.describe(view, "NC")
    assert stats["known_categories"] == stats["known_category_tables"] == 1
    assert stats["categorical_tables"] == stats["categorical_below_20pct"] == 0
    for invalid in ("", "N", "C?", "NNN"):
        with pytest.raises(ValueError, match="origin"):
            profile.describe(view, invalid)


def test_same_values_in_compact_and_development_views(profile: ModuleType) -> None:
    view = binary()
    rows = tuple(SimpleNamespace(values=(str(i) if i != 32 else None, i % 2)) for i in range(34))
    other = SimpleNamespace(
        task_type=view.task_type,
        classes=view.classes,
        features=view.features,
        context_targets=view.context_targets,
        context=rows[:-1],
        queries=rows[-1:],
        query_ids=view.query_ids,
    )
    assert profile.describe(view) == profile.describe(other)
    with pytest.raises(ValueError, match="origin"):
        profile.describe(view, "CN")


def test_all_counts_match_witness_even_when_task_labels_are_swapped(profile: ModuleType) -> None:
    groups = {k: profile.describe(binary()) for k in profile.TASKS}
    for task, count in zip(profile.TASKS, (2, 1, 1), strict=True):
        groups[task]["tables"] = count
    totals = profile.totals(groups)
    assert totals["tables"] == 4
    assert totals["binary"] == 2
    assert totals["known_categories"] == 3
    profile.check(groups, {"binary": 2, "regression": 1, "features": 6})
    with pytest.raises(ValueError, match="multiclass"):
        profile.check(groups, {"binary": 1, "multiclass": 2, "features": 6})
    with pytest.raises(ValueError, match="features"):
        profile.check(groups, {"features": 7})
    with pytest.raises(ValueError, match="task"):
        profile.totals({"binary": groups["binary"]})
