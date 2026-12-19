"""No peeking at query-level missingness when selecting columns to flag."""

import sys
from collections import Counter
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from r0.modules.episodes import Feature, PredictorView, Row


@pytest.fixture
def study(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    root = Path(__file__).parents[2]
    paths = ["docs/verification/issue367/tabicl", "scripts/mixture367", "scripts"]
    monkeypatch.setattr(sys, "path", [*(str(root / p) for p in paths), *sys.path])
    return import_module("missing_flags")


def example() -> PredictorView:
    features = (
        Feature("c", "categorical"),
        Feature("x", "continuous"),
        Feature("constant", "continuous"),
        Feature("complete", "continuous"),
    )
    labeled = tuple(
        Row(str(i), ("red" if i % 3 else None, None if i % 5 else i, None, i)) for i in range(25)
    )
    query = tuple(
        Row(f"q{i}", (None if i % 3 else "blue", i if i % 2 else None, i, None)) for i in range(13)
    )
    labels = tuple("no" if i % 2 else "yes" for i in range(25))
    return PredictorView("binary", features, labeled, labels, query, ("yes", "no"), "declared")


def test_only_context_varying_flags_are_added(study: ModuleType) -> None:
    base = example()
    result = study.transform(base, 3, shuffle=False)
    assert result.query_ids == base.query_ids
    assert result.context_targets == base.context_targets
    assert result.features[:4] == base.features
    assert [f.kind for f in result.features[4:]] == ["continuous", "continuous"]
    for first, last in zip(
        (*base.context, *base.queries), (*result.context, *result.queries), strict=True
    ):
        assert first.id == last.id
        assert first.values == last.values[:4]
        assert last.values[4:] == tuple(int(x is None) for x in first.values[:2])
    # Other query rows cannot affect a particular aligned prediction input.
    single = study.transform(replace(base, queries=base.queries[:1]), 35, shuffle=False)
    assert single.features == result.features
    assert single.context == result.context
    assert single.queries == result.queries[:1]
    observed = replace(
        base, context=tuple(replace(r, values=("x", 1, None, 0)) for r in base.context)
    )
    assert study.transform(observed, 3, shuffle=False) is observed


def test_placebo_preserves_the_joint_masks_on_each_side_of_the_split(study: ModuleType) -> None:
    view = example()
    aligned = study.transform(view, 3, shuffle=False)
    changed = study.transform(view, 3, shuffle=True)
    assert changed == study.transform(view, 3, shuffle=True)
    assert changed != study.transform(view, 4, shuffle=True)
    assert aligned.context_targets == changed.context_targets
    assert changed.features == aligned.features
    for part in ("context", "queries"):
        a, b = getattr(aligned, part), getattr(changed, part)
        assert [r.id for r in a] == [r.id for r in b]
        assert [r.values[:4] for r in a] == [r.values[:4] for r in b]
        assert Counter(r.values[4:] for r in a) == Counter(r.values[4:] for r in b)
        assert a != b


def test_flag_effect_uses_one_vote_per_missing_dataset_and_keeps_seeds_together(
    study: ModuleType,
) -> None:
    tasks = ["binary"] * 10 + ["multiclass"]
    values = np.asarray([list(range(10)) + [11], list(range(0, -10, -1)) + [0]], dtype=float)
    effect = study.summary(tasks, values)
    assert effect["mean"] == pytest.approx(0.5)
    assert effect["interval"] == pytest.approx([0.5, 0.5])
    assert effect["binary"] == pytest.approx([4.5, -4.5])
    with pytest.raises(ValueError, match="subset"):
        study.summary(tasks[:-1], values[:, :-1])
    with pytest.raises(ValueError, match="subset"):
        study.summary(tasks, values[:, :-1])
    values[0, -1] = np.nan
    with pytest.raises(ValueError, match="subset"):
        study.summary(tasks, values)
