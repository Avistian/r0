"""The local feature and context checks change only the intended prediction inputs."""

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
    return import_module("feature_use")


def example() -> PredictorView:
    features = (
        Feature("left", "categorical"),
        Feature("middle", "continuous"),
        Feature("right", "categorical"),
    )
    source = tuple(Row(str(i), ("a", i, str(i % 3))) for i in range(3072))
    query = tuple(Row(f"q{i}", (None if i % 4 == 0 else str(i), i, str(i + 10))) for i in range(24))
    targets = tuple("a" if i < 21 else "b" for i in range(3072))
    return PredictorView("binary", features, source, targets, query, ("a", "b"), "declared")


def test_only_categorical_values_move_including_missing(study: ModuleType) -> None:
    base = example()
    moved = study.permute(base, 4)
    assert moved == study.permute(base, 4)
    assert moved != study.permute(base, 5)
    assert moved.queries != base.queries
    assert moved.query_ids == base.query_ids
    assert replace(moved, queries=base.queries) == base
    counts = Counter((r.values[0], r.values[2]) for r in base.queries)
    assert Counter((r.values[0], r.values[2]) for r in moved.queries) == counts
    assert [r.values[1] for r in moved.queries] == list(range(24))
    numbers = replace(
        base,
        features=(base.features[1],),
        context=tuple(Row(q.id, (q.values[1],)) for q in base.context),
        queries=tuple(Row(q.id, (q.values[1],)) for q in base.queries),
    )
    assert study.permute(numbers, 1) is numbers


def test_reducing_context_keeps_all_queries_and_correctly_paired_labels(study: ModuleType) -> None:
    base = example()
    limited = study.reduce_context(base)
    assert limited == study.reduce_context(base)
    assert limited.context_count == 768
    assert replace(limited, context=base.context, context_targets=base.context_targets) == base
    assert limited.context_targets.count("a") in (5, 6)
    indices = [int(q.id) for q in limited.context]
    assert indices == sorted(set(indices))
    assert tuple(base.context_targets[j] for j in indices) == limited.context_targets
    alternate = replace(base, queries=base.queries[::-1])
    assert study.reduce_context(alternate).context == limited.context
    assert study.reduce_context(limited) is limited


def test_paired_estimate_keeps_seeds_together_and_weights_every_dataset_once(
    study: ModuleType,
) -> None:
    tasks = ["binary", "binary", "multiclass", "regression"]
    values = np.array([[0.1, 0.2, 0.3, 0.4], [0.5, 0.4, 0.3, 0.2]])
    result = study.summary(tasks, values)
    assert result["datasets"] == 4
    assert result["mean"] == pytest.approx(0.3)
    assert result["per_seed"] == pytest.approx([0.25, 0.35])
    assert result["interval"] == pytest.approx([0.3, 0.3])
    unequal = study.summary(tasks, np.array([[0, 0, 0.1, 0.1]]))
    assert unequal["mean"] == pytest.approx(0.05)
    with pytest.raises(ValueError, match="matched"):
        study.summary(tasks, values[:, :3])


def test_effect_keeps_the_same_queries_and_computes_a_paired_change_in_drop(
    study: ModuleType,
) -> None:
    def scores(drop: float) -> dict[str, np.ndarray]:
        return {
            "original": np.array([0.5, 0.6, 0.7, 0.8]),
            "categories": np.array([0.5 - drop, 0.6, 0.7 - drop, 0.8 - drop]),
        }

    models = {
        "released": ["released"],
        "paper-v2-10000": ["a", "b"],
        "paper-v2-typed": ["ta", "tb"],
    }
    data = dict(
        released=scores(0.1), a=scores(0.03), b=scores(0.01), ta=scores(0.01), tb=scores(0.04)
    )
    result = study.contrast(
        data,
        [True, False, True, True],
        "categories",
        models,
        ["binary", "multiclass", "regression"],
    )
    effects = result["difference_in_drop_against_control"]
    assert effects["released"]["per_seed"] == pytest.approx([0.07, 0.09])
    assert effects["paper-v2-typed"]["per_seed"] == pytest.approx([-0.02, 0.03])
    assert effects["paper-v2-typed"]["positive_all"] == 0


def test_context_subset_rejects_an_unobserved_class(study: ModuleType) -> None:
    base = example()
    novel = replace(base, task_type="multiclass", classes=("a", "b", "c"))
    with pytest.raises(ValueError, match="vocabulary"):
        study.reduce_context(novel)
