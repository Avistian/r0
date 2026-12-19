"""Checks for the independent, noisy, paired-context development panel."""

import sys
from collections import Counter
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from statistics import fmean, pstdev
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
panel = import_module("mixture367.tabicl_stress")


def test_nested_queries_and_imbalanced_class_support() -> None:
    keys = panel.schedule()
    assert len(set(keys)) == len(keys) == 168
    assert Counter(f for _, f, _ in keys) == dict.fromkeys(panel.FAMILIES, 24)
    assert Counter(t for t, _, _ in keys) == dict.fromkeys(panel.TASKS, 56)
    for task, family, i in keys:
        small, large, y = panel.example(task, family, i)
        assert len(y) == len(large.queries) == 128
        assert len(large.features) == (12, 24, 48, 96)[i % 4]
        assert large.context_count == 768
        assert small.context_count == 192
        assert small == replace(
            large, context=large.context[:192], context_targets=large.context_targets[:192]
        )
        assert set(large.query_ids).isdisjoint(r.id for r in large.context)
        if small.classes:
            assert set(small.context_targets) == set(small.classes)
            assert set(y).issubset(small.classes)
        if task == "binary" and i >= 4:
            assert 0.05 < min(Counter[str](small.context_targets).values()) / 192 < 0.17
        if not i:
            assert (small, large, y) == panel.example(task, family, i)


def test_constant_errors_use_same_units_in_both_regression_windows() -> None:
    short, long, y = panel.example("regression", "tails", 7)
    for v in short, long:
        mse = fmean((fmean(v.context_targets) - t) ** 2 for t in y)
        assert panel.constant(v, y, pstdev(long.context_targets)) == pytest.approx(
            mse**0.5 / pstdev(long.context_targets)
        )
    _, long, y = panel.example("binary", "tree", 0)
    p = long.context_targets.count("1") / 768
    assert panel.constant(long, y, 1) == pytest.approx(fmean(2 * (int(t) - p) ** 2 for t in y))


@pytest.mark.parametrize(
    ("task", "family", "draw"),
    [
        ("regression", "dense", 0),
        ("multiclass", "masked", 5),
        ("binary", "rare", 6),
        ("binary", "tree", 4),
        ("regression", "clusters", 1),
        ("multiclass", "tails", 2),
        ("binary", "null", 7),
    ],
)
def test_extra_support_never_replaces_any_existing_label_or_query(
    task: str, family: str, draw: int
) -> None:
    short, first, questions = panel.example(task, family, draw)
    previous = first
    for chunks in (2, 4):
        early, extended, targets = panel.example(task, family, draw, blocks=chunks)
        assert short == early
        assert targets == questions
        assert extended.context_count == chunks * 768
        assert len({r.id for r in extended.context}) == chunks * 768
        assert set(extended.query_ids).isdisjoint(r.id for r in extended.context)
        n = previous.context_count
        assert previous == replace(
            extended, context=extended.context[:n], context_targets=extended.context_targets[:n]
        )
        assert first.context != extended.context[n : n + 768]
        assert any(
            a.values != b.values
            for a, b in zip(first.context, extended.context[n : n + 768], strict=True)
        )
        previous = extended
    assert previous == panel.example(task, family, draw, blocks=4)[1]


@pytest.mark.parametrize("blocks", [0, True, 2.0, 3, 5])
def test_reject_undeclared_sizes(blocks: object) -> None:
    with pytest.raises(ValueError, match="support"):
        panel.example("binary", "tree", 0, blocks=blocks)


def test_tree_and_prediction_order() -> None:
    row = panel.measure(None, ("multiclass", "masked", 0))
    assert 0 <= row["short"] <= 2
    assert 0 <= row["long"] <= 2

    def misaligned(view: Any) -> Any:
        return replace(view, queries=view.queries[::-1])

    with pytest.raises(ValueError, match="order"):
        panel.measure(misaligned, ("regression", "rare", 2))


def test_exclude_null_tasks_and_refuse_changed_data() -> None:
    rows = [
        dict(
            task=t,
            family=f,
            draw=i,
            identity=str(k),
            short=1.0,
            long=1.0 if f == "null" else 0.0,
            short_constant=1.0,
            long_constant=1.0,
        )
        for k, (t, f, i) in enumerate(panel.schedule())
    ]
    summary = panel.summarize(rows)
    assert summary["short"]["macro"] == 0
    assert summary["long"]["macro"] == 1
    assert summary["long"]["null"] == 0
    with pytest.raises(ValueError, match="distinct"):
        panel.summarize(rows[1:])
    rows[-1]["identity"] = rows[0]["identity"]
    with pytest.raises(ValueError, match="distinct"):
        panel.summarize(rows)
    with pytest.raises(ValueError, match="outside noisy panel"):
        panel.example("binary", "rare", -1)
