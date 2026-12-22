"""A change in query order or model identity invalidates the historical comparison."""

import sys
from importlib import import_module
from typing import Any

import pytest


@pytest.fixture
def released(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(
        sys,
        "path",
        [
            "docs/verification/rehearsal/rising",
            "docs/verification/issue367/tabicl",
            "scripts",
            "scripts/mixture366",
            "scripts/mixture367",
            *sys.path,
        ],
    )
    return import_module("released_eval")


def test_only_the_last_frozen_weights_can_be_compared(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "path", ["docs/verification/rehearsal/rising", *sys.path])
    released = import_module("reference_export")
    point = dict(
        stage="C",
        tables="1000000",
        stage_tables="2400",
        weights_sha256="b" * 64,
        snapshot_sha256="a" * 64,
    )
    assert released.endpoint("control", point) == dict(
        arm="control", weights="b" * 64, snapshot="a" * 64, tables=1000000
    )
    assert released.endpoint("rising", dict(point, stage_tables="30000"))["arm"] == "rising"
    for bad in (
        dict(stage="B"),
        dict(stage_tables="30000"),
        dict(tables="999999"),
        dict(snapshot_sha256="a" * 63),
        dict(weights_sha256="X" * 64),
    ):
        with pytest.raises(ValueError, match="need the verified final C checkpoint"):
            released.endpoint("control", {**point, **bad})


def test_each_query_and_class_must_be_in_the_original_order(released: Any) -> None:
    base = dict(
        task="binary",
        source_sha256="c" * 64,
        split_sha256="d" * 64,
        did=12,
        query_ids=["3", "7"],
        classes=["a", "b"],
    )
    # Probability values may legitimately differ.
    released.match(base, dict(base, values=[[0.2, 0.8], [0.7, 0.3]]))
    for bad in (
        dict(query_ids=["7", "3"]),
        dict(query_ids=["3"]),
        dict(classes=["b", "a"]),
        dict(task="regression"),
        dict(source_sha256="a" * 64),
        dict(did=13),
        dict(split_sha256="a" * 64),
    ):
        with pytest.raises(ValueError, match="different source, split, class or query order"):
            released.match(base, {**base, **bad})


def test_released_gain_balances_tasks_and_keeps_each_dataset_whole(released: Any) -> None:
    rows = [dict(task=t) for t in ("binary", "binary", "multiclass", "regression")]
    result = released.difference(rows, [0.25, 0.5, 0.25, 0.25], [0.0, 0.25, 0.25, 0.75])
    assert result["gain"] == pytest.approx(-0.25 / 3)
    assert result["interval"] == pytest.approx([-0.25 / 3] * 2)
    assert [result[k] for k in ("better", "tied", "worse")] == [2, 1, 1]
    with pytest.raises(ValueError, match="unmatched or invalid skill"):
        released.difference(rows, [1.0] * 4, [0.0])
    with pytest.raises(ValueError, match="unmatched or invalid skill"):
        released.difference(rows, [1.0] * 4, [float("nan")] * 4)


def test_single_view_course_checks_weights_and_effects_before_rendering(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from copy import deepcopy

    monkeypatch.setattr(sys, "path", ["docs/verification/rehearsal/rising", *sys.path])
    view = import_module("released_view")
    data: dict[str, Any] = {}
    meta: dict[str, Any] = {}
    for arm, k in (("control", "a"), ("rising", "b")):
        data[arm] = dict(
            reference=[dict(weights_sha256=k * 64, snapshot_sha256="e" * 64, tables="1000000")]
        )
        meta[arm] = dict(weights=k * 64, snapshot="e" * 64, arm=arm, tables=1000000)
    # This fixture contains no private identifiers. Its numbers are made up.
    scores: dict[str, Any] = {}
    changes: dict[str, Any] = {}
    for i, name in enumerate(("tree", "released", "control", "rising")):
        scores[name] = dict(
            macro=i / 10, task={key: i / 10 for key in view.TASKS}, tables=48, wins_simple=42
        )
        for j, earlier in enumerate(list(scores)[:-1]):
            changes[name + "_minus_" + earlier] = dict(
                gain=(i - j) / 10, interval=[0.0, 0.4], better=48, tied=0, worse=0
            )
    report: dict[str, Any] = dict(
        models=meta,
        scores=scores,
        comparisons=changes,
        queries=40837,
        sources=dict(tree=view.TREE, released=view.OFFICIAL),
        split="development",
        diagnostic_only=True,
    )
    html = view.section(data, report)
    assert "40,837" in html
    assert "TabICLv2" in html
    assert "0.3000" in html
    assert "0.2000" in html
    assert "Sole first" not in html  # A previous export may lack the four-way tally.
    sizes = dict(binary=(29, 26080), multiclass=(7, 5060), regression=(12, 9697))
    report["ranks"] = dict(
        tables=48,
        queries=40837,
        wins=dict(tree=0, released=0, control=0, rising=48),
        ties=0,
        task={
            name: dict(
                tables=n,
                queries=q,
                wins=dict(tree=0, released=0, control=0, rising=n),
                ties=0,
            )
            for name, (n, q) in sizes.items()
        },
    )
    ranked = view.section(data, report)
    assert "Sole first" in ranked
    assert "29 / 7 / 12" in ranked
    for where, field, changed in (
        ("all", "task", None),
        ("binary", "tables", 28),
        ("regression", "queries", 9698),
        ("multiclass", "ties", 1),
        ("binary", "wins", dict(tree=0, released=1, control=0, rising=28)),
        ("all", "wins", dict(tree=False, released=0, control=0, rising=48)),
    ):
        invalid = deepcopy(report)
        group = invalid["ranks"]
        if where != "all":
            group = group["task"][where]
        group[field] = changed
        with pytest.raises(ValueError, match="first place"):
            view.section(data, invalid)
    # Sole wins cannot exceed head-to-head wins.
    invalid = deepcopy(report)
    invalid["comparisons"]["rising_minus_tree"].update(better=47, tied=1)
    with pytest.raises(ValueError, match="first place"):
        view.section(data, invalid)
    for keys, change in (
        (("queries",), 40836),
        (("sources", "released"), "0" * 64),
        (("models", "control", "snapshot"), "b" * 64),
        (("models", "rising", "weights"), "a" * 64),
        (("comparisons", "rising_minus_control", "gain"), -0.7),
        (("scores", "control", "tables"), 47),
        (("scores", "rising", "macro"), float("nan")),
    ):
        bad = deepcopy(report)
        obj = bad
        for key in keys[:-1]:
            obj = obj[key]
        obj[keys[-1]] = change
        with pytest.raises(
            ValueError,
            match="development reference|rehearsal endpoint|skill summary|historical comparison",
        ):
            view.section(data, bad)


def test_first_place_counts_use_all_four_predictors_on_each_dataset(released: Any) -> None:
    rows = [
        {"did": i, "task": t, "queries": 3 + i}
        for i, t in enumerate(("binary", "binary", "multiclass", "regression"))
    ]
    values = dict(
        tree=[0.6, 0.3, 0.3, 0.1],
        released=[0.5, 0.3, 0.4, 0.0],
        control=[0.3, 0.2, 0.2, -0.3],
        rising=[0.4, 0.1, 0.2, 0.5],
    )
    outcomes = released.ranks(rows, values)
    assert outcomes["wins"] == dict(tree=1, released=1, control=0, rising=1)
    assert outcomes["ties"] == 1
    assert outcomes["task"]["binary"]["ties"] == 1
    assert outcomes["task"]["binary"]["queries"] == 7
    assert outcomes["task"]["regression"]["wins"]["rising"] == 1
    assert outcomes["task"]["multiclass"]["wins"]["released"] == 1
    assert outcomes["queries"] == 18
    assert outcomes["task"]["binary"]["tables"] == 2
    assert "did" not in repr(outcomes)
    for wrong in (
        dict(values, tree=[0] * 3),
        dict(values, rising=[float("nan")] * 4),
        dict(values, rising=[1.00001] * 4),
        {k: v for k, v in values.items() if k != "control"},
    ):
        with pytest.raises(ValueError, match="skill"):
            released.ranks(rows, wrong)
    with pytest.raises(ValueError, match="panel"):
        released.ranks(rows[:-1] + rows[:1], values)
