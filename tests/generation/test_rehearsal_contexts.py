"""Long-context comparisons keep the questions and dataset membership fixed."""

import sys
from copy import deepcopy
from importlib import import_module
from typing import Any

import pytest


@pytest.fixture
def contexts(monkeypatch: pytest.MonkeyPatch) -> Any:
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
    return import_module("nested_contexts")


def points() -> list[dict[str, Any]]:
    return [
        dict(
            number=i,
            split=k,
            task="binary" if i < 4 else "multiclass",
            questions=f"Q{i}-{k}",
            identity=f"{cap}-{i}-{k}",
            support={str(n): f"{n}-{i}-{k}" for n in (4096, 10000, 60000) if n <= cap},
            context=cap,
            log_loss=(i + k) / 10,
            relative_loss=(i + k) / 5,
            constant_loss=0.5,
        )
        for cap in (4096, 10000, 60000)
        for i in range(5)
        for k in range(2)
    ]


def test_identical_questions_and_prefixes_at_all_three_lengths(contexts: Any) -> None:
    rows = points()
    result = contexts.reduce_points(rows[::-1], expected=0.5)
    assert len(result) == 15
    assert [r["context"] for r in result[::5]] == [4096, 10000, 60000]
    assert result[0]["relative_loss"] == pytest.approx(0.1)
    assert result[1]["log_loss"] == pytest.approx(0.15)
    for change in (
        dict(questions="other"),
        dict(support={"4096": "bad"}),
        dict(task="regression"),
        dict(relative_loss=0.1),
        dict(context=1234),
        dict(identity=rows[1]["identity"]),
    ):
        with pytest.raises(
            ValueError, match="unmatched long-context grids|unmatched nested context"
        ):
            contexts.reduce_points([{**rows[0], **change}, *rows[1:]], expected=0.5)
    for bad in (rows[1:], [*rows, rows[0]]):
        with pytest.raises(ValueError, match="unmatched long-context grids"):
            contexts.reduce_points(bad, expected=0.5)
    with pytest.raises(ValueError, match="60k split scores disagree"):
        contexts.reduce_points(rows, expected=0.6)


def test_one_dataset_cannot_hide_behind_the_mean(contexts: Any) -> None:
    before = points()
    after = deepcopy(before)
    after[-1].update(relative_loss=0.0, log_loss=0.0)
    rows = contexts.compare(before, after, {"control": 0.5, "rising": 0.4})
    assert rows[-1]["delta"] == pytest.approx(-0.1)
    assert rows[-1]["drop_one"] == pytest.approx([-0.125, 0])
    assert [rows[-1][k] for k in ("better", "tied", "worse")] == [1, 4, 0]
    for r in after:
        r["identity"] += "x"
    with pytest.raises(ValueError, match="unpaired contexts across runs"):
        contexts.compare(before, after, {"control": 0.5, "rising": 0.4})


def test_long_comparison_matches_both_endpoints_and_validates_removal_ranges(contexts: Any) -> None:
    view = import_module("length_view")
    before = points()
    after = deepcopy(before)
    after[-1].update(relative_loss=0.0, log_loss=0.0)
    scores = {"control": 0.5, "rising": 0.4}
    rows = contexts.compare(before, after, scores)
    models = {
        a: dict(arm=a, tables=1_000_000, weights=str(i) * 64, snapshot=str(i + 2) * 64)
        for i, a in enumerate(scores)
    }
    data: dict[str, Any] = {
        a: dict(
            reference=[
                dict(tables="1000000", weights_sha256=m["weights"], snapshot_sha256=m["snapshot"])
            ],
            transfer=[
                dict(
                    stage="C", scope="C", datasets_at_cap=5, at_cap=scores[a], weights=m["weights"]
                )
            ],
        )
        for a, m in models.items()
    }
    report: dict[str, Any] = dict(split="development", datasets=5, models=models, comparisons=rows)
    page = view.section(data, report)
    assert "60,000" in page
    assert "-0.10000" in page
    assert "[-0.12500, +0.00000]" in page
    assert "by_dataset" not in page
    for field, value in (
        ("delta", 0),
        ("better", 0),
        ("drop_one", [-0.125, -0.01]),
        ("context", 4096),
        ("metric", "log_loss"),
        ("by_dataset", [0.1] * 5),
        ("control", float("inf")),
    ):
        changed = deepcopy(report)
        changed["comparisons"][-1][field] = value
        with pytest.raises(ValueError, match="context"):
            view.section(data, changed)
    data["control"]["transfer"][0]["at_cap"] = 0.25
    with pytest.raises(ValueError, match="60k"):
        view.section(data, report)
    data["control"]["reference"][0]["weights_sha256"] = "z" * 64
    with pytest.raises(ValueError, match="endpoint"):
        view.section(data, report)


def small_panel() -> list[dict[str, Any]]:
    return [
        dict(
            number=i,
            split=k,
            task=t,
            questions=f"Q{i}-{k}",
            identity=f"{n}-{i}-{k}",
            context=n,
            support={str(n): f"{n}-{i}-{k}"},
            relative_loss=0.25 + 0.125 * k,
            constant_loss=0.5,
        )
        for i, t in enumerate(("binary", "multiclass", "regression"))
        for k in range(2)
        for n in [2000 if i == 2 else 4096]
    ]


def test_paired_change_holds_both_questions_and_checkpoints_fixed(contexts: Any) -> None:
    change = import_module("context_change")
    short = small_panel()
    other = deepcopy(short)
    long = deepcopy(short)
    for row in long[:4]:
        row["context"] = 10000
        row["support"]["10000"] = row["identity"] + "-larger"
        row["identity"] += "-larger"
    final = deepcopy(long)
    for row in other[:2]:
        row["relative_loss"] += 0.25
    for row in final[:2]:
        row["relative_loss"] += 0.0625
    result = change.effects(short, other, long, final)
    assert result["added"] == 2
    assert result["gap"][-1]["delta"] == pytest.approx(0.0625 / 3)
    # Binary gains 0.1875 relative to control, other tasks tie.
    assert result["shift"][-1]["delta"] == pytest.approx(-0.0625)
    assert result["shift"][-1]["lower"] == pytest.approx(-0.0625)
    assert result["shift"][-1]["upper"] == pytest.approx(-0.0625)
    assert result["shift"][-1]["better"] == 1
    assert result["shift"][-1]["tied"] == 2
    for bad in (
        dict(questions="other"),
        dict(context=60000),
        dict(support={"4096": "wrong"}),
        dict(constant_loss=0.2),
        dict(identity="tampered"),
        dict(task="regression"),
    ):
        with pytest.raises(ValueError, match="matched"):
            change.effects(short, other, long, [{**final[0], **bad}, *final[1:]])
    altered = deepcopy(final)
    altered[-1]["relative_loss"] += 0.2
    with pytest.raises(ValueError, match="unchanged"):
        change.effects(short, other, long, altered)
    for both in (long, final):
        both[0]["support"]["4096"] = "inconsistent"
    with pytest.raises(ValueError, match="prefix"):
        change.effects(short, other, long, final)


def test_validate_full_panel_against_review(contexts: Any) -> None:
    change = import_module("context_change")
    scores = {
        "panel": "s",
        "loss": 0.4,
        "full_length_relative_loss": 0.5,
        "short_length_relative_loss": 0.38,
        "by_task": {
            t: dict(relative_loss=v, r2=0.2)
            for t, v in zip(("binary", "multiclass", "regression"), [0.2, 0.4, 0.6], strict=True)
        },
    }
    reference = dict(
        loss="0.4",
        panel="s",
        at_cap=0.5,
        under_cap=0.38,
        binary=0.2,
        multiclass=0.4,
        regression=0.6,
        regression_r2=0.2,
    )
    change.check(scores, reference)
    for key in reference:
        with pytest.raises(ValueError, match="transfer"):
            change.check(scores, {**reference, key: 0.1})


def test_full_panel_interaction_distinguishes_more_labels_from_a_different_model(
    contexts: Any,
) -> None:
    view = import_module("length_view")
    data: dict[str, Any] = {}
    report: dict[str, Any] = dict(split="development", datasets=48, models={}, caps={})
    for arm, ident in (("control", "a"), ("rising", "b")):
        report["models"][arm] = dict(
            arm=arm, tables=1_000_000, weights=ident * 64, snapshot="f" * 64
        )
        data[arm] = dict(
            reference=[dict(tables="1000000", weights_sha256=ident * 64, snapshot_sha256="f" * 64)],
            transfer=[],
        )
        for s, cap in zip("ABC", contexts.CAPS, strict=True):
            gap = 0 if arm == "control" or s == "A" else -0.02
            data[arm]["transfer"].append(
                dict(
                    stage="C",
                    scope=s,
                    weights=ident * 64,
                    context_cap=cap,
                    loss=0.7 + gap,
                    binary=0.9 + gap,
                    multiclass=0.4 + gap,
                    regression=0.8 + gap,
                )
            )
    for s in "ABC":
        delta = 0 if s == "A" else -0.02
        stats = [
            dict(
                task=t,
                datasets=n,
                lower=delta - 0.01,
                upper=delta + 0.01,
                delta=delta,
                better=int(s != "A"),
                worse=0,
                tied=n - int(s != "A"),
            )
            for t, n in (("binary", 29), ("multiclass", 7), ("regression", 12), ("macro", 48))
        ]
        report["caps"][s] = dict(added=0 if s == "A" else 29, gap=stats, shift=deepcopy(stats))
    section = view.all_datasets(data, report)
    assert 'id="paired-caps"' in section
    assert "60,000" in section
    assert "−0.02000" in section or "-0.02000" in section
    for field in ("upper", "datasets", "delta", "tied"):
        broken = deepcopy(report)
        broken["caps"]["C"]["shift"][-1][field] = float("nan")
        with pytest.raises(ValueError, match="paired"):
            view.all_datasets(data, broken)
    data["control"]["transfer"][1]["loss"] = 0.5
    with pytest.raises(ValueError, match="paired"):
        view.all_datasets(data, report)
