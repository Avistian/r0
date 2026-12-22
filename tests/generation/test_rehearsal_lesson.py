"""The offline lesson must be bound to the measured rehearsal exports."""

import json
import sys
from importlib import import_module
from pathlib import Path
from typing import Any

import pytest


@pytest.fixture
def lesson(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["docs/verification/rehearsal", *sys.path])
    return import_module("rehearsal_lesson")


def test_lesson_escapes_all_inline_records(lesson: Any) -> None:
    data = {"name": "</script><script>1</script>"}
    text = lesson.inline(data)
    assert "<" not in text
    assert json.loads(text) == data


def test_lesson_rejects_replaced_measurements(tmp_path: Path, lesson: Any) -> None:
    path = tmp_path / "curve.csv"
    path.write_text("tables,relative_loss\n0,1.3\n")
    with pytest.raises(ValueError, match="changed"):
        lesson.table(tmp_path, {"curve.csv": "0" * 64}, "curve")


def test_lesson_requires_the_genuine_endpoints(lesson: Any) -> None:
    meta = dict(tables=1000000, curve="COMPLETE", fits=750000, additional=180000, equal=70000)
    with pytest.raises(ValueError, match="point"):
        lesson.check(meta, [{"tables": 0}, {"tables": 1_000_000}])
    with pytest.raises(ValueError, match="count"):
        lesson.check(dict(meta, equal=1000), [])


def test_shape_histograms_reconcile_tables_cells_and_runtime(lesson: Any) -> None:
    data = {
        "inventory": [dict(stage="C", tables=2)],
        "timings": [dict(stage="C", model_s=1.5)],
        "dimensions": [dict(stage="C", tables=2, cells=120)],
        "shapes": [dict(stage="C", row_high=512, width_high=16, tables=2, cells=120, model_s=1.5)],
    }
    lesson.check_shapes(data)
    for k in ("tables", "cells", "model_s"):
        cells = [dict(data["shapes"][0], **{k: 0})]
        with pytest.raises(ValueError, match="shape"):
            lesson.check_shapes(dict(data, shapes=cells))
    with pytest.raises(ValueError, match="shape"):
        lesson.check_shapes(dict(data, shapes=data["shapes"] * 2))


def test_rankings_bind_to_the_exact_weight_snapshot(lesson: Any) -> None:
    point = dict(stage="B", tables=983600, snapshot_sha256="one")
    measured = dict(point, binary_auc=0.721, multiclass_auc=0.756)
    with pytest.raises(ValueError, match="ranking"):
        lesson.add_ranks([point], [dict(measured, snapshot_sha256="two")], True)
    with pytest.raises(ValueError, match="ranking"):
        lesson.add_ranks([point], [], True)
    lesson.add_ranks([point], [measured], True)
    assert point == measured


def test_paired_report_uses_validated_common_curve_points(lesson: Any) -> None:
    points = [dict(tables="0", relative_loss="1.25"), dict(tables="50000", relative_loss="1.0")]
    record = dict(
        start="0",
        end="50000",
        task="macro",
        datasets="48",
        better="44",
        worse="3",
        tied="1",
        delta="-0.25",
        lower="-0.33",
        upper="-0.15",
    )
    lesson.check_pairs(points, [record])
    for changed in (
        dict(delta="0.25"),
        dict(upper="nan"),
        dict(lower="0.08"),
        dict(better="45"),
        dict(end="49999"),
        dict(start="50000", end="0"),
    ):
        with pytest.raises(ValueError, match="paired"):
            lesson.check_pairs(points, [dict(record, **changed)])
    with pytest.raises(ValueError, match="paired"):
        lesson.check_pairs(points, [record, record])


def test_teaching_clock_rechecks_the_observed_rates_against_both_stage_budgets(
    lesson: Any,
) -> None:
    observed = [
        dict(stage="B", task="classification", tables=11070, applied=11070, steps=198, end_lr=1e-7),
        dict(stage="B", task="regression", tables=5330, applied=5330, steps=104, end_lr=1e-7),
    ]
    schedules = lesson.clocks(observed)
    first = schedules["A"]["regression"]
    assert first["reference_updates"] == 500000
    assert first["actual_updates"] == 0
    assert first["reference_peak"] == first["control_peak"] == 8e-4
    second = schedules["B"]["classification"]
    assert second["control_peak"] == 1.25e-4
    assert second["reference_peak"] == 1e-4
    assert second["actual_updates"] == 198
    assert second["points"] == [(1, 1e-7)]
    third = schedules["C"]["regression"]
    assert third["warmup"] == 0.02
    assert third["reference_peak"] == 2e-5
    with pytest.raises(ValueError, match="clock"):
        lesson.clocks([dict(observed[0], end_lr=1.25e-4)])
    with pytest.raises(ValueError, match="clock"):
        lesson.clocks([*observed, observed[-1]])


def test_course_joins_only_the_measured_exit_models(lesson: Any) -> None:
    contexts = {"A": 4096, "B": 10000, "C": 60000}
    curve = [
        dict(stage=s, weights_sha256=s * 64, relative_loss=str(i + 0.125))
        for i, s in enumerate(contexts)
    ]
    rows = [
        dict(
            stage=s,
            scope=k,
            context_cap=str(n),
            weights=s * 64,
            panel=k * 64,
            loss=str(i + 0.125 + j / 16),
            at_cap=str(i + 0.25 + j / 16),
            vs_a_weights=str(i),
            at_cap_vs_a_weights=str(i),
            vs_4k_context=str(j / 16),
        )
        for i, s in enumerate(contexts)
        for j, (k, n) in enumerate(contexts.items())
    ]
    lesson.check_transfer(curve, rows)
    for change in (
        dict(weights="z" * 64),
        dict(panel="z" * 64),
        dict(scope="A"),
        dict(context_cap="4096"),
        dict(loss="-1"),
        dict(vs_a_weights="7.5"),
    ):
        with pytest.raises(ValueError, match="transfer"):
            lesson.check_transfer(curve, [*rows[:-1], dict(rows[-1], **change)])
    with pytest.raises(ValueError, match="transfer"):
        lesson.check_transfer(curve, rows[:-1])


def test_second_course_prices_the_actual_rising_window_counts_and_rates(lesson: Any) -> None:
    def timing(stage: str, tables: int) -> dict[str, Any]:
        return dict(
            stage=stage,
            tables=tables,
            model_s=1,
            active_s=2,
            worker_s=3,
            flops=1e15,
            capacity_tps=5,
        )

    full = [timing("A", 900000), timing("B", 70000), timing("C", 30000)]
    schedule = lesson.pace(full)
    assert [r["planned"] for r in schedule] == [45000000, 3500000, 1500000]
    assert lesson.pace(full[:-1]) == []
    c = lesson.clocks([], rising=True)
    for stage, goal, peak in (("A", 600030, 8e-4), ("B", 47250, 1e-4), ("C", 20250, 2e-5)):
        k = c[stage]["classification"]
        assert k["control_peak"] == peak == k["reference_peak"]
        assert k["warmup"] == pytest.approx(0.01)
        assert k["goal"] == k["ticks"] == goal
    assert sum(head["goal"] for step in c.values() for head in step.values()) == 1000000


def test_course_distinguishes_the_stopped_ramp_from_the_revised_clock(lesson: Any) -> None:
    old = lesson.clocks([], rising=True)
    revised = lesson.clocks([], rising=True, revised=True)
    current = lesson.clocks([], rising=True, revised=True, partitioned=True)
    assert current["A"]["regression"]["warmup"] == pytest.approx(1 / 3)
    assert current["A"]["regression"]["control_peak"] == 4e-4
    assert old["A"]["regression"]["warmup"] == 0.01
    assert revised["A"]["regression"]["warmup"] == pytest.approx(0.08)
    assert revised["A"]["regression"]["control_peak"] == 4e-4
    for stage in "ABC":
        for task in ("classification", "regression"):
            if (stage, task) != ("A", "regression"):
                assert current[stage][task] == revised[stage][task] == old[stage][task]


def test_applied_rates_in_course_can_be_below_schedule_only_with_evidence(lesson: Any) -> None:
    point = dict(stage="A", task="regression", tables=2000, applied=2000, steps=14, end_norm=0.32)
    peak = 8e-4 * 2000 / 2999.7
    row = dict(point, end_lr=peak / 4)
    report = lesson.clocks([row], rising=True, damped=True)
    assert report["A"]["regression"]["points"][0][1] == pytest.approx(peak / 4)
    with pytest.raises(ValueError, match="clock"):
        lesson.clocks([dict(row, end_norm=0.1)], rising=True, damped=True)
