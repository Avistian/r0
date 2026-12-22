"""More time at smaller shapes must never silently discard the longest inputs."""

import sys
from importlib import import_module
from typing import Any

import pytest


@pytest.fixture
def study(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(
        sys,
        "path",
        [
            "docs/verification/rehearsal/rising",
            "scripts",
            "scripts/mixture366",
            "scripts/mixture367",
            *sys.path,
        ],
    )
    return import_module("ramp_budget")


def test_curving_the_schedule_changes_frequency_and_preserves_every_phase(study: Any) -> None:
    n = [5000, 10000, 5000]
    assert study.allocation(n, 20000, 1) == n
    assert study.allocation(n, 20000, 2) == [10000, 7400, 2600]
    assert study.allocation(n, 20000, 3)[0] == 12600
    for target, power in [(20001, 2), (20000, 0), (20000, False), (400, 2)]:
        with pytest.raises(ValueError, match="allocation"):
            study.allocation(n, target, power)


def sample(stage: str, expensive: bool) -> dict[str, Any]:
    count = 200
    return dict(
        stage=stage,
        tables=count,
        rows=count * (4096 if expensive else 256),
        features=count * 32,
        cells=count * (4096 if expensive else 256) * 32,
        wide=0,
        over_4096=0,
        over_25000=0,
        over_50000=0,
        long_wide=0,
        cheap=0 if expensive else count,
        active_s=40 if expensive else 20,
        wait_s=2,
        supply_s=8 if expensive else 11,
        paper_peak_s=4 if expensive else 0.5,
        steps=10,
        overhead_s=5,
        rate=0.0017,
        ratio=1.05,
        mfu=0.1,
    )


def test_quote_prices_supply_before_summing_phases_and_separates_worker_time(study: Any) -> None:
    blocks = [sample("A", flag) for flag in (False, True)]
    result = study.stage(blocks, 400, 1)
    # First phase is CPU-bound. Second phase is GPU-bound.
    assert result["larger"] == pytest.approx((11 + 40 + 10) * 0.0017 * 1.05)
    assert result["small"] == pytest.approx((20 + 40 + 10) * 0.0017 * 1.05)
    assert result["faster"] == pytest.approx((11 + 4 / 0.3 + 10) * 0.0017 * 1.05)
    assert result["slow"] == pytest.approx(((11 + 40) / 0.85 + 10) * 0.0017 * 1.05)
    assert result["cheap"] == result["early"] == 200
    assert result["wait"] == pytest.approx(4 / 60)
    assert result["early_steps"] == 10
    assert result["steps"] == 20
    assert result["over_50000"] == result["long_wide"] == 0
    assert result["exact"] == 0


def test_boundary_reserve_is_inside_the_total_and_not_merely_a_change_of_order(study: Any) -> None:
    bands = {s: [sample(s, flag) for flag in (False, True)] for s in "ABC"}
    counts = (45_000_000, 3_500_000, 1_500_000)
    first = study.project(bands, counts, 1, seconds=12.1)
    second = study.project(bands, counts, 2, seconds=12.1)
    assert sum(q["tables"] for q in first["stages"]) == 50_000_000
    assert first["stages"][2]["tables"] == counts[2]
    assert first["stages"][2]["exact"] == 200
    assert first["over_50000"] == first["over_25000"] == first["over_4096"] == 200
    assert first["long_wide"] == 200
    assert first["equal"] == 2_925_000
    assert first["larger"] == pytest.approx(sum(q["larger"] for q in first["stages"]))
    assert first["stages"][2]["exact_usd"] == pytest.approx(200 * 12.1 * 0.0017 * 1.05)
    assert first["cheap"] < second["cheap"]
    assert first["early_steps"] < second["early_steps"]
    assert first["cells"] > second["cells"]
    assert first["larger"] > second["larger"]
    for bad in [counts[:2], (44_000_000, *counts[1:]), (45_000_000, 3_500_001, 1_499_999)]:
        with pytest.raises(ValueError, match="allocation"):
            study.project(bands, bad, 2, seconds=12.1)
    with pytest.raises(ValueError, match="boundary"):
        study.project(bands, counts, 2, seconds=float("nan"))


@pytest.mark.parametrize(
    ("key", "bad"),
    [
        ("paper_peak_s", 0),
        ("supply_s", -1),
        ("overhead_s", -1),
        ("mfu", 1.01),
        ("ratio", float("nan")),
        ("steps", 201),
        ("wait_s", 30),
    ],
)
def test_invalid_worker_clocks_never_quote(study: Any, key: str, bad: float) -> None:
    row = sample("A", False)
    with pytest.raises(ValueError, match="evidence"):
        study.stage([{**row, key: bad}], 200, 1)


def test_remove_only_the_paid_worker_seconds_including_entry_lookups(study: Any) -> None:
    timing = dict(stage="A", worker_s=1000, active_s=800, tables=30000)
    reviews = [
        dict(stage=s, worker_seconds=t, seconds=1000)
        for s, t in [("A", 0.5), ("A", 5), ("A", 120), ("C", 700)]
    ]
    assert study.clocks(timing, reviews) == (74.5, 125.5)
    with pytest.raises(ValueError, match="time"):
        study.clocks(dict(timing, worker_s=900), reviews)


def test_delay_in_a_preserves_the_late_steps_and_prices_each_source(study: Any) -> None:
    blocks = [dict(sample("A", i > 0), ratio=1.0 if i == 0 else 1.1) for i in range(4)]
    q = study.stage(blocks, 20000, 2, late=True)
    assert q["phases"] == [18000, 1000, 600, 400]
    assert q["larger"] == pytest.approx(0.0017 * (90 * (11 + 5) + 10 * 1.1 * (40 + 5)))
    assert q["early_steps"] == 900
    assert q["cheap"] == 18000
    with pytest.raises(ValueError, match="evidence"):
        study.stage(blocks[:3], 20000, 2, late=True)


def test_periods_end_at_real_calls_and_keep_both_clocks(study: Any) -> None:
    import_module("model_capacity")
    inputs = import_module("ramp_inputs")
    hosts = [
        dict(start=a, end=b, tables=b - a)
        for a, b in [(0, 10), (10, 100), (100, 220), (220, 310), (310, 400)]
    ]
    assert inputs.cutpoints(hosts, 400) == [0, 100, 220, 310, 400]
    with pytest.raises(ValueError, match="unmatched producer"):
        inputs.cutpoints(hosts[1:], 400)
    with pytest.raises(ValueError, match="incomplete ramp"):
        inputs.cutpoints(hosts[:2], 100)
    groups = [[0, 1024, 64, 2], [1, 60000, 512, 1]]
    row = dict(
        stage="C",
        batches=2,
        tables=3,
        start=1,
        end=4,
        mean_rows=62048 / 3,
        mean_width=640 / 3,
        mean_cells=(1024 * 64 * 2 + 60000 * 512) / 3,
        active_s=40,
        wait_fraction=0.1,
    )
    steps = [dict(stage="C", through=1004, tables=n, steps=1) for n in (1, 2)]
    measured = inputs.observed(row, groups, steps, 1000)
    assert measured["cheap"] == 2
    assert measured["wide"] == measured["over_50000"] == measured["long_wide"] == 1
    assert measured["steps"] == 2
    assert measured["wait_s"] == 4
    with pytest.raises(ValueError, match="unmatched"):
        inputs.observed(row, groups, steps, 999)
    with pytest.raises(ValueError, match="shapes"):
        inputs.observed(dict(row, mean_width=500), groups, steps, 1000)


def test_a_long_full_width_reserve_cannot_be_charged_to_cheap_stages(study: Any) -> None:
    with pytest.raises(ValueError, match="boundary"):
        study.stage([sample("A", False)], 1000, 2, exact=200, seconds=12.1)


def test_required_supply_and_wait_are_distinct_clocks(study: Any) -> None:
    first = sample("A", False)
    later = sample("A", True)
    result = study.stage([first, later], 400, 1)
    assert result["at_30_tps"] == pytest.approx(400 * 0.30 / 4.5)
    assert result["supply_tps"] == pytest.approx(400 / (8 + 11))
    assert result["input_ceiling"] == pytest.approx(4.5 / (11 + 8))
    assert result["wait"] == pytest.approx(4 / 60)
    assert result["at_30_tps"] > result["supply_tps"]


def test_a_course_reader_can_recreate_the_scenarios_from_aggregates(study: Any) -> None:
    evidence: list[dict[str, str]] = []
    for arm, goals, parts in [
        ("control", (981200, 16400, 2400), 1),
        ("rising", (900000, 70000, 30000), 4),
    ]:
        for goal, s in zip(goals, "ABC", strict=True):
            for i in range(parts):
                x = sample(s, i > 0)
                for k, v in x.items():
                    if k not in ("stage", "mfu", "rate", "ratio"):
                        x[k] = (
                            v * (goal // parts) // 200
                            if isinstance(v, int)
                            else v * (goal // parts) / 200
                        )
                x.update(arm=arm, start=i * goal // parts, end=(i + 1) * goal // parts)
                evidence.append({k: str(v) for k, v in x.items()})
    plans = study.from_periods(evidence)
    assert len(plans) == 60
    assert len({q["law"] for q in plans}) == 6
    for option in plans:
        assert sum(r["tables"] for r in option["stages"]) == 50000000
        assert option["stages"][-1]["exact"] == 200
        assert option["exact_usd"] == pytest.approx(0.0017 * 1.05 * 200 * 363.018848 / 30)
    for partial in (evidence[:-1], evidence[::-1], [*evidence, evidence[-1]]):
        with pytest.raises(ValueError, match="period"):
            study.from_periods(partial)
