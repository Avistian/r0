"""A larger network needs a new memory schedule and its own speed evidence."""

import sys
from importlib import import_module
from typing import Any

import pytest


@pytest.fixture
def upgrade(monkeypatch: pytest.MonkeyPatch) -> Any:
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
    return import_module("model_capacity")


def test_repack_splits_without_changing_examples_or_supervision(upgrade: Any) -> None:
    batches = [(1, 60_000, 512, 3), (0, 60_000, 512, 1)]
    parts = [list(upgrade.split(b)) for b in batches]
    assert [q.batch for q in parts[0]] == [2, 1]
    assert [q.batch for q in parts[1]] == [1]
    assert all(0 < q.peak_gib <= 72 and q.recompute for group in parts for q in group)
    expected = 0
    for (cls, n, f, b), group in zip(batches, parts, strict=True):
        assert sum(q.batch for q in group) == b
        for plan in group:
            assert (plan.rows, plan.width) == (n, f)
            expected += 3 * upgrade.demand.batch_forward_flops(
                n, f, 48_000, bool(cls), plan.batch, plan.options()["schedule"], profile="paper"
            )
    stat = upgrade.repack(batches)
    assert stat["tables"] == 4
    assert stat["classification"] == 3
    assert stat["cells"] == 4 * 60_000 * 512
    assert stat["split_groups"] == 1
    assert stat["original_groups"] == 2
    assert stat["new_groups"] == 3
    assert stat["paper_work"] == expected
    with pytest.raises(ValueError, match="batch"):
        upgrade.repack([(0, 60_000, 512, 0)])
    with pytest.raises(ValueError, match="batch"):
        upgrade.repack([(2, 128, 4, 8)])
    with pytest.raises(ValueError, match="batch"):
        upgrade.repack([])


def test_use_old_speed_only_as_a_proxy_and_apply_cpu_per_stage(upgrade: Any) -> None:
    cost = dict(
        target=3000,
        observed=1000,
        observed_steps=1,
        active_usd=100.0,
        active_s=500,
        supply_floor_usd=75,
        budgeted_worker_usd=107,
    )
    plan = dict(tables=1000, paper_work=20 * upgrade.demand.PEAK)
    slow = upgrade.scenario(cost, plan, 0.12)
    assert slow["compute"] == pytest.approx(100)
    assert slow["active"] == pytest.approx(100)
    assert slow["plus_overhead"] == pytest.approx(107)
    fast = upgrade.scenario(cost, plan, 0.30)
    assert fast["active"] == pytest.approx(75)
    assert fast["plus_overhead"] == pytest.approx(82)
    with pytest.raises(ValueError, match="projection"):
        upgrade.scenario(cost, dict(plan, tables=999), 0.3)
    with pytest.raises(ValueError, match="projection"):
        upgrade.scenario(cost, plan, 0.0)


def test_full_model_forecast_keeps_inventory_and_checks_per_stage(upgrade: Any) -> None:
    report = import_module("model_view")
    measured = dict(
        tables=100,
        rows=50000,
        cells=600_000,
        classification=60,
        original_groups=10,
        new_groups=13,
        split_groups=2,
        checkpointed=3,
        paper_work=20 * upgrade.demand.PEAK,
        max_estimate=67,
    )
    dimensions = dict(stage="A", tables="100", rows="50000", cells="600000")
    time = dict(stage="A", microbatches="10", tables="100")
    inventory = dict(stage="A", regression="40", tables="100")
    cost = dict(
        stage="A",
        target=300,
        observed=100,
        active_usd=100.0,
        active_s=500,
        supply_floor_usd=75,
        budgeted_worker_usd=107,
        paper_flops=measured["paper_work"],
    )
    args = (dimensions, time, inventory, cost)
    q = report.stage("A", measured, *args, 0.12)
    assert q["plus_overhead"] == pytest.approx(107)
    for key, value in (
        ("tables", 99),
        ("classification", 61),
        ("rows", 49999),
        ("cells", 10000),
        ("new_groups", 11),
        ("original_groups", 9),
        ("max_estimate", 72.1),
        ("paper_work", 1.0),
        ("split_groups", 12),
        ("checkpointed", 14),
    ):
        with pytest.raises(ValueError, match="capacity"):
            report.stage("A", dict(measured, **{key: value}), *args, 0.12)
    with pytest.raises(ValueError, match="capacity"):
        report.stage("C", measured, *args, 0.12)


def test_full_model_scenario_changes_pace_and_preserves_review_costs(upgrade: Any) -> None:
    report = import_module("model_view")
    pricing = import_module("stage_prices")
    costs = [
        dict(
            stage=s,
            target=n,
            observed=n // 50,
            observed_steps=100,
            active_s=1000,
            active_usd=2,
            fast_check_s=30,
            exit_s=350,
            projected_checks=1,
            budgeted_worker_usd=3.76,
        )
        for s, n in zip("ABC", (45_000_000, 3_500_000, 1_500_000), strict=True)
    ]
    trial = [dict(active=x, plus_overhead=x + 1.76) for x in (100, 200, 300)]
    observed = [
        dict(stage=s, tables=costs[i]["observed"], over_4096=0, over_25000=0, over_50000=0)
        for i, s in enumerate("ABC")
    ]
    proxy = report.reprice(costs, trial)
    series = pricing.coverage(proxy, observed, 1.1)
    assert series[-1]["posted_estimate"] == pytest.approx(1.1 * (600 + 3 * 1.76))
    assert series[-1]["checks"] == 3
    assert series[0]["checks"] == 1
    assert all(c["active_usd"] / c["active_s"] == pytest.approx(0.002) for c in proxy)
    assert all(r["active_usd"] == 2 for r in costs)
    assert pricing.coverage(proxy, observed, None)[-1]["posted_estimate"] is None


def test_required_first_stage_rate_preserves_all_other_costs(upgrade: Any) -> None:
    cost = dict(stage="A", active_s=1000, active_usd=2, target=50_000, supply_floor_usd=1.6)
    trial = [
        dict(active=2.0, plus_overhead=2.2, mfu=0.1, compute=2.0),
        dict(active=1.2, plus_overhead=1.3),
        dict(active=0.3, plus_overhead=0.5),
    ]
    # A has 20 cents of overhead. Add both later stages and a 25% billing premium.
    # Of a $4.50 spending limit, $2.50 stays fixed. The $2.00 remainder buys
    # 800 active seconds. A must deliver 62.5 tables/s at 12.5% active MFU.
    stats = upgrade.first_stage(cost, trial, 1.25, 4.5)
    assert stats["fixed"] == pytest.approx(2.5)
    assert stats["available"] == pytest.approx(2.0)
    assert stats["required"] == pytest.approx(62.5)
    assert stats["mfu"] == pytest.approx(0.125)
    assert stats["capacity"] == pytest.approx(62.5)
    assert stats["target30"] == pytest.approx(150)
    assert upgrade.first_stage(cost, trial, 1.25, 4.0)["required"] > 62.5
    assert upgrade.first_stage(cost, trial, 1.25, 2.5)["required"] is None
    assert upgrade.first_stage(cost, trial, 1.25, 2.1)["mfu"] is None
    assert upgrade.first_stage(cost, trial, None, 4.5) is None
    for changes in (dict(stage="C"), dict(active_s=0), dict(supply_floor_usd=0)):
        with pytest.raises(ValueError, match="budget"):
            upgrade.first_stage(dict(cost, **changes), trial, 1.25, 4.5)
    with pytest.raises(ValueError, match="budget"):
        upgrade.first_stage(cost, trial[:2], 1.25, 4.5)
    with pytest.raises(ValueError, match="budget"):
        upgrade.first_stage(cost, trial, 0, 4.5)


def test_required_rate_uses_model_work_when_a_is_cpu_limited(upgrade: Any) -> None:
    cost = dict(stage="A", active_s=1000, active_usd=2, target=50_000, supply_floor_usd=3)
    trial = [
        dict(active=3, plus_overhead=3.2, mfu=0.1, compute=2.0),
        dict(active=1.2, plus_overhead=1.3),
        dict(active=0.3, plus_overhead=0.5),
    ]
    stats = upgrade.first_stage(cost, trial, 1.25, 4.5)
    assert stats["capacity"] == pytest.approx(50000 / 1500)
    assert stats["mfu"] == pytest.approx(0.125)
    assert stats["target30"] == pytest.approx(150)


def test_count_shared_parameter_views_only_once(upgrade: Any) -> None:
    import torch

    resident = import_module("resident_state")
    x = torch.arange(64, dtype=torch.float32)
    y = x[:9].view(3, 3)
    z = x[50:]
    totals = resident.storage(dict(base=[x], views=[y, z], distinct=[y.clone()]))
    assert totals == dict(base=256, views=0, distinct=36)


def test_one_step_materializes_the_actual_gradient_and_momentum_storage(upgrade: Any) -> None:
    resident = import_module("resident_state")
    report = resident.measure("cpu")
    assert report["parameter_bytes"] == 4 * report["parameters"]
    assert report["extra_bytes"] > 0
    assert report["with_gradients"] == 3 * report["parameter_bytes"] + 2 * report["extra_bytes"]
    assert report["without_gradients"] == 2 * report["parameter_bytes"] + report["extra_bytes"]
    assert report["one_grid"] == 2 * 60_000 * 512 * 16 * 2


def test_time_both_specialists_on_identical_synthetic_shapes(upgrade: Any) -> None:
    timing = import_module("review_capacity")
    cases = timing.cases()
    assert len(cases) == 18
    assert {q[1:4] for q in cases if q[0] == "C"} == {
        (60000, 10, 2),
        (60000, 170, 2),
        (53812, 9, 0),
    }
    assert {q[1] for q in cases if q[0] == "A"} == {4096}
    assert {q[1] for q in cases if q[0] == "B"} == {10_000}
    for first, second in zip(cases[::2], cases[1::2], strict=True):
        assert first[:4] == second[:4]
        assert set((first[4], second[4])) == {"medium", "paper"}
    for classes in (0, 2):
        a = timing.measure(32, 6, classes, "medium")
        b = timing.measure(32, 6, classes, "paper")
        assert a["input_digest"] == b["input_digest"]
        assert b["parameters"] == 56_097_233
        assert a["parameters"] == 15_313_369
        assert a["seconds"] > 0
        assert b["seconds"] > 0
        assert b["peak_kib"] > 100


def test_review_budget_uses_available_worker_seconds_once(upgrade: Any) -> None:
    timing = import_module("review_capacity")
    # Of 900 s, the review took 400 s and all other work 500 s.
    q = timing.headroom(900, 400, 1200, 1.5)
    assert q["required"] == 1100
    assert q["room"] == 10
    assert q["slowdown_limit"] == pytest.approx(610 / 400)
    assert timing.headroom(900, 400, 1200, 2)["room"] < 0
    for args in (
        (300, 400, 1200, 1),
        (900, 0, 1200, 2),
        (900, 400, 12001, 1),
        (900, 400, 1200, float("inf")),
    ):
        with pytest.raises(ValueError, match="review"):
            timing.headroom(*args)


def test_time_ratios_preserve_input_pairs_and_alternate_order(upgrade: Any) -> None:
    timing = import_module("review_capacity")
    rows = [
        dict(
            case=case,
            seconds=i % 3 + 1 if case[-1] == "medium" else 4,
            input_digest=f"{i // 2:064x}",
            threads=4,
            torch_version="local",
            parameters=15_313_369 if case[-1] == "medium" else 56_097_233,
        )
        for i, case in enumerate(timing.cases())
    ]
    values = timing.summarize(rows)
    assert list(values) == list("ABC")
    assert values["A"] == dict(medium=1 + 1 + 2, paper=12, factor=3)
    with pytest.raises(ValueError, match="incomplete"):
        timing.summarize(rows[:-1])
    for change in (
        dict(input_digest="b" * 64),
        dict(threads=3),
        dict(torch_version="other"),
        dict(parameters=10),
        dict(seconds=float("nan")),
    ):
        with pytest.raises(ValueError, match="review timings|input"):
            timing.summarize([{**rows[0], **change}, *rows[1:]])


def test_forward_timing_lesson_does_not_confuse_cumulative_and_last_job_costs(upgrade: Any) -> None:
    timing = import_module("review_capacity")
    view = import_module("model_view")
    rows = [
        dict(
            case=case,
            seconds=2 if case[-1] == "medium" else 6,
            input_digest=f"{i // 2:064x}",
            threads=4,
            torch_version="local",
            peak_kib=1_048_576,
            parameters=15_313_369 if case[-1] == "medium" else 56_097_233,
        )
        for i, case in enumerate(timing.cases())
    ]
    data: dict[str, Any] = dict(costs=[])
    for arm in ("control", "rising"):
        data[arm] = dict(
            final_call=dict(timeout=9000, worker_seconds=5000.0),
            charges=dict(ratio=1.1),
            reviews=[dict(stage="C", scope="C", tables="1000000", worker_seconds=4000.0)],
        )
        for stage, raw in zip("ABC", [150, 500, 4000], strict=True):
            data["costs"].append(
                dict(arm=arm, stage=stage, active_s=1000, active_usd=1.5, exit_s=raw)
            )
    page = view.review_timing(data, rows)
    assert 'id="review-time"' in page
    assert "13,000" in page
    assert "-4,090" in page
    assert "-1,090" in page
    assert "$15.35" in page or "$15.34" in page
    data["costs"][-1]["exit_s"] = 100
    with pytest.raises(ValueError, match="review"):
        view.review_timing(data, rows)
