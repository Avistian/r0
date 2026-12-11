"""Complete schedule admission and untruncated declared runtime caps."""

import importlib
from pathlib import Path

import pytest
from test_modal_a100_packet import documents


def test_legacy_sustained_candidate_is_rejected_but_smoke_is_unchanged() -> None:
    plan = importlib.import_module("modal_a100_qualification.plan")
    run, resources, prices = documents()
    del run["stage_budgets"]
    del run["benchmark_budgets"]
    with pytest.raises(ValueError, match="requires explicit stage_budgets"):
        plan.validate_documents(run, resources, prices)
    resources["mode"] = "smoke"
    assert plan.validate_documents(run, resources, prices)["stage_schedule"] is None


def test_full_matrix_and_stage_overheads_are_all_reserved(tmp_path: Path) -> None:
    plan = importlib.import_module("modal_a100_qualification.plan")
    steps = importlib.import_module("modal_a100_qualification.steps")
    run, resources, prices = documents()
    schedule = plan.validate_documents(run, resources, prices)["stage_schedule"]
    supply = schedule["benchmark_plans"]["supply"]
    delivery = schedule["benchmark_plans"]["delivery"]
    assert supply["attempt_counts"] == {"pilot": 1, "comparison": 24, "diagnostic": 1}
    assert delivery["attempt_counts"] == {"pilot": 11, "comparison": 21, "recovery": 1}
    assert supply["required_seconds"] == 1760
    assert delivery["required_seconds"] == 1650
    assert schedule["phases"]["cpu"]["required_seconds"] == 380
    assert schedule["phases"]["gpu"]["required_seconds"] == 4600
    composed = steps.phase_steps("gpu", tmp_path, resources, run)
    assert sum(step["seconds"] for step in composed) + 30 == 4600
    for step in composed:
        if step["name"] in ("supply", "delivery"):
            required = schedule["benchmark_plans"][step["name"]]["required_seconds"]
            args = step["args"]
            assert float(args[args.index("--seconds") + 1]) == required
            assert step["seconds"] == required + 10
        elif step["name"].startswith("train-"):
            assert step["seconds"] == 310


def test_explicit_matrix_can_exceed_old_hour_ceiling_without_increasing_attempt_caps() -> None:
    plan = importlib.import_module("modal_a100_qualification.plan")
    run, resources, prices = documents()
    for kind in ("supply", "delivery"):
        run["benchmark_budgets"][kind]["comparison"] = 200
    resources.update(benchmark_seconds=5000, step_seconds=6000, cpu_seconds=6000, gpu_seconds=15000)
    schedule = plan.validate_documents(run, resources, prices)["stage_schedule"]
    assert schedule["benchmark_plans"]["supply"]["required_seconds"] == 4880
    assert schedule["benchmark_plans"]["delivery"]["required_seconds"] == 4380
    assert schedule["benchmark_plans"]["supply"]["attempt_seconds"]["comparison"] == 200


@pytest.mark.parametrize("field", ["benchmark", "stage", "cpu_phase", "gpu_phase"])
def test_complete_schedule_must_fit_every_declared_ceiling(field: str) -> None:
    plan = importlib.import_module("modal_a100_qualification.plan")
    run, resources, prices = documents()
    if field == "benchmark":
        resources["benchmark_seconds"] = 1700
    elif field == "stage":
        run["stage_budgets"]["step_overhead_seconds"] = 2000
    elif field == "cpu_phase":
        run["stage_budgets"]["cpu_steps"] = {key: 720 for key in run["stage_budgets"]["cpu_steps"]}
    else:
        resources["gpu_seconds"] = 4500
    with pytest.raises(ValueError, match="exceeds"):
        plan.validate_documents(run, resources, prices)


def test_runtime_reserves_future_stages_and_never_shortens_current_cap() -> None:
    budget = importlib.import_module("modal_a100_qualification.stage_budget")
    steps = [{"seconds": 120}, {"seconds": 180}]
    assert (
        budget.stage_deadline(
            steps,
            0,
            now=1000,
            phase_deadline=1300,
            step_seconds=999,
            sustained=True,
        )
        == 1120
    )
    with pytest.raises(TimeoutError, match="every full declared stage"):
        budget.stage_deadline(
            steps,
            0,
            now=1001,
            phase_deadline=1300,
            step_seconds=999,
            sustained=True,
        )
    assert (
        budget.stage_deadline(
            steps,
            1,
            now=1050,
            phase_deadline=1300,
            step_seconds=999,
            sustained=True,
        )
        == 1230
    )
    # Legacy smoke still clips to the remaining phase allowance.
    assert (
        budget.stage_deadline(
            steps,
            0,
            now=1000,
            phase_deadline=1100,
            step_seconds=999,
            sustained=False,
        )
        == 1100
    )
