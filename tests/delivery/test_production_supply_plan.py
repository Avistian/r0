"""Finite supply deficits must be covered before paying for the GPU segment."""

from r0.modules import delivery as d


def test_buffer_plan_covers_deficit_without_exceeding_storage() -> None:
    measured = d.ProductionSupplyRates(
        workload_identity="matched-fixture",
        standalone_datasets_per_second=8.0,
        concurrent_datasets_per_second=6.0,
        buffered_datasets_per_second=6.0,
        learner_datasets_per_second=10.0,
        read_datasets_per_second=20.0,
        dataset_bytes_upper=64 * 1024**2,
    )
    budget = d.ProductionSupplyBudget(
        datasets=1000,
        stall_seconds=10.0,
        storage_bytes=40 * 1024**3,
        cpu_preparation_cost_per_hour=1.0,
        concurrent_cpu_cost_per_hour=1.0,
        gpu_allocation_cost_per_hour=4.0,
        storage_cost_per_gib_hour=0.0,
    )
    plan = d.plan_production_supply(measured, budget)
    assert plan.selected_mode == "buffered"
    buffered = next(p for p in plan.candidates if p.mode == "buffered")
    assert buffered.prefill_datasets == 501
    assert buffered.preparation_seconds == 62.625
    assert buffered.training_seconds == 100.0
    assert buffered.storage_bytes == 501 * 64 * 1024**2
    assert not next(p for p in plan.candidates if p.mode == "live").feasible
    assert not next(p for p in plan.candidates if p.mode == "upfront").feasible


def test_live_plan_accounts_for_the_entire_prefetch_buffer() -> None:
    measured = d.ProductionSupplyRates(
        workload_identity="matched-fixture",
        standalone_datasets_per_second=8.0,
        concurrent_datasets_per_second=12.0,
        learner_datasets_per_second=10.0,
        read_datasets_per_second=5.0,
        dataset_bytes_upper=64 * 1024**2,
    )
    budget = d.ProductionSupplyBudget(
        datasets=1000,
        stall_seconds=0.0,
        storage_bytes=80 * 1024**3,
        memory_buffer_bytes=128 * 1024**2,
        prefetch_batches=4,
        cpu_preparation_cost_per_hour=1.0,
        concurrent_cpu_cost_per_hour=1.0,
        gpu_allocation_cost_per_hour=4.0,
        storage_cost_per_gib_hour=0.0,
    )
    plan = d.plan_production_supply(measured, budget)
    assert plan.selected_mode is None
    assert next(p for p in plan.candidates if p.mode == "live").buffer_bytes == 256 * 1024**2


def test_upfront_preparation_can_be_cheaper_than_live_producers() -> None:
    rates = d.ProductionSupplyRates("fixture", 100, 12, 10, 20, 1024)
    budget = d.ProductionSupplyBudget(
        datasets=1000,
        stall_seconds=1,
        storage_bytes=2**20,
        cpu_preparation_cost_per_hour=1,
        concurrent_cpu_cost_per_hour=20,
        gpu_allocation_cost_per_hour=4,
        storage_cost_per_gib_hour=0,
    )
    plan = d.plan_production_supply(rates, budget)
    assert plan.selected_mode == "upfront"
    assert not next(c for c in plan.candidates if c.mode == "buffered").feasible
    assert plan.status == "SCENARIO_ONLY"


def test_buffer_inventory_is_ready_at_batch_start_not_update_completion() -> None:
    rates = d.ProductionSupplyRates(
        "batch-fixture",
        10,
        5,
        10,
        20,
        1024,
        buffered_datasets_per_second=5,
    )
    budget = d.ProductionSupplyBudget(
        datasets=100,
        batch_datasets=10,
        stall_seconds=0,
        storage_bytes=80 * 1024,
        cpu_preparation_cost_per_hour=0,
        concurrent_cpu_cost_per_hour=0,
        gpu_allocation_cost_per_hour=1,
        storage_cost_per_gib_hour=0,
    )
    buffered = next(
        c for c in d.plan_production_supply(rates, budget).candidates if c.mode == "buffered"
    )
    assert buffered.prefill_datasets == 60


def test_live_stall_reserve_is_additional_to_the_first_batch() -> None:
    rates = d.ProductionSupplyRates("live-fixture", 10, 10, 10, 20, 1024)
    budget = d.ProductionSupplyBudget(
        datasets=100,
        batch_datasets=10,
        stall_seconds=1,
        storage_bytes=80 * 1024,
        cpu_preparation_cost_per_hour=0,
        concurrent_cpu_cost_per_hour=0,
        gpu_allocation_cost_per_hour=1,
        storage_cost_per_gib_hour=0,
    )
    live = next(c for c in d.plan_production_supply(rates, budget).candidates if c.mode == "live")
    assert live.prefill_datasets == 20


def test_disk_plan_includes_retained_run_evidence_and_checkpoint_staging() -> None:
    rates = d.ProductionSupplyRates(
        "fixture", 10, 10, 10, 20, 100, decoded_dataset_bytes_upper=1000
    )
    budget = d.ProductionSupplyBudget(
        datasets=10,
        stall_seconds=0,
        storage_bytes=1499,
        cpu_preparation_cost_per_hour=0,
        concurrent_cpu_cost_per_hour=0,
        gpu_allocation_cost_per_hour=1,
        storage_cost_per_gib_hour=0,
        retained_run_bytes=500,
        evidence_bytes_per_dataset=100,
    )
    plan = d.plan_production_supply(rates, budget)
    assert plan.selected_mode is None
    live = next(c for c in plan.candidates if c.mode == "live")
    assert live.storage_bytes == 1500
    assert live.buffer_bytes == 2000
    upfront = next(c for c in plan.candidates if c.mode == "upfront")
    assert upfront.storage_bytes == 2500
