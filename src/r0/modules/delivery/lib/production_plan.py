"""Finite supply planning from matched-workload rates; estimates are not qualification."""

import math
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class ProductionSupplyRates:
    """Use conservative rates from one identified model/workload and byte upper bounds.

    Standalone production is measured without the GPU learner. Concurrent production
    includes learner contention and live handoff. Buffered production is a separate
    measurement including serialization and disk writes under reader contention.
    Prepared-file reading includes decoding. Stored bytes include metadata/staging.
    Supply a separate decoded byte bound for in-memory task/episode representation;
    otherwise the stored bound must conservatively cover both representations.
    Caller-supplied rates are scenario inputs until bound to audited measurements.
    """

    workload_identity: str
    standalone_datasets_per_second: float
    concurrent_datasets_per_second: float
    learner_datasets_per_second: float
    read_datasets_per_second: float
    dataset_bytes_upper: int
    buffered_datasets_per_second: float | None = None
    decoded_dataset_bytes_upper: int | None = None

    def __post_init__(self) -> None:
        if type(self.workload_identity) is not str or not self.workload_identity:
            raise ValueError("supply rates require a matched workload identity")
        for name in (
            "standalone_datasets_per_second",
            "learner_datasets_per_second",
            "read_datasets_per_second",
            "concurrent_datasets_per_second",
        ):
            value = getattr(self, name)
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or (value < 0 if name == "concurrent_datasets_per_second" else value <= 0)
            ):
                raise ValueError(f"invalid production rate: {name}")
        if self.buffered_datasets_per_second is not None and (
            type(self.buffered_datasets_per_second) not in (int, float)
            or not math.isfinite(self.buffered_datasets_per_second)
            or self.buffered_datasets_per_second < 0
        ):
            raise ValueError("buffered production must be finite and nonnegative")
        if type(self.dataset_bytes_upper) is not int or not 1 <= self.dataset_bytes_upper < 2**63:
            raise ValueError("dataset byte upper bound must be a positive integer")
        if self.decoded_dataset_bytes_upper is not None and (
            type(self.decoded_dataset_bytes_upper) is not int
            or not 1 <= self.decoded_dataset_bytes_upper < 2**63
        ):
            raise ValueError("decoded dataset byte upper bound must be a positive integer")


@dataclass(frozen=True)
class ProductionSupplyBudget:
    datasets: int
    stall_seconds: float
    storage_bytes: int
    cpu_preparation_cost_per_hour: float
    concurrent_cpu_cost_per_hour: float
    gpu_allocation_cost_per_hour: float
    storage_cost_per_gib_hour: float
    batch_datasets: int = 1
    memory_buffer_bytes: int = 1024**3
    prefetch_batches: int = 2
    gpu_startup_seconds: float = 0.0
    transfer_seconds: float = 0.0
    transfer_cost: float = 0.0
    retained_run_bytes: int = 0
    evidence_bytes_per_dataset: int = 0

    def __post_init__(self) -> None:
        for name in (
            "datasets",
            "batch_datasets",
            "memory_buffer_bytes",
            "prefetch_batches",
            "storage_bytes",
        ):
            value = getattr(self, name)
            if type(value) is not int or not 1 <= value < 2**63:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("retained_run_bytes", "evidence_bytes_per_dataset"):
            value = getattr(self, name)
            if type(value) is not int or not 0 <= value < 2**63:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.datasets % self.batch_datasets:
            raise ValueError("planned datasets must contain complete optimizer batches")
        for name in (
            "stall_seconds",
            "cpu_preparation_cost_per_hour",
            "concurrent_cpu_cost_per_hour",
            "gpu_allocation_cost_per_hour",
            "storage_cost_per_gib_hour",
            "gpu_startup_seconds",
            "transfer_seconds",
            "transfer_cost",
        ):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")


@dataclass(frozen=True)
class ProductionSupplyCandidate:
    mode: Literal["live", "buffered", "upfront"]
    feasible: bool
    reasons: tuple[str, ...]
    prefill_datasets: int
    preparation_seconds: float
    training_seconds: float
    storage_bytes: int
    buffer_bytes: int
    estimated_cost: float


@dataclass(frozen=True)
class ProductionSupplyPlan:
    workload_identity: str
    selected_mode: Literal["live", "buffered", "upfront"] | None
    candidates: tuple[ProductionSupplyCandidate, ...]
    status: str = "SCENARIO_ONLY"
    version: str = "production-supply-plan-v1"


def plan_production_supply(
    rates: ProductionSupplyRates, budget: ProductionSupplyBudget
) -> ProductionSupplyPlan:
    """Compare only modes capable of serving the finite segment without a supply gap.

    Buffer RAM excludes generator/model/interpreter workspace. GPU price is the
    whole allocation rate; concurrent CPU price is incremental, zero if included.
    Transfer finishes before GPU allocation. Storage is conservatively charged at
    peak occupancy throughout preparation, transfer, startup and training. These
    estimates exclude unknown failure/retry costs and do not authorize execution.
    """
    rates.__post_init__()
    budget.__post_init__()
    count, batch = budget.datasets, budget.batch_datasets
    consume = rates.learner_datasets_per_second
    produce = rates.concurrent_datasets_per_second
    buffered_produce = rates.buffered_datasets_per_second or 0.0
    training = count / consume
    if not math.isfinite(training):
        raise ValueError("finite segment duration cannot be represented")

    def batches(value: float) -> int:
        if not math.isfinite(value):
            raise ValueError("required prefill cannot be represented")
        return min(count, max(batch, math.ceil(value / batch) * batch))

    reserve = consume * budget.stall_seconds
    initial = {
        "live": batches(batch + reserve),
        "buffered": batches(
            max(float(batch), count - buffered_produce * (count - batch) / consume) + reserve
        ),
        "upfront": count,
    }
    candidates: list[ProductionSupplyCandidate] = []
    for mode in ("live", "buffered", "upfront"):
        prefill = initial[mode]
        reasons: list[str] = []
        if mode == "live" and produce < consume:
            reasons.append("concurrent producer is slower than the learner")
        if mode == "buffered" and buffered_produce == 0:
            reasons.append("no measured concurrent disk producer; use upfront preparation")
        if mode != "live" and rates.read_datasets_per_second < consume:
            reasons.append("prepared-data reading/decoding is slower than the learner")
        storage = 0 if mode == "live" else prefill * rates.dataset_bytes_upper
        storage += budget.retained_run_bytes + count * budget.evidence_bytes_per_dataset
        reader_slots = min(count, batch * budget.prefetch_batches)
        buffered = max(prefill, reader_slots) if mode == "live" else reader_slots
        memory = buffered * (rates.decoded_dataset_bytes_upper or rates.dataset_bytes_upper)
        if storage > budget.storage_bytes:
            reasons.append("required inventory and retained run data exceed storage capacity")
        if memory > budget.memory_buffer_bytes:
            reasons.append("reader inventory exceeds reserved buffer RAM")
        preparation = prefill / rates.standalone_datasets_per_second
        gpu_seconds = training + budget.gpu_startup_seconds
        retention = preparation + budget.transfer_seconds + gpu_seconds
        cpu_during = 0.0 if mode == "upfront" or prefill == count else gpu_seconds
        cost = (
            preparation * budget.cpu_preparation_cost_per_hour
            + cpu_during * budget.concurrent_cpu_cost_per_hour
            + gpu_seconds * budget.gpu_allocation_cost_per_hour
            + (storage / 1024**3) * retention * budget.storage_cost_per_gib_hour
        ) / 3600 + budget.transfer_cost
        if not math.isfinite(preparation) or not math.isfinite(cost):
            raise ValueError("preparation time or cost cannot be represented")
        candidates.append(
            ProductionSupplyCandidate(
                mode,
                not reasons,
                tuple(reasons),
                prefill,
                preparation,
                training,
                storage,
                memory,
                cost,
            )
        )
    feasible = [candidate for candidate in candidates if candidate.feasible]
    selected = (
        min(feasible, key=lambda candidate: candidate.estimated_cost).mode if feasible else None
    )
    return ProductionSupplyPlan(rates.workload_identity, selected, tuple(candidates))
