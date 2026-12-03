"""Frozen requests and receipts for actual-batch hard policy selection."""

import math
from dataclasses import asdict, dataclass

from r0.modules.priors.lib.batch_graph_task import BatchGraphRecipe
from r0.modules.priors.lib.batch_intervention_records import BatchGraphIntervention
from r0.modules.priors.lib.causal_intervention_records import HardIntervention
from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot
from r0.modules.priors.lib.raw_draw_records import RawDrawLimits, RawDrawRecord
from r0.modules.priors.lib.typed_batch_task import TypedBatchGraphRecipe
from r0.modules.priors.lib.typed_policy_locations import InterventionPolicyLocation


@dataclass(frozen=True, slots=True)
class BatchInterventionPolicyRequest:
    source: BatchGraphRecipe | TypedBatchGraphRecipe
    locations: tuple[InterventionPolicyLocation, ...]
    eligibility: tuple[int, ...] = ()
    count: int | None = None
    fraction: float = 0.05
    limits: CausalLimits = CausalLimits()
    raw_limits: RawDrawLimits = RawDrawLimits()
    version: str = "batch-intervention-policy-request-v1"

    def __post_init__(self) -> None:
        from r0.modules.priors.lib.batch_policy_admission import admit_batch_policy_request

        if (
            type(self.source) not in (BatchGraphRecipe, TypedBatchGraphRecipe)
            or type(self.locations) is not tuple
            or type(self.eligibility) is not tuple
            or any(type(a) is not InterventionPolicyLocation for a in self.locations)
            or type(self.limits) is not CausalLimits
            or type(self.raw_limits) is not RawDrawLimits
        ):
            raise ValueError("batch policy requires frozen source, locations and limits")
        admit_batch_policy_request(asdict(self), limits=self.limits)

    @property
    def eligible(self):
        return self.eligibility or tuple(dict.fromkeys(a.node for a in self.locations))

    @property
    def selected_count(self):
        return (
            self.count if self.count is not None else math.ceil(self.fraction * len(self.eligible))
        )


@dataclass(frozen=True, slots=True)
class BatchPolicyBounds:
    location: int
    reference_stage: str
    minimum: tuple[float, ...]
    maximum: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class SampledBatchPolicy:
    request: BatchInterventionPolicyRequest
    selected: tuple[int, ...]
    bounds: tuple[BatchPolicyBounds, ...]
    interventions: tuple[HardIntervention, ...]
    initial: tuple[GeneratorSnapshot, ...]
    final: tuple[GeneratorSnapshot, ...]
    raw: tuple[RawDrawRecord, ...]
    version: str = "sampled-batch-intervention-policy-v1"

    def __post_init__(self) -> None:
        if (
            type(self.request) is not BatchInterventionPolicyRequest
            or self.version != "sampled-batch-intervention-policy-v1"
            or any(
                type(items) is not tuple
                for items in (
                    self.selected,
                    self.bounds,
                    self.interventions,
                    self.initial,
                    self.final,
                    self.raw,
                )
            )
        ):
            raise ValueError("sampled batch policy requires frozen request and receipt tuples")

    @property
    def source(self):
        return self.request.source

    @property
    def task(self):
        return self.source.task

    @property
    def limits(self):
        return self.request.limits

    @property
    def runtime(self):
        return BatchGraphIntervention(self.source, self.interventions)
