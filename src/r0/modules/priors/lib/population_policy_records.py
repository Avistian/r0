"""Contextual policy receipts retain a whole row-owned population source."""

from dataclasses import asdict, dataclass

from r0.modules.priors.lib.calibrated_population_intervention import (
    CalibratedPopulationIntervention,
)
from r0.modules.priors.lib.calibrated_population_query import CalibratedPopulationQuery
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot
from r0.modules.priors.lib.population_target_calibration import CalibratedPopulationGraph
from r0.modules.priors.lib.raw_draw_records import RawDrawRecord
from r0.modules.priors.lib.recursive_population_graph_intervention import (
    RecursivePopulationGraphIntervention,
)
from r0.modules.priors.lib.recursive_population_graph_records import RecursivePopulationGraph
from r0.modules.priors.lib.typed_policy_records import TypedInterventionBounds
from r0.modules.priors.lib.typed_policy_request import TypedInterventionPolicyRequest

type PopulationPolicySource = (
    RecursivePopulationGraph | CalibratedPopulationGraph | CalibratedPopulationQuery
)
SOURCE_TYPES = (RecursivePopulationGraph, CalibratedPopulationGraph, CalibratedPopulationQuery)


@dataclass(frozen=True, slots=True)
class SampledPopulationPolicy:
    source: PopulationPolicySource
    request: TypedInterventionPolicyRequest
    selected: tuple[int, ...]
    bounds: tuple[TypedInterventionBounds, ...]
    source_fingerprint: str
    runtime: RecursivePopulationGraphIntervention | CalibratedPopulationIntervention
    initial: tuple[GeneratorSnapshot, ...]
    final: tuple[GeneratorSnapshot, ...]
    raw: tuple[RawDrawRecord, ...]
    version: str = "sampled-row-population-policy-r0-v1"

    @property
    def task(self):
        return self.source.task

    @property
    def limits(self):
        return self.request.limits

    @property
    def original(self):
        return (
            self.source
            if isinstance(self.source, RecursivePopulationGraph)
            else self.source.original
        )

    def validate_replay(self) -> None:
        from r0.modules.priors.lib.population_policy_output import population_policy_from_dict

        population_policy_from_dict(asdict(self), limits=self.limits)
