"""Matched counterfactuals retain a whole original fitted batch population."""

from dataclasses import asdict, dataclass

from r0.modules.priors.lib.batch_graph_task import BatchGraphRecipe
from r0.modules.priors.lib.causal_intervention_records import HardIntervention, SoftIntervention
from r0.modules.priors.lib.typed_batch_task import TypedBatchGraphRecipe


@dataclass(frozen=True, slots=True)
class BatchGraphIntervention:
    source: BatchGraphRecipe | TypedBatchGraphRecipe
    interventions: tuple[HardIntervention | SoftIntervention, ...]
    mode: str = "matched"
    version: str = "matched-batch-graph-intervention-v1"

    def __post_init__(self) -> None:
        from r0.modules.priors.lib.batch_intervention_decoding import admit_batch_intervention

        if type(self.source) not in (BatchGraphRecipe, TypedBatchGraphRecipe):
            raise ValueError("matched batch policy requires its whole original first pass")
        if type(self.interventions) is not tuple or any(
            type(c) not in (HardIntervention, SoftIntervention) for c in self.interventions
        ):
            raise ValueError("batch interventions must be frozen explicit changes")
        admit_batch_intervention(asdict(self), limits=self.limits)

    @property
    def task(self):
        return self.source.task

    @property
    def limits(self):
        return self.source.limits
