"""Bounded contextual prefixes retain whole row populations and ordered forest receipts."""

from dataclasses import asdict, dataclass

from r0.modules.priors.lib.intervention_chain_records import MAX_CHAIN_STEPS, ChainPolicyReceipt
from r0.modules.priors.lib.population_policy_records import SOURCE_TYPES, PopulationPolicySource
from r0.modules.priors.lib.recursive_forest_sampling import SampledRecursiveForest
from r0.modules.priors.lib.recursive_population_graph_records import RecursivePopulationGraph
from r0.modules.priors.lib.representatives import record_fingerprint


@dataclass(frozen=True, slots=True)
class PopulationInterventionChainStep:
    parent_id: str
    basis: str
    policy: ChainPolicyReceipt
    samples: tuple[SampledRecursiveForest, ...]
    version: str = "row-population-chain-step-r0-v1"


@dataclass(frozen=True, slots=True)
class PopulationInterventionChain:
    source: PopulationPolicySource
    steps: tuple[PopulationInterventionChainStep, ...]
    version: str = "row-population-chain-r0-v1"

    def __post_init__(self) -> None:
        if (
            type(self.source) not in SOURCE_TYPES
            or type(self.steps) is not tuple
            or not 1 <= len(self.steps) <= MAX_CHAIN_STEPS
            or self.version != "row-population-chain-r0-v1"
        ):
            raise ValueError("Row chain requires a whole source and one to sixteen steps")
        parent = record_fingerprint(asdict(self.source))
        for step in self.steps:
            if (
                type(step) is not PopulationInterventionChainStep
                or step.version != "row-population-chain-step-r0-v1"
                or step.basis not in ("origin", "current")
                or step.parent_id != parent
                or type(step.policy) is not ChainPolicyReceipt
                or step.policy.version != "chain-contextual-typed-policy-r0-v1"
                or type(step.samples) is not tuple
                or len(step.samples) != len(self.original.bindings)
                or any(type(s) is not SampledRecursiveForest for s in step.samples)
            ):
                raise ValueError("Row chain step differs from immediate parent or bindings")
            parent = record_fingerprint((parent, asdict(step)))

    @property
    def original(self) -> RecursivePopulationGraph:
        return (
            self.source
            if isinstance(self.source, RecursivePopulationGraph)
            else self.source.original
        )

    @property
    def task(self):
        return self.original.task

    @property
    def limits(self):
        return self.source.limits

    @property
    def identity(self) -> str:
        parent = record_fingerprint(asdict(self.source))
        for step in self.steps:
            parent = record_fingerprint((parent, asdict(step)))
        return parent

    def validate_replay(self) -> None:
        from r0.modules.priors.lib.population_chain_decoding import population_chain_from_dict

        population_chain_from_dict(asdict(self), limits=self.limits)
