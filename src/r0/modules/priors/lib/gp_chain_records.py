"""Bounded GP policy prefixes retain the whole source and each actual population."""

from dataclasses import asdict, dataclass

from r0.modules.priors.lib.gp_column_population import GPColumnPopulation
from r0.modules.priors.lib.gp_root_calibration import GPRootCalibration
from r0.modules.priors.lib.gp_root_dags import GPRootDAGRecipe
from r0.modules.priors.lib.gp_root_intervention import GPRootInterventionSource
from r0.modules.priors.lib.gp_root_query import GPRootCalibrationQuery
from r0.modules.priors.lib.intervention_chain_records import MAX_CHAIN_STEPS, ChainPolicyReceipt
from r0.modules.priors.lib.representatives import record_fingerprint

GP_CHAIN_SOURCES = (GPRootDAGRecipe, GPRootCalibration, GPRootCalibrationQuery)


@dataclass(frozen=True, slots=True)
class GPInterventionChainStep:
    parent_id: str
    basis: str
    policy: ChainPolicyReceipt
    reference_population: GPColumnPopulation | None
    population: GPColumnPopulation
    version: str = "gp-intervention-chain-step-r0-v1"


@dataclass(frozen=True, slots=True)
class GPInterventionChain:
    source: GPRootInterventionSource
    steps: tuple[GPInterventionChainStep, ...]
    version: str = "gp-intervention-chain-r0-v1"

    def __post_init__(self) -> None:
        if (
            type(self.source) not in GP_CHAIN_SOURCES
            or type(self.steps) is not tuple
            or not 1 <= len(self.steps) <= MAX_CHAIN_STEPS
            or self.version != "gp-intervention-chain-r0-v1"
        ):
            raise ValueError("GP chain requires a complete GP source and one to sixteen steps")
        parent = record_fingerprint(asdict(self.source))
        for step in self.steps:
            if (
                type(step) is not GPInterventionChainStep
                or step.version != "gp-intervention-chain-step-r0-v1"
                or step.basis not in ("origin", "current")
                or step.parent_id != parent
                or type(step.policy) is not ChainPolicyReceipt
                or step.policy.version != "chain-contextual-typed-policy-r0-v1"
                or type(step.population) is not GPColumnPopulation
                or step.reference_population is not None
                and type(step.reference_population) is not GPColumnPopulation
            ):
                raise ValueError("GP chain step differs from its immediate parent or population")
            parent = record_fingerprint((parent, asdict(step)))

    @property
    def original(self) -> GPRootDAGRecipe:
        return self.source if isinstance(self.source, GPRootDAGRecipe) else self.source.original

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
        from r0.modules.priors.lib.gp_chain_decoding import gp_chain_from_dict

        gp_chain_from_dict(asdict(self), limits=self.limits)
