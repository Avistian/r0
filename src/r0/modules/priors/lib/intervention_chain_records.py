"""Bounded policy prefixes retain one origin and explicit immediate-parent links."""

from dataclasses import asdict, dataclass

from r0.modules.priors.lib.causal_intervention_records import CausalInterventionRecipe
from r0.modules.priors.lib.converted_causal_records import ConvertedCausalRecipe
from r0.modules.priors.lib.fitted_graph import FittedFunctionalCausalRecipe
from r0.modules.priors.lib.fitted_population_graph import PopulationFittedGraph
from r0.modules.priors.lib.functional_causal import (
    CalibratedFunctionalCausalRecipe,
    FunctionalCausalRecipe,
)
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot
from r0.modules.priors.lib.native_causal import NativeCausalRecipe
from r0.modules.priors.lib.native_vector_records import NativeVectorRecipe
from r0.modules.priors.lib.raw_draw_records import RawDrawRecord
from r0.modules.priors.lib.representatives import record_fingerprint
from r0.modules.priors.lib.sampled_fitted_graph import SampledFittedFunctionalCausalRecipe
from r0.modules.priors.lib.sampled_population_graph import SampledPopulationFittedGraph
from r0.modules.priors.lib.sampled_xgboost_graph import SampledXGBoostGraph
from r0.modules.priors.lib.typed_policy_records import TypedInterventionBounds
from r0.modules.priors.lib.typed_policy_request import TypedInterventionPolicyRequest
from r0.modules.priors.lib.xgboost_fit_graph import XGBoostFittedGraph

type ChainOrigin = (
    FunctionalCausalRecipe | NativeCausalRecipe | NativeVectorRecipe | ConvertedCausalRecipe
)
ORIGIN_TYPES = (
    FittedFunctionalCausalRecipe,
    SampledFittedFunctionalCausalRecipe,
    PopulationFittedGraph,
    SampledPopulationFittedGraph,
    XGBoostFittedGraph,
    SampledXGBoostGraph,
    CalibratedFunctionalCausalRecipe,
    FunctionalCausalRecipe,
    NativeCausalRecipe,
    NativeVectorRecipe,
    ConvertedCausalRecipe,
)
MAX_CHAIN_STEPS = 16


@dataclass(frozen=True, slots=True)
class ChainPolicyReceipt:
    """A contextual receipt can only be replayed with its retained chain prefix."""

    request: TypedInterventionPolicyRequest
    selected: tuple[int, ...]
    bounds: tuple[TypedInterventionBounds, ...]
    reference_seed: int
    runtime: CausalInterventionRecipe
    initial: tuple[GeneratorSnapshot, ...]
    final: tuple[GeneratorSnapshot, ...]
    raw: tuple[RawDrawRecord, ...]
    reference_raw: tuple[RawDrawRecord, ...]
    version: str = "chain-contextual-typed-policy-r0-v1"


@dataclass(frozen=True, slots=True)
class InterventionChainStep:
    parent_id: str
    basis: str
    policy: ChainPolicyReceipt
    version: str = "intervention-chain-step-r0-v1"


@dataclass(frozen=True, slots=True)
class InterventionChain:
    origin: ChainOrigin
    steps: tuple[InterventionChainStep, ...]
    version: str = "intervention-chain-r0-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "intervention-chain-r0-v1"
            or type(self.origin) not in ORIGIN_TYPES
            or type(self.steps) is not tuple
            or not 1 <= len(self.steps) <= MAX_CHAIN_STEPS
        ):
            raise ValueError("chain requires an ordinary causal origin and one to sixteen steps")
        parent = record_fingerprint(asdict(self.origin))
        for step in self.steps:
            if (
                type(step) is not InterventionChainStep
                or step.version != "intervention-chain-step-r0-v1"
                or type(step.policy) is not ChainPolicyReceipt
                or step.policy.version != "chain-contextual-typed-policy-r0-v1"
                or step.basis not in ("origin", "current")
                or step.parent_id != parent
            ):
                raise ValueError("chain step differs from its immediate parent")
            parent = record_fingerprint((parent, asdict(step)))

    @property
    def task(self):
        return self.origin.task

    @property
    def identity(self) -> str:
        parent = record_fingerprint(asdict(self.origin))
        for step in self.steps:
            parent = record_fingerprint((parent, asdict(step)))
        return parent

    def validate_replay(self) -> None:
        from r0.modules.priors.lib.intervention_chain_sampling import validate_chain

        validate_chain(self)
