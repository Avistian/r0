"""Implemented recipe union shared by decoding and generation."""

from r0.modules.priors.lib.causal import CausalRecipe
from r0.modules.priors.lib.causal_intervention_records import CausalInterventionRecipe
from r0.modules.priors.lib.compositions import (
    CompositeRecipe,
)
from r0.modules.priors.lib.converted_causal_records import ConvertedCausalRecipe
from r0.modules.priors.lib.direct_forest_recipe import (
    DirectForestRecipe,
    RealizedDirectForestRecipe,
)
from r0.modules.priors.lib.distribution_edge_noise import DistributionScaledEdgeRecipe
from r0.modules.priors.lib.diverse_observation import DiverseObservationRecipe
from r0.modules.priors.lib.dual_targets import (
    DualTargetRecipe,
)
from r0.modules.priors.lib.edge_innovation_sampling import SampledEdgeInnovations
from r0.modules.priors.lib.environment_assembly import EnvironmentAssemblyRecipe
from r0.modules.priors.lib.environment_mixture import EnvironmentMixtureRecipe
from r0.modules.priors.lib.full_hyperprior_intervention import FullHyperpriorInterventionRecipe
from r0.modules.priors.lib.functional_causal import FunctionalCausalRecipe
from r0.modules.priors.lib.gamma_converted import GammaConvertedGraph
from r0.modules.priors.lib.gp_column_output import GPColumnRecipe
from r0.modules.priors.lib.gp_target_environment import (
    GPColumnTargetRecipe,
)
from r0.modules.priors.lib.gp_target_links import GPColumnTargetLink
from r0.modules.priors.lib.hyperprior_graph import HyperpriorGraph
from r0.modules.priors.lib.intervention_chain_records import InterventionChain
from r0.modules.priors.lib.intervention_policy_records import SampledInterventionPolicy
from r0.modules.priors.lib.joint_hyperprior_graph import JointHyperpriorGraph
from r0.modules.priors.lib.mitra_recipe import MitraRecipe, RealizedMitraRecipe
from r0.modules.priors.lib.native_causal import NativeCausalRecipe
from r0.modules.priors.lib.native_vector_records import NativeVectorRecipe
from r0.modules.priors.lib.network_input_view import (
    NetworkInputView,
)
from r0.modules.priors.lib.network_observation_recipe import (
    NetworkObservationRecipe,
)
from r0.modules.priors.lib.network_recipe import (
    NetworkRecipe,
)
from r0.modules.priors.lib.probability_forest_recipe import ProbabilityForestRecipe
from r0.modules.priors.lib.prototype_batch_network import (
    PrototypeBatchNetworkRecipe,
    RealizedPrototypeBatchNetworkRecipe,
)
from r0.modules.priors.lib.recursive_population_dispatch import (
    PopulationRecipe,
)
from r0.modules.priors.lib.reweighted_environment import ReweightedEnvironmentRecipe
from r0.modules.priors.lib.sampled_converted_graph import SampledConvertedGraph
from r0.modules.priors.lib.sampled_functional_graph import SampledFunctionalGraph
from r0.modules.priors.lib.sampled_geometry_graph import SampledGeometryGraph
from r0.modules.priors.lib.sampled_native_graph import SampledNativeGraph
from r0.modules.priors.lib.sampled_native_vector_graph import SampledNativeVectorGraph
from r0.modules.priors.lib.sampled_parent_graph import SampledParentGraph
from r0.modules.priors.lib.sampled_topology_graph import SampledTopologyGraph
from r0.modules.priors.lib.sampling import BaseRecipe
from r0.modules.priors.lib.shared_fit_graph import SharedPopulationGraph
from r0.modules.priors.lib.tabforest_realization import RealizedTabForestRecipe
from r0.modules.priors.lib.tabforest_recipe import TabForestRecipe
from r0.modules.priors.lib.typed_policy_records import SampledTypedInterventionPolicy
from r0.modules.priors.lib.typed_topology_graph import TypedTopologyGraph

type Recipe = (
    EnvironmentMixtureRecipe
    | EnvironmentAssemblyRecipe
    | ReweightedEnvironmentRecipe
    | DistributionScaledEdgeRecipe
    | FullHyperpriorInterventionRecipe
    | InterventionChain
    | DiverseObservationRecipe
    | SharedPopulationGraph
    | ProbabilityForestRecipe
    | SampledEdgeInnovations
    | GammaConvertedGraph
    | PopulationRecipe
    | DirectForestRecipe
    | RealizedDirectForestRecipe
    | MitraRecipe
    | RealizedMitraRecipe
    | TabForestRecipe
    | RealizedTabForestRecipe
    | GPColumnTargetLink
    | GPColumnRecipe
    | GPColumnTargetRecipe
    | PrototypeBatchNetworkRecipe
    | RealizedPrototypeBatchNetworkRecipe
    | NetworkRecipe
    | NetworkObservationRecipe
    | HyperpriorGraph
    | TypedTopologyGraph
    | DualTargetRecipe
    | JointHyperpriorGraph
    | NetworkInputView
    | CausalInterventionRecipe
    | SampledInterventionPolicy
    | SampledTypedInterventionPolicy
    | BaseRecipe
    | ConvertedCausalRecipe
    | SampledConvertedGraph
    | CompositeRecipe
    | CausalRecipe
    | FunctionalCausalRecipe
    | SampledFunctionalGraph
    | SampledParentGraph
    | SampledTopologyGraph
    | SampledGeometryGraph
    | NativeVectorRecipe
    | SampledNativeVectorGraph
    | NativeCausalRecipe
    | SampledNativeGraph
)
