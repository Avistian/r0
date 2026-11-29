"""One task entrypoint and versioned decoder for all implemented training families."""

from typing import Any, cast

from r0.modules.priors.lib.activation_sampling import activation_prior_from_dict
from r0.modules.priors.lib.base_recipe_decoding import base_recipe_from_dict
from r0.modules.priors.lib.categorical_preferences import categorical_preferences_from_dict
from r0.modules.priors.lib.causal import CausalRecipe, causal_node_from_dict, generate_causal
from r0.modules.priors.lib.causal_graph import CausalGraph, CausalGraphPrior
from r0.modules.priors.lib.causal_intervention_records import CausalInterventionRecipe
from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.causal_pipeline import CausalPipelineRecipe
from r0.modules.priors.lib.causal_preferred import PreferredCausalRecipe
from r0.modules.priors.lib.causal_sampled import SampledCausalRecipe
from r0.modules.priors.lib.composition_decoding import expression_from_dict
from r0.modules.priors.lib.compositions import (
    CompositeRecipe,
    FunctionComponent,
    generate_composite,
)
from r0.modules.priors.lib.converted_causal_records import ConvertedCausalRecipe
from r0.modules.priors.lib.converted_decoding import converted_recipe_from_dict
from r0.modules.priors.lib.converted_graph_decoding import converted_graph_from_dict
from r0.modules.priors.lib.converted_output import generate_converted
from r0.modules.priors.lib.dual_targets import (
    DualTargetRecipe,
    decode_dual_target,
    generate_dual_target,
)
from r0.modules.priors.lib.functional_causal import FunctionalCausalRecipe
from r0.modules.priors.lib.functional_causal_decoding import functional_recipe_from_dict
from r0.modules.priors.lib.functional_causal_evaluation import generate_functional_causal
from r0.modules.priors.lib.gamma_converted import GammaConvertedGraph
from r0.modules.priors.lib.gamma_converted_decoding import gamma_converted_from_dict
from r0.modules.priors.lib.gamma_converted_output import generate_gamma_converted
from r0.modules.priors.lib.geometry_graph_decoding import geometry_graph_from_dict
from r0.modules.priors.lib.gp_column_output import GPColumnRecipe, generate_gp_columns
from r0.modules.priors.lib.gp_target_environment import (
    GPColumnTargetRecipe,
    generate_gp_target_environment,
)
from r0.modules.priors.lib.gp_target_links import GPColumnTargetLink, generate_gp_link
from r0.modules.priors.lib.hyperprior_graph import HyperpriorGraph, generate_hyperprior_graph
from r0.modules.priors.lib.inputs import InputDistribution
from r0.modules.priors.lib.intervention_policy_records import SampledInterventionPolicy
from r0.modules.priors.lib.joint_hyperprior_graph import JointHyperpriorGraph
from r0.modules.priors.lib.joint_hyperprior_output import generate_joint_hyperprior_graph
from r0.modules.priors.lib.linear import LinearRecipe
from r0.modules.priors.lib.matrix_preference_prior import CausalMatrixPrior
from r0.modules.priors.lib.native_causal import NativeCausalRecipe
from r0.modules.priors.lib.native_decoding import native_recipe_from_dict
from r0.modules.priors.lib.native_evaluation import generate_native_causal
from r0.modules.priors.lib.native_graph_decoding import native_graph_from_dict
from r0.modules.priors.lib.native_vector_decoding import (
    native_vector_graph_from_dict,
    native_vector_recipe_from_dict,
)
from r0.modules.priors.lib.native_vector_output import generate_native_vector
from r0.modules.priors.lib.native_vector_records import NativeVectorRecipe
from r0.modules.priors.lib.network_input_view import (
    NetworkInputView,
    generate_network_view,
)
from r0.modules.priors.lib.network_observation_recipe import (
    NetworkObservationRecipe,
    generate_network_observations,
)
from r0.modules.priors.lib.network_recipe import (
    NetworkRecipe,
    generate_network,
    network_recipe_from_dict,
)
from r0.modules.priors.lib.node_pipeline import pipeline_from_dict
from r0.modules.priors.lib.parameter_preferences import parameter_preferences_from_dict
from r0.modules.priors.lib.population_recipe_decoding import population_recipe_from_dict
from r0.modules.priors.lib.preference_binding import PreferenceBinding
from r0.modules.priors.lib.prototype_batch_network import (
    PrototypeBatchNetworkRecipe,
    RealizedPrototypeBatchNetworkRecipe,
)
from r0.modules.priors.lib.recipe_types import Recipe as Recipe
from r0.modules.priors.lib.recursive_population_dispatch import (
    POPULATION_RECIPE_TYPES,
    generate_population_recipe,
)
from r0.modules.priors.lib.sampled_converted_graph import SampledConvertedGraph
from r0.modules.priors.lib.sampled_converted_output import generate_sampled_converted
from r0.modules.priors.lib.sampled_functional_graph import SampledFunctionalGraph
from r0.modules.priors.lib.sampled_geometry_graph import SampledGeometryGraph
from r0.modules.priors.lib.sampled_graph_decoding import sampled_graph_from_dict
from r0.modules.priors.lib.sampled_native_graph import SampledNativeGraph
from r0.modules.priors.lib.sampled_native_output import generate_sampled_native
from r0.modules.priors.lib.sampled_native_vector_graph import SampledNativeVectorGraph
from r0.modules.priors.lib.sampled_native_vector_output import generate_sampled_native_vector
from r0.modules.priors.lib.sampled_parent_graph import SampledParentGraph
from r0.modules.priors.lib.sampled_topology_graph import SampledTopologyGraph
from r0.modules.priors.lib.sampling import generate_base_task
from r0.modules.priors.lib.source_activation_sampling import source_activation_selections_from_dict
from r0.modules.priors.lib.source_causal import SourceCausalRecipe
from r0.modules.priors.lib.source_causal_prior import SourceActivationPrior, SourceStageBinding
from r0.modules.priors.lib.source_matrix import SourceMatrixCausalRecipe
from r0.modules.priors.lib.standalone_tree import (
    STANDALONE_TREES,
    generate_standalone_tree,
    standalone_tree_from_dict,
)
from r0.modules.priors.lib.topology_graph_decoding import topology_graph_from_dict
from r0.modules.priors.lib.training_task import TrainingTask
from r0.modules.priors.lib.typed_policy_records import SampledTypedInterventionPolicy
from r0.modules.priors.lib.typed_topology_graph import TypedTopologyGraph
from r0.modules.priors.lib.typed_topology_output import generate_typed_topology


def recipe_from_dict(data: object, *, limits: CausalLimits | None = None) -> Recipe:
    """Decode JSON/TOML fields; caller limits bound frozen functional graph decoding."""
    limits = CausalLimits() if limits is None else limits
    if type(limits) is not CausalLimits:
        raise ValueError("recipe decoding requires caller-owned causal limits")
    if not isinstance(data, dict):
        raise ValueError("recipe must be an object")
    fields = dict(cast(dict[str, Any], data))
    if "version" not in fields and (
        {"request", "population", "seed", "task_id"} <= set(fields)
        or {"source", "rho", "weights", "count_rule", "max_prototypes", "raw_limits"} <= set(fields)
    ):
        raise ValueError("prototype batch archive requires an explicit version")
    version = fields.get("version", "linear-v1")
    standalone = standalone_tree_from_dict(fields, limits=limits)
    if standalone is not None:
        return standalone
    if version == "dual-target-fixed-boundaries-r0-v1":
        return decode_dual_target(fields, limits=limits)
    population = population_recipe_from_dict(fields, limits=limits)
    if population is not None:
        return population
    if version == "standalone-network-innovations-v1":
        from r0.modules.priors.lib.network_innovation_decoding import network_innovation_from_dict

        return network_innovation_from_dict(fields, limits=limits)
    if version in ("prototype-batch-network-request-v1", "prototype-batch-network-realized-v1"):
        from r0.modules.priors.lib.prototype_batch_decoding import prototype_batch_network_from_dict

        return prototype_batch_network_from_dict(data, limits=limits)
    if version == "standalone-network-v1":
        return network_recipe_from_dict(fields, limits=limits)
    if version == "sampled-converted-graph-v1":
        return converted_graph_from_dict(fields, limits=limits)
    if version == "sampled-gamma-converted-r0-v1":
        return gamma_converted_from_dict(fields, limits=limits)
    if version == "converted-causal-v1":
        return converted_recipe_from_dict(fields, limits=limits)
    if version == "sampled-typed-intervention-policy-v1":
        from r0.modules.priors.lib.typed_policy_decoding import typed_policy_from_dict

        return typed_policy_from_dict(data, limits=limits or CausalLimits())
    if version == "sampled-intervention-policy-v1" or (
        "reference_raw" in fields and "runtime" in fields
    ):
        from r0.modules.priors.lib.intervention_policy_decoding import intervention_policy_from_dict

        return intervention_policy_from_dict(data, limits=limits or CausalLimits())
    if version == "causal-intervention-v1":
        from r0.modules.priors.lib.causal_intervention_decoding import intervention_from_dict

        return intervention_from_dict(fields, limits=limits)
    if version == "native-vector-causal-v1":
        return native_vector_recipe_from_dict(fields, limits=limits)
    if version == "sampled-native-vector-graph-v1":
        return native_vector_graph_from_dict(fields, limits=limits)
    if version == "sampled-native-graph-v1":
        return native_graph_from_dict(fields, limits=limits)
    if version == "native-causal-v1":
        return native_recipe_from_dict(fields, limits=limits)
    if version == "sampled-geometry-graph-v1":
        return geometry_graph_from_dict(fields, limits=limits)
    if version == "sampled-topology-graph-v1":
        return topology_graph_from_dict(fields, limits=limits)
    if version == "sampled-parent-graph-v1":
        from r0.modules.priors.lib.parent_graph_decoding import parent_graph_from_dict

        return parent_graph_from_dict(fields, limits=limits)
    if version == "sampled-functional-graph-v1":
        return sampled_graph_from_dict(fields, limits=limits)
    if version in (
        "functional-causal-v1",
        "functional-causal-v2",
        "fitted-functional-causal-v1",
        "xgboost-fitted-functional-causal-v1",
        "sampled-xgboost-functional-causal-v1",
        "sampled-fitted-functional-causal-v1",
        "population-fitted-functional-causal-v1",
        "sampled-population-fitted-functional-causal-v1",
        "support-population-functional-causal-v1",
    ):
        return functional_recipe_from_dict(fields, limits=limits)
    if version in ("causal-v1", "causal-v2"):
        task = recipe_from_dict(fields.get("task", {}))
        if not isinstance(task, LinearRecipe):
            raise ValueError("task controls must use linear-v1 settings")
        fields["task"] = task
        fields["limits"] = CausalLimits(**fields.get("limits", {}))
        if fields.get("topology") is not None:
            topology = dict(fields["topology"])
            prior = dict(topology["prior"])
            prior["layer_widths"] = tuple(prior.get("layer_widths", ()))
            topology["prior"] = CausalGraphPrior(**prior)
            topology["parents"] = tuple(tuple(row) for row in topology["parents"])
            fields["topology"] = CausalGraph(**topology)
        fields["nodes"] = tuple(causal_node_from_dict(item) for item in fields["nodes"])
        for key in ("observed", "target"):
            fields[key] = tuple(tuple(ref) for ref in fields[key])
        if "matrix_prior" in fields:
            matrix_prior = dict(fields["matrix_prior"])
            for key in ("families", "simple_families", "point_laws", "covariance_bases"):
                if key in matrix_prior:
                    matrix_prior[key] = tuple(matrix_prior[key])
            fields["matrix_prior"] = CausalMatrixPrior(**matrix_prior)
            fields["numerical_preferences"] = parameter_preferences_from_dict(
                fields["numerical_preferences"]
            )
            fields["categorical_preferences"] = categorical_preferences_from_dict(
                fields["categorical_preferences"]
            )
            bindings: list[PreferenceBinding] = []
            for raw in fields["preference_bindings"]:
                binding = dict(raw)
                binding["path"] = tuple(binding["path"])
                bindings.append(PreferenceBinding(**binding))
            fields["preference_bindings"] = tuple(bindings)
        if "source_prior" in fields:
            fields["source_prior"] = SourceActivationPrior(**fields["source_prior"])
            fields["source_selections"] = source_activation_selections_from_dict(
                fields["source_selections"]
            )
            fields["rescale_preferences"] = parameter_preferences_from_dict(
                fields["rescale_preferences"]
            )
            fields["source_bindings"] = tuple(
                SourceStageBinding(**b) for b in fields["source_bindings"]
            )
            fields["noise_units"] = tuple(fields["noise_units"])
            if "matrix_prior" in fields:
                fields["matrix_activation_nodes"] = tuple(fields["matrix_activation_nodes"])
                return SourceMatrixCausalRecipe(**fields)
            return SourceCausalRecipe(**fields)
        if "activation_prior" in fields:
            fields["activation_prior"] = activation_prior_from_dict(fields["activation_prior"])
            fields["activation_probabilities"] = tuple(fields["activation_probabilities"])
            if "matrix_prior" in fields:
                return PreferredCausalRecipe(**fields)
            return SampledCausalRecipe(**fields)
        if "pipelines" in fields:
            fields["pipelines"] = tuple(pipeline_from_dict(p) for p in fields["pipelines"])
            return CausalPipelineRecipe(**fields)
        return CausalRecipe(**fields)
    if version == "composite-v1":
        task = recipe_from_dict(fields.get("task", {}))
        if not isinstance(task, LinearRecipe):
            raise ValueError("task controls must use linear-v1 settings")
        fields["task"] = task
        fields["inputs"] = InputDistribution(**fields.get("inputs", {}))
        components: list[FunctionComponent] = []
        for item in fields["components"]:
            component = dict(item)
            child = recipe_from_dict(component.pop("recipe"))
            if isinstance(
                child,
                (
                    CompositeRecipe,
                    CausalRecipe,
                    FunctionalCausalRecipe,
                    SampledParentGraph,
                    SampledFunctionalGraph,
                    SampledTopologyGraph,
                    SampledGeometryGraph,
                    NativeVectorRecipe,
                    SampledNativeVectorGraph,
                    NativeCausalRecipe,
                    SampledNativeGraph,
                ),
            ):
                raise ValueError("nest combinations in expression, not in component recipes")
            component["recipe"] = child
            if "axes" in component:
                component["axes"] = tuple(component["axes"])
            components.append(FunctionComponent(**component))
        fields["components"] = tuple(components)
        fields["expression"] = expression_from_dict(fields.get("expression", 0))
        return CompositeRecipe(**fields)
    return base_recipe_from_dict(fields)


def generate_task(recipe: Recipe, *, seed: int, task_id: int, device: str = "cpu") -> TrainingTask:
    """Generate the selected family without substituting another mechanism."""
    if isinstance(recipe, STANDALONE_TREES):
        return generate_standalone_tree(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, DualTargetRecipe):
        return generate_dual_target(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, GPColumnTargetLink):
        return generate_gp_link(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, GPColumnTargetRecipe):
        return generate_gp_target_environment(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, GPColumnRecipe):
        return generate_gp_columns(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, TypedTopologyGraph):
        return generate_typed_topology(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, JointHyperpriorGraph):
        return generate_joint_hyperprior_graph(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, HyperpriorGraph):
        return generate_hyperprior_graph(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, NetworkObservationRecipe):
        return generate_network_observations(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, POPULATION_RECIPE_TYPES):
        return generate_population_recipe(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, SampledConvertedGraph):
        return generate_sampled_converted(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, GammaConvertedGraph):
        return generate_gamma_converted(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, ConvertedCausalRecipe):
        return generate_converted(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, NetworkInputView):
        return generate_network_view(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, (PrototypeBatchNetworkRecipe, RealizedPrototypeBatchNetworkRecipe)):
        from r0.modules.priors.lib.prototype_batch_output import generate_prototype_batch_network

        return generate_prototype_batch_network(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, NetworkRecipe):
        return generate_network(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, SampledTypedInterventionPolicy):
        from r0.modules.priors.lib.typed_policy_output import generate_typed_policy_task

        return generate_typed_policy_task(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, SampledInterventionPolicy):
        from r0.modules.priors.lib.intervention_policy_output import generate_policy_task

        return generate_policy_task(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, CausalInterventionRecipe):
        from r0.modules.priors.lib.causal_intervention_generation import generate_intervened

        return generate_intervened(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, SampledNativeVectorGraph):
        return generate_sampled_native_vector(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, NativeVectorRecipe):
        return generate_native_vector(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, SampledNativeGraph):
        return generate_sampled_native(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, NativeCausalRecipe):
        return generate_native_causal(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(
        recipe,
        (
            FunctionalCausalRecipe,
            SampledParentGraph,
            SampledFunctionalGraph,
            SampledTopologyGraph,
            SampledGeometryGraph,
        ),
    ):
        return generate_functional_causal(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, CausalRecipe):
        return generate_causal(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, CompositeRecipe):
        return generate_composite(recipe, seed=seed, task_id=task_id, device=device)
    return generate_base_task(recipe, seed=seed, task_id=task_id, device=device)
