"""Dispatch retained per-row populations without reducing their lifecycle envelope."""

from r0.modules.priors.lib.batch_graph_task import BatchGraphRecipe, generate_batch_graph_task
from r0.modules.priors.lib.batch_intervention_output import generate_batch_intervention
from r0.modules.priors.lib.batch_intervention_records import BatchGraphIntervention
from r0.modules.priors.lib.batch_policy_output import generate_sampled_batch_policy
from r0.modules.priors.lib.batch_policy_records import SampledBatchPolicy
from r0.modules.priors.lib.calibrated_population_intervention import (
    CalibratedPopulationIntervention,
)
from r0.modules.priors.lib.calibrated_population_query import CalibratedPopulationQuery
from r0.modules.priors.lib.class_frequency_task import (
    ClassFrequencyRecipe,
    generate_class_frequency_task,
)
from r0.modules.priors.lib.gp_chain_output import generate_gp_chain
from r0.modules.priors.lib.gp_chain_records import GPInterventionChain
from r0.modules.priors.lib.gp_policy_output import generate_gp_policy
from r0.modules.priors.lib.gp_policy_records import SampledGPRootPolicy
from r0.modules.priors.lib.gp_root_calibration import GPRootCalibration, generate_calibrated_gp_root
from r0.modules.priors.lib.gp_root_dags import GPRootDAGRecipe, generate_gp_root_dag
from r0.modules.priors.lib.gp_root_intervention import GPRootIntervention
from r0.modules.priors.lib.gp_root_intervention_output import generate_gp_root_intervention
from r0.modules.priors.lib.gp_root_query import GPRootCalibrationQuery
from r0.modules.priors.lib.i2_batch_geometry import SampledI2BatchGeometry
from r0.modules.priors.lib.i2_batch_output import generate_i2_batch
from r0.modules.priors.lib.i2_converted_geometry import SampledI2ConvertedGeometry
from r0.modules.priors.lib.i2_converted_output import generate_i2_converted
from r0.modules.priors.lib.i2_geometry import SampledI2Geometry
from r0.modules.priors.lib.i2_geometry_output import generate_i2_geometry
from r0.modules.priors.lib.i2_typed_batch_geometry import SampledI2TypedBatch
from r0.modules.priors.lib.i2_typed_batch_output import generate_i2_typed_batch
from r0.modules.priors.lib.paper_class_boundaries import (
    PaperClassBoundaryRecipe,
    generate_paper_boundaries,
)
from r0.modules.priors.lib.population_chain_output import generate_population_chain
from r0.modules.priors.lib.population_chain_records import PopulationInterventionChain
from r0.modules.priors.lib.population_policy_output import generate_population_policy
from r0.modules.priors.lib.population_policy_records import SampledPopulationPolicy
from r0.modules.priors.lib.population_recipe_decoding import (
    population_recipe_from_dict as population_recipe_from_dict,
)
from r0.modules.priors.lib.population_target_calibration import CalibratedPopulationGraph
from r0.modules.priors.lib.population_xgboost_chain_output import generate_population_xgboost_chain
from r0.modules.priors.lib.population_xgboost_chain_records import (
    PopulationXGBoostInterventionChain,
)
from r0.modules.priors.lib.population_xgboost_policy_output import (
    generate_population_xgboost_policy,
)
from r0.modules.priors.lib.population_xgboost_policy_records import SampledPopulationXGBoostPolicy
from r0.modules.priors.lib.recursive_population_graph_intervention import (
    RecursivePopulationGraphIntervention,
)
from r0.modules.priors.lib.recursive_population_graph_records import RecursivePopulationGraph
from r0.modules.priors.lib.recursive_population_intervention import RecursivePopulationIntervention
from r0.modules.priors.lib.recursive_population_records import RecursivePopulationRecipe
from r0.modules.priors.lib.tabicl_addressed_source import TabICLAddressedSource
from r0.modules.priors.lib.tabicl_addressed_source_output import generate_tabicl_addressed_source
from r0.modules.priors.lib.tabicl_causal_mlp import TabICLCausalMLP
from r0.modules.priors.lib.tabicl_causal_output import generate_tabicl_causal_mlp
from r0.modules.priors.lib.tabicl_converted_mlp import TabICLConvertedMLP
from r0.modules.priors.lib.tabicl_converted_output import generate_tabicl_converted_mlp
from r0.modules.priors.lib.tabicl_fixed_mlp import TabICLAddressedMLP
from r0.modules.priors.lib.tabicl_fixed_output import generate_tabicl_addressed_mlp
from r0.modules.priors.lib.tabicl_fixed_scm import TabICLAddressedSCM
from r0.modules.priors.lib.tabicl_fixed_scm_output import generate_tabicl_addressed_scm
from r0.modules.priors.lib.tabicl_population_network import TabICLPopulationNetwork
from r0.modules.priors.lib.tabicl_population_output import generate_tabicl_population_network
from r0.modules.priors.lib.tabicl_retry_output import generate_tabicl_retried_source
from r0.modules.priors.lib.tabicl_retry_records import TabICLRetriedSource
from r0.modules.priors.lib.tabicl_scalar_mlp import TabICLScalarMLP
from r0.modules.priors.lib.tabicl_scalar_output import generate_tabicl_scalar_mlp
from r0.modules.priors.lib.tabicl_subgroup_tree import TabICLSubgroupTree
from r0.modules.priors.lib.tabicl_subgroup_tree_output import generate_tabicl_subgroup_tree
from r0.modules.priors.lib.training_task import TrainingTask
from r0.modules.priors.lib.typed_batch_task import TypedBatchGraphRecipe, generate_typed_batch_task
from r0.modules.priors.lib.warmup_batch_task import WarmupBatchRecipe, generate_warmup_batch_task
from r0.modules.priors.lib.xgboost_population_graph import XGBoostPopulationGraph
from r0.modules.priors.lib.xgboost_population_output import generate_xgboost_population_graph

type PopulationRecipe = (
    SampledI2TypedBatch
    | SampledI2ConvertedGeometry
    | SampledI2BatchGeometry
    | SampledI2Geometry
    | TabICLRetriedSource
    | TabICLAddressedSource
    | TabICLCausalMLP
    | TabICLAddressedSCM
    | TabICLSubgroupTree
    | TabICLAddressedMLP
    | TabICLConvertedMLP
    | TabICLScalarMLP
    | TabICLPopulationNetwork
    | ClassFrequencyRecipe
    | PaperClassBoundaryRecipe
    | WarmupBatchRecipe
    | TypedBatchGraphRecipe
    | SampledBatchPolicy
    | BatchGraphIntervention
    | BatchGraphRecipe
    | SampledPopulationPolicy
    | PopulationInterventionChain
    | GPInterventionChain
    | SampledGPRootPolicy
    | GPRootIntervention
    | GPRootCalibrationQuery
    | PopulationXGBoostInterventionChain
    | SampledPopulationXGBoostPolicy
    | XGBoostPopulationGraph
    | GPRootCalibration
    | GPRootDAGRecipe
    | CalibratedPopulationQuery
    | CalibratedPopulationGraph
    | CalibratedPopulationIntervention
    | RecursivePopulationRecipe
    | RecursivePopulationIntervention
    | RecursivePopulationGraph
    | RecursivePopulationGraphIntervention
)

POPULATION_RECIPE_TYPES = (
    SampledI2Geometry,
    SampledI2TypedBatch,
    SampledI2ConvertedGeometry,
    SampledI2BatchGeometry,
    TabICLRetriedSource,
    TabICLAddressedSource,
    TabICLCausalMLP,
    TabICLAddressedSCM,
    TabICLSubgroupTree,
    TabICLAddressedMLP,
    TabICLConvertedMLP,
    TabICLScalarMLP,
    TabICLPopulationNetwork,
    ClassFrequencyRecipe,
    PaperClassBoundaryRecipe,
    WarmupBatchRecipe,
    TypedBatchGraphRecipe,
    SampledBatchPolicy,
    BatchGraphIntervention,
    BatchGraphRecipe,
    SampledPopulationPolicy,
    PopulationInterventionChain,
    GPInterventionChain,
    SampledGPRootPolicy,
    GPRootIntervention,
    GPRootCalibrationQuery,
    PopulationXGBoostInterventionChain,
    SampledPopulationXGBoostPolicy,
    XGBoostPopulationGraph,
    GPRootCalibration,
    GPRootDAGRecipe,
    CalibratedPopulationQuery,
    CalibratedPopulationGraph,
    CalibratedPopulationIntervention,
    RecursivePopulationRecipe,
    RecursivePopulationIntervention,
    RecursivePopulationGraph,
    RecursivePopulationGraphIntervention,
)


def generate_population_recipe(
    recipe: PopulationRecipe,
    *,
    seed: int,
    task_id: int,
    device: str,
) -> TrainingTask:
    if isinstance(recipe, SampledI2TypedBatch):
        return generate_i2_typed_batch(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, SampledI2ConvertedGeometry):
        return generate_i2_converted(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, SampledI2BatchGeometry):
        return generate_i2_batch(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, SampledBatchPolicy):
        return generate_sampled_batch_policy(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, BatchGraphIntervention):
        return generate_batch_intervention(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, SampledI2Geometry):
        return generate_i2_geometry(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, TabICLRetriedSource):
        return generate_tabicl_retried_source(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, TabICLAddressedSource):
        return generate_tabicl_addressed_source(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, TabICLCausalMLP):
        return generate_tabicl_causal_mlp(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, TabICLAddressedSCM):
        return generate_tabicl_addressed_scm(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, TabICLSubgroupTree):
        return generate_tabicl_subgroup_tree(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, TabICLAddressedMLP):
        return generate_tabicl_addressed_mlp(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, TabICLConvertedMLP):
        return generate_tabicl_converted_mlp(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, TabICLScalarMLP):
        return generate_tabicl_scalar_mlp(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, TabICLPopulationNetwork):
        return generate_tabicl_population_network(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, PaperClassBoundaryRecipe):
        return generate_paper_boundaries(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, ClassFrequencyRecipe):
        return generate_class_frequency_task(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, WarmupBatchRecipe):
        return generate_warmup_batch_task(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, TypedBatchGraphRecipe):
        return generate_typed_batch_task(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, BatchGraphRecipe):
        return generate_batch_graph_task(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, PopulationXGBoostInterventionChain):
        return generate_population_xgboost_chain(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, SampledPopulationXGBoostPolicy):
        return generate_population_xgboost_policy(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, XGBoostPopulationGraph):
        return generate_xgboost_population_graph(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, SampledPopulationPolicy):
        return generate_population_policy(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, PopulationInterventionChain):
        return generate_population_chain(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, GPInterventionChain):
        return generate_gp_chain(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, SampledGPRootPolicy):
        return generate_gp_policy(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, GPRootIntervention):
        return generate_gp_root_intervention(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, (GPRootCalibration, GPRootCalibrationQuery)):
        return generate_calibrated_gp_root(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, GPRootDAGRecipe):
        return generate_gp_root_dag(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, CalibratedPopulationQuery):
        from r0.modules.priors.lib.calibrated_query_output import generate_calibrated_query

        return generate_calibrated_query(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, CalibratedPopulationIntervention):
        from r0.modules.priors.lib.calibrated_population_intervention_output import (
            generate_calibrated_intervention,
        )

        return generate_calibrated_intervention(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, CalibratedPopulationGraph):
        from r0.modules.priors.lib.population_calibrated_output import (
            generate_calibrated_population,
        )

        return generate_calibrated_population(recipe, seed=seed, task_id=task_id, device=device)
    if isinstance(recipe, RecursivePopulationGraphIntervention):
        from r0.modules.priors.lib.recursive_population_graph_intervention import (
            generate_population_graph_intervention,
        )

        return generate_population_graph_intervention(
            recipe, seed=seed, task_id=task_id, device=device
        )
    if isinstance(recipe, RecursivePopulationGraph):
        from r0.modules.priors.lib.recursive_population_graph_output import (
            generate_recursive_population_graph,
        )

        return generate_recursive_population_graph(
            recipe, seed=seed, task_id=task_id, device=device
        )
    if isinstance(recipe, RecursivePopulationIntervention):
        from r0.modules.priors.lib.recursive_population_intervention import (
            generate_population_intervention,
        )

        return generate_population_intervention(recipe, seed=seed, task_id=task_id, device=device)
    from r0.modules.priors.lib.recursive_population_output import generate_recursive_population

    return generate_recursive_population(recipe, seed=seed, task_id=task_id, device=device)
