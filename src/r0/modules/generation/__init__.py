"""Persistent generation outputs shared by local and hosted run entrypoints."""

from r0.modules.generation.lib.adaptive_coverage import (
    AdaptiveCoveragePolicy as AdaptiveCoveragePolicy,
)
from r0.modules.generation.lib.adaptive_coverage import (
    AdaptiveCoverageState as AdaptiveCoverageState,
)
from r0.modules.generation.lib.adaptive_coverage import (
    SealedCoverageFeedback as SealedCoverageFeedback,
)
from r0.modules.generation.lib.adaptive_coverage import (
    adaptive_coverage_from_json as adaptive_coverage_from_json,
)
from r0.modules.generation.lib.adaptive_coverage import (
    advance_adaptive_coverage as advance_adaptive_coverage,
)
from r0.modules.generation.lib.adaptive_coverage import (
    replay_adaptive_coverage as replay_adaptive_coverage,
)
from r0.modules.generation.lib.adaptive_coverage import (
    verify_adaptive_feedback as verify_adaptive_feedback,
)
from r0.modules.generation.lib.adaptive_runs import (
    inspect_adaptive_coverage as inspect_adaptive_coverage,
)
from r0.modules.generation.lib.adaptive_runs import load_adaptive_coverage as load_adaptive_coverage
from r0.modules.generation.lib.adaptive_runs import run_adaptive_shard as run_adaptive_shard
from r0.modules.generation.lib.adaptive_runs import (
    write_adaptive_coverage as write_adaptive_coverage,
)
from r0.modules.generation.lib.adaptive_runs import (
    write_next_adaptive_coverage as write_next_adaptive_coverage,
)
from r0.modules.generation.lib.adaptive_signals import (
    AdaptiveSignalPolicy as AdaptiveSignalPolicy,
)
from r0.modules.generation.lib.adaptive_signals import (
    AdaptiveSignalState as AdaptiveSignalState,
)
from r0.modules.generation.lib.adaptive_signals import (
    adaptive_signals_from_json as adaptive_signals_from_json,
)
from r0.modules.generation.lib.adaptive_signals import (
    advance_adaptive_signals as advance_adaptive_signals,
)
from r0.modules.generation.lib.adaptive_signals import (
    replay_adaptive_signals as replay_adaptive_signals,
)
from r0.modules.generation.lib.adaptive_signals import (
    verify_adaptive_signals as verify_adaptive_signals,
)
from r0.modules.generation.lib.campaign import generator_campaign as generator_campaign
from r0.modules.generation.lib.categorical_source import (
    categorical_source_request as categorical_source_request,
)
from r0.modules.generation.lib.categorical_source import (
    select_categorical_request as select_categorical_request,
)
from r0.modules.generation.lib.causal_pairs import load_causal_pair as load_causal_pair
from r0.modules.generation.lib.causal_pairs import save_causal_pair as save_causal_pair
from r0.modules.generation.lib.class_frequency_construction import (
    class_frequency_construction as class_frequency_construction,
)
from r0.modules.generation.lib.config import load_request as load_request
from r0.modules.generation.lib.config import load_request_document as load_request_document
from r0.modules.generation.lib.construction import GraphConstruction as GraphConstruction
from r0.modules.generation.lib.content_audit import index_coverage_shard as index_coverage_shard
from r0.modules.generation.lib.content_audit import task_content_signature as task_content_signature
from r0.modules.generation.lib.correlated_mixture import (
    CorrelatedCoverageMixturePrior as CorrelatedCoverageMixturePrior,
)
from r0.modules.generation.lib.cost_allocation import CostAwareAllocation as CostAwareAllocation
from r0.modules.generation.lib.cost_allocation import (
    GenerationCostEstimate as GenerationCostEstimate,
)
from r0.modules.generation.lib.cost_allocation import allocate_cost_aware as allocate_cost_aware
from r0.modules.generation.lib.cost_allocation import (
    cost_allocation_from_json as cost_allocation_from_json,
)
from r0.modules.generation.lib.cost_runs import inspect_cost_allocation as inspect_cost_allocation
from r0.modules.generation.lib.cost_runs import load_cost_allocation as load_cost_allocation
from r0.modules.generation.lib.cost_runs import run_cost_aware_shard as run_cost_aware_shard
from r0.modules.generation.lib.cost_runs import write_cost_allocation as write_cost_allocation
from r0.modules.generation.lib.coverage import (
    CoverageAllocation as CoverageAllocation,
)
from r0.modules.generation.lib.coverage import (
    CoveragePlan as CoveragePlan,
)
from r0.modules.generation.lib.coverage import (
    CoverageShard as CoverageShard,
)
from r0.modules.generation.lib.coverage import (
    CoverageStratum as CoverageStratum,
)
from r0.modules.generation.lib.coverage import (
    coverage_allocations as coverage_allocations,
)
from r0.modules.generation.lib.coverage import (
    coverage_plan_from_json as coverage_plan_from_json,
)
from r0.modules.generation.lib.coverage import (
    coverage_shard as coverage_shard,
)
from r0.modules.generation.lib.coverage import (
    planned_coverage as planned_coverage,
)
from r0.modules.generation.lib.coverage import (
    run_coverage_shard as run_coverage_shard,
)
from r0.modules.generation.lib.coverage_hierarchy import CoverageHierarchy as CoverageHierarchy
from r0.modules.generation.lib.coverage_pilot import (
    inspect_coverage_pilot as inspect_coverage_pilot,
)
from r0.modules.generation.lib.coverage_replacements import (
    replacement_coverage as replacement_coverage,
)
from r0.modules.generation.lib.coverage_replacements import (
    seal_coverage as seal_coverage,
)
from r0.modules.generation.lib.coverage_report import inspect_coverage as inspect_coverage
from r0.modules.generation.lib.coverage_report import (
    inspect_coverage_shard as inspect_coverage_shard,
)
from r0.modules.generation.lib.curriculum import CurriculumPhase as CurriculumPhase
from r0.modules.generation.lib.curriculum import CurriculumPlan as CurriculumPlan
from r0.modules.generation.lib.curriculum import CurriculumShard as CurriculumShard
from r0.modules.generation.lib.curriculum import curriculum_phase_plan as curriculum_phase_plan
from r0.modules.generation.lib.curriculum import (
    curriculum_plan_from_json as curriculum_plan_from_json,
)
from r0.modules.generation.lib.curriculum import curriculum_shard as curriculum_shard
from r0.modules.generation.lib.curriculum import planned_curriculum as planned_curriculum
from r0.modules.generation.lib.curriculum_runs import inspect_curriculum as inspect_curriculum
from r0.modules.generation.lib.curriculum_runs import load_curriculum_plan as load_curriculum_plan
from r0.modules.generation.lib.curriculum_runs import run_curriculum_shard as run_curriculum_shard
from r0.modules.generation.lib.dataset_geometry import (
    DatasetGeometryPlan as DatasetGeometryPlan,
)
from r0.modules.generation.lib.dataset_geometry import (
    GeometryDraw as GeometryDraw,
)
from r0.modules.generation.lib.dataset_geometry import (
    GeometryParameter as GeometryParameter,
)
from r0.modules.generation.lib.dataset_geometry import (
    GeometryScalarLaw as GeometryScalarLaw,
)
from r0.modules.generation.lib.dataset_geometry import (
    SampledDatasetGeometry as SampledDatasetGeometry,
)
from r0.modules.generation.lib.dataset_geometry import (
    dataset_geometry_request as dataset_geometry_request,
)
from r0.modules.generation.lib.dataset_geometry import (
    sample_dataset_geometry as sample_dataset_geometry,
)
from r0.modules.generation.lib.dataset_geometry import (
    verify_dataset_geometry as verify_dataset_geometry,
)
from r0.modules.generation.lib.failure_evidence import (
    verify_failure_evidence as verify_failure_evidence,
)
from r0.modules.generation.lib.groups import GroupLimitError as GroupLimitError
from r0.modules.generation.lib.groups import GroupReceipt as GroupReceipt
from r0.modules.generation.lib.groups import save_group as save_group
from r0.modules.generation.lib.groups import verify_group as verify_group
from r0.modules.generation.lib.job import JobResult as JobResult
from r0.modules.generation.lib.job import run_guarded as run_guarded
from r0.modules.generation.lib.job import run_guarded_document as run_guarded_document
from r0.modules.generation.lib.learning_curves import LearningCurveProtocol as LearningCurveProtocol
from r0.modules.generation.lib.learning_curves import probe_learning_curve as probe_learning_curve
from r0.modules.generation.lib.loading import load_group as load_group
from r0.modules.generation.lib.m2_classification import (
    M2ComponentBinding as M2ComponentBinding,
)
from r0.modules.generation.lib.m2_classification import (
    mitra_v2_classification_request as mitra_v2_classification_request,
)
from r0.modules.generation.lib.measured_feedback import (
    collect_synthetic_feedback as collect_synthetic_feedback,
)
from r0.modules.generation.lib.measured_feedback import (
    run_measured_coverage_pilot as run_measured_coverage_pilot,
)
from r0.modules.generation.lib.measured_feedback import (
    verify_synthetic_feedback as verify_synthetic_feedback,
)
from r0.modules.generation.lib.missingness_request import ObservationRequest as ObservationRequest
from r0.modules.generation.lib.mixture_runs import inspect_mixture as inspect_mixture
from r0.modules.generation.lib.mixture_runs import load_sampled_mixture as load_sampled_mixture
from r0.modules.generation.lib.mixture_runs import run_mixture_shard as run_mixture_shard
from r0.modules.generation.lib.mixture_sampling import CoverageMixturePrior as CoverageMixturePrior
from r0.modules.generation.lib.mixture_sampling import (
    SampledCoverageMixture as SampledCoverageMixture,
)
from r0.modules.generation.lib.mixture_sampling import (
    sample_coverage_mixture as sample_coverage_mixture,
)
from r0.modules.generation.lib.mixture_sampling import (
    sampled_mixture_from_json as sampled_mixture_from_json,
)
from r0.modules.generation.lib.near_duplicates import near_duplicate_report as near_duplicate_report
from r0.modules.generation.lib.observation_failure_evidence import (
    load_observation_failure_source as load_observation_failure_source,
)
from r0.modules.generation.lib.observation_sampling import (
    SampledObservationRequest as SampledObservationRequest,
)
from r0.modules.generation.lib.observation_sampling import (
    observation_policy_from_sample as observation_policy_from_sample,
)
from r0.modules.generation.lib.observation_sampling import (
    observation_request_from_sample as observation_request_from_sample,
)
from r0.modules.generation.lib.observation_sampling import (
    sample_observation_policy as sample_observation_policy,
)
from r0.modules.generation.lib.observation_sampling import (
    sample_observation_request as sample_observation_request,
)
from r0.modules.generation.lib.official_config import TabICLv2Config as TabICLv2Config
from r0.modules.generation.lib.official_generator import TabICLv2Generator as TabICLv2Generator
from r0.modules.generation.lib.online_coverage import OnlineCoverageItem as OnlineCoverageItem
from r0.modules.generation.lib.online_coverage import OnlineCoverageStream as OnlineCoverageStream
from r0.modules.generation.lib.online_coverage_state import (
    OnlineCoverageState as OnlineCoverageState,
)
from r0.modules.generation.lib.online_state import OnlineStreamState as OnlineStreamState
from r0.modules.generation.lib.online_stream import OnlineDatasetItem as OnlineDatasetItem
from r0.modules.generation.lib.online_stream import OnlineDatasetStream as OnlineDatasetStream
from r0.modules.generation.lib.online_stream import (
    generate_requested_task as generate_requested_task,
)
from r0.modules.generation.lib.online_stream import task_matches_request as task_matches_request
from r0.modules.generation.lib.production_components import (
    production_family_components as production_family_components,
)
from r0.modules.generation.lib.requested_inspection import (
    explain_requested_task as explain_requested_task,
)
from r0.modules.generation.lib.requests import RecipeSampling as RecipeSampling
from r0.modules.generation.lib.requests import RunRequest as RunRequest
from r0.modules.generation.lib.requests import request_from_dict as request_from_dict
from r0.modules.generation.lib.requests import selected_recipe as selected_recipe
from r0.modules.generation.lib.runs import RunSummary as RunSummary
from r0.modules.generation.lib.runs import run_generation as run_generation
from r0.modules.generation.lib.simulator_observation import (
    SimulatorObservationRequest as SimulatorObservationRequest,
)
from r0.modules.generation.lib.simulator_observation import (
    bind_simulator_observation as bind_simulator_observation,
)
from r0.modules.generation.lib.solvability_records import (
    SolvabilitySelection as SolvabilitySelection,
)
from r0.modules.generation.lib.solvability_records import (
    SolvabilitySelectionPlan as SolvabilitySelectionPlan,
)
from r0.modules.generation.lib.solvability_selection import (
    select_solvability_reports as select_solvability_reports,
)
from r0.modules.generation.lib.solvability_selection import (
    solvability_selection_from_dict as solvability_selection_from_dict,
)
from r0.modules.generation.lib.synthetic_probes import (
    SyntheticProbeProtocol as SyntheticProbeProtocol,
)
from r0.modules.generation.lib.synthetic_probes import (
    probe_context as probe_context,
)
from r0.modules.generation.lib.task_agreement import task_agreement_report as task_agreement_report
from r0.modules.generation.lib.task_construction import (
    per_task_construction as per_task_construction,
)
from r0.modules.generation.lib.tree_ensemble_coupling import (
    TreeEnsembleCoupling as TreeEnsembleCoupling,
)
from r0.modules.generation.lib.tree_ensemble_prior import TreeEnsemblePrior as TreeEnsemblePrior
from r0.modules.generation.lib.variable_subsets import (
    VariableSubsetCandidate as VariableSubsetCandidate,
)
from r0.modules.generation.lib.variable_subsets import (
    VariableSubsetPlan as VariableSubsetPlan,
)
from r0.modules.generation.lib.variable_subsets import (
    VariableSubsetSelection as VariableSubsetSelection,
)
from r0.modules.generation.lib.variable_subsets import (
    select_variable_subsets as select_variable_subsets,
)
from r0.modules.generation.lib.variable_subsets import (
    verify_variable_subset_selection as verify_variable_subset_selection,
)
from r0.modules.priors.lib.observation_hyperprior import (
    ObservationHyperprior as ObservationHyperprior,
)
from r0.modules.priors.lib.observation_hyperprior import (
    ObservationParameterPrior as ObservationParameterPrior,
)
from r0.modules.priors.lib.observation_hyperprior import ObservationRegime as ObservationRegime
from r0.modules.priors.lib.observation_hyperprior import (
    SampledObservationRegime as SampledObservationRegime,
)
from r0.modules.priors.lib.observation_hyperprior import (
    observation_hyperprior_from_dict as observation_hyperprior_from_dict,
)
from r0.modules.priors.lib.observation_hyperprior import (
    sample_observation_regime as sample_observation_regime,
)
from r0.modules.priors.lib.observation_hyperprior import (
    sampled_observation_from_json as sampled_observation_from_json,
)
from r0.modules.priors.lib.probability_forest import (
    CorrelatedProbabilityLeafPrior as CorrelatedProbabilityLeafPrior,
)
from r0.modules.priors.lib.probability_forest import ProbabilityLeafPrior as ProbabilityLeafPrior
from r0.modules.priors.lib.probability_forest import (
    pool_leaf_probabilities as pool_leaf_probabilities,
)
from r0.modules.priors.lib.probability_forest_recipe import (
    ProbabilityForestRecipe as ProbabilityForestRecipe,
)
from r0.modules.priors.lib.simulator_driver import (
    SimulatorDriver as SimulatorDriver,
)
from r0.modules.priors.lib.simulator_driver import (
    extract_simulator_driver as extract_simulator_driver,
)
from r0.modules.priors.lib.simulator_driver import (
    validate_simulator_driver as validate_simulator_driver,
)

from .lib.dataset_family import dataset_family_from_record as dataset_family_from_record
from .lib.dataset_family import dataset_family_request as dataset_family_request
from .lib.dataset_family import select_dataset_family as select_dataset_family
from .lib.family_binding import construction_family_mechanism as construction_family_mechanism
from .lib.family_components import dataset_family_components as dataset_family_components
from .lib.mixture_table import MixtureTable as MixtureTable
from .lib.mixture_table import gate as _mixture_gate
from .lib.mixture_table import mixture_numeric as mixture_numeric
from .lib.mixture_table import observe as observe
from .lib.ordered_observation_request import (
    OrderedObservationRequest as OrderedObservationRequest,
)
from .lib.ordered_observation_request import (
    ordered_observation_request_from_dict as ordered_observation_request_from_dict,
)
from .lib.quality_retry import source_quality_request as source_quality_request
from .lib.split_inventory import SplitInventory as SplitInventory
from .lib.split_inventory import routing_signal as routing_signal
from .lib.split_ranking import RankedDraw as RankedDraw
from .lib.split_requests import SplitRequest as SplitRequest
from .lib.task_construction import resolve_task_construction as resolve_task_construction
from .lib.training_mixture import MixtureProposal as MixtureProposal
from .lib.training_mixture import TrainingMixture as TrainingMixture

# Shared baseline for context-only mixture admission.
mixture_gate = _mixture_gate
