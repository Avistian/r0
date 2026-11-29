"""Public frozen-function exports."""

from r0.modules.priors.lib.batch_quantile_buckets import (
    BatchQuantileBuckets,
    batch_quantile_buckets_from_dict,
    fit_batch_quantile_buckets,
)
from r0.modules.priors.lib.categorical_model_tree import (
    CategorySubsetSplit,
    categorical_model_tree_recipe,
    sample_category_subset_splits,
)
from r0.modules.priors.lib.category_subset import category_subset_activation
from r0.modules.priors.lib.direct_forest_recipe import (
    DirectForestRecipe,
    RealizedDirectForestRecipe,
)
from r0.modules.priors.lib.fitted_graph import (
    FittedFunctionalCausalRecipe as FittedFunctionalCausalRecipe,
)
from r0.modules.priors.lib.fitted_graph import (
    FittedNodeFit as FittedNodeFit,
)
from r0.modules.priors.lib.fitted_graph import (
    sample_fitted_graph as sample_fitted_graph,
)
from r0.modules.priors.lib.fitted_tree_evaluation import (
    inspect_fitted_tree_scores as inspect_fitted_tree_scores,
)
from r0.modules.priors.lib.fitted_tree_fitting import (
    FittedTreeRealization as FittedTreeRealization,
)
from r0.modules.priors.lib.fitted_tree_fitting import (
    fit_fitted_tree as fit_fitted_tree,
)
from r0.modules.priors.lib.fitted_tree_plan import FittedTreePlan as FittedTreePlan
from r0.modules.priors.lib.fitted_tree_records import (
    FittedSplitTable as FittedSplitTable,
)
from r0.modules.priors.lib.fitted_tree_records import (
    FittedTreeOutput as FittedTreeOutput,
)
from r0.modules.priors.lib.fitted_tree_records import (
    FrozenFittedTreeFunction as FrozenFittedTreeFunction,
)
from r0.modules.priors.lib.forest_sampling_plan import ForestSamplingPlan, fitted_plan_from_dict
from r0.modules.priors.lib.frozen_function_composites import (
    FrozenDiscretizationFunction as FrozenDiscretizationFunction,
)
from r0.modules.priors.lib.frozen_function_composites import FrozenEMFunction as FrozenEMFunction
from r0.modules.priors.lib.frozen_function_composites import FrozenMLPFunction as FrozenMLPFunction
from r0.modules.priors.lib.frozen_function_composites import (
    FrozenProductFunction as FrozenProductFunction,
)
from r0.modules.priors.lib.frozen_function_decoding import (
    frozen_function_from_dict as frozen_function_from_dict,
)
from r0.modules.priors.lib.frozen_function_evaluation import FrozenFunction as FrozenFunction
from r0.modules.priors.lib.frozen_function_evaluation import (
    admit_frozen_function as admit_frozen_function,
)
from r0.modules.priors.lib.frozen_function_evaluation import (
    evaluate_frozen_function as evaluate_frozen_function,
)
from r0.modules.priors.lib.frozen_function_primitives import (
    FrozenLinearFunction as FrozenLinearFunction,
)
from r0.modules.priors.lib.frozen_function_primitives import (
    FrozenQuadraticFunction as FrozenQuadraticFunction,
)
from r0.modules.priors.lib.frozen_function_primitives import FrozenRFFFunction as FrozenRFFFunction
from r0.modules.priors.lib.frozen_function_primitives import (
    FrozenTreeFunction as FrozenTreeFunction,
)
from r0.modules.priors.lib.frozen_kumo_product import FrozenKumoProductFunction
from r0.modules.priors.lib.generation_errors import (
    GenerationResourceError as GenerationResourceError,
)
from r0.modules.priors.lib.generation_errors import (
    MomentCertificationError as MomentCertificationError,
)
from r0.modules.priors.lib.generation_errors import (
    NumericalGenerationError as NumericalGenerationError,
)
from r0.modules.priors.lib.imputation import (
    ImputationSpec,
    imputation_specs_from_dict,
    impute_observation,
)
from r0.modules.priors.lib.latent_confounding import (
    LatentConfoundingPlan,
    apply_latent_confounding,
    latent_confounding_from_dict,
)
from r0.modules.priors.lib.measurement_observation import measurement_stages_from_dict
from r0.modules.priors.lib.measurement_pipeline import (
    MeasurementDraw,
    MeasurementStage,
    draw_measurements,
)
from r0.modules.priors.lib.missing_observation import (
    ObservationTruth,
    observe_missingness,
    restore_observation_source,
    validate_missing_observation,
)
from r0.modules.priors.lib.missingness import (
    MissingnessDraw,
    MissingnessPlan,
    draw_missingness,
    missingness_plan_from_dict,
    missingness_plan_record,
)
from r0.modules.priors.lib.missingness_censor import MissingnessCensor
from r0.modules.priors.lib.mitra_population import (
    MitraPredictionPopulation,
    generate_mitra_population,
    mitra_population_from_dict,
    predict_mitra_population,
)
from r0.modules.priors.lib.mitra_recipe import MitraRecipe, RealizedMitraRecipe
from r0.modules.priors.lib.mixed_feature_population import (
    MixedFeaturePlan,
    MixedFeaturePopulation,
    mixed_feature_population_from_dict,
    sample_mixed_features,
)
from r0.modules.priors.lib.mixed_model_tree import NumericProjectionSplit, mixed_model_tree_recipe
from r0.modules.priors.lib.model_leaf_tree import model_leaf_tree_recipe
from r0.modules.priors.lib.network_recipe import NetworkRecipe as NetworkRecipe
from r0.modules.priors.lib.network_sampling import sample_network as sample_network
from r0.modules.priors.lib.network_sampling_records import (
    NetworkSamplingRequest as NetworkSamplingRequest,
)
from r0.modules.priors.lib.network_sampling_records import SampledNetwork as SampledNetwork
from r0.modules.priors.lib.oblique_tree import oblique_tree_recipe
from r0.modules.priors.lib.observation_encoding import (
    ColumnEncoding,
    EncodedObservation,
    column_encodings_from_dict,
    encode_observation_columns,
)
from r0.modules.priors.lib.quantile_map import (
    FittedQuantileMap,
    fit_quantile_map,
    fitted_quantile_map_from_dict,
)
from r0.modules.priors.lib.quantile_observation import QuantileColumnSpec, quantile_specs_from_dict
from r0.modules.priors.lib.query_shift import (
    QueryShiftSpec,
    apply_query_shifts,
    query_shift_specs_from_dict,
)
from r0.modules.priors.lib.score_ensemble import score_ensemble_recipe
from r0.modules.priors.lib.soft_tree import SoftTreeBranch, compile_soft_tree
from r0.modules.priors.lib.structural_network import FrozenNetworkFunction as FrozenNetworkFunction
from r0.modules.priors.lib.structural_network import NetworkAffine as NetworkAffine
from r0.modules.priors.lib.structural_network import NetworkBlock as NetworkBlock
from r0.modules.priors.lib.structural_network import NetworkProjection as NetworkProjection
from r0.modules.priors.lib.support_moments import (
    SupportMomentSpec,
    apply_support_moments,
    support_moment_specs_from_dict,
)
from r0.modules.priors.lib.support_target_transform import apply_support_target_transform
from r0.modules.priors.lib.tabforest_realization import RealizedTabForestRecipe
from r0.modules.priors.lib.tabforest_recipe import TabForestRecipe
from r0.modules.priors.lib.target_mixture_noise import TargetMixtureNoisePlan, TargetNoiseComponent
from r0.modules.priors.lib.target_noise import (
    TargetNoisePlan,
    draw_target_noise,
    target_noise_from_dict,
)
from r0.modules.priors.lib.target_transform import (
    SupportTargetTransformPlan,
    TargetTransformPlan,
    apply_target_transform,
    target_transform_from_dict,
)
from r0.modules.priors.lib.tree_extension_decoding import (
    sampled_tree_extension_from_dict,
    tree_extension_request_from_dict,
)
from r0.modules.priors.lib.tree_extension_sampling import (
    SampledTreeExtension,
    TreeExtensionRequest,
    sample_tree_extension,
)
from r0.modules.priors.lib.xgboost_fit_decoding import (
    xgboost_fit_from_dict as xgboost_fit_from_dict,
)
from r0.modules.priors.lib.xgboost_fit_graph import XGBoostFittedGraph as XGBoostFittedGraph
from r0.modules.priors.lib.xgboost_fit_graph import XGBoostNodeFit as XGBoostNodeFit
from r0.modules.priors.lib.xgboost_fit_graph import with_xgboost_fits as with_xgboost_fits
from r0.modules.priors.lib.xgboost_fit_plan import XGBoostFitPlan as XGBoostFitPlan
from r0.modules.priors.lib.xgboost_fitting import XGBoostFit as XGBoostFit
from r0.modules.priors.lib.xgboost_fitting import fit_xgboost as fit_xgboost
from r0.modules.priors.lib.xgboost_population_construction import (
    construct_xgboost_population as construct_xgboost_population,
)
from r0.modules.priors.lib.xgboost_population_construction import (
    xgboost_population_construction_matches as xgboost_population_construction_matches,
)
from r0.modules.priors.lib.xgboost_population_decoding import (
    population_xgboost_fit_from_dict as population_xgboost_fit_from_dict,
)
from r0.modules.priors.lib.xgboost_population_fit import (
    PopulationXGBoostFit as PopulationXGBoostFit,
)
from r0.modules.priors.lib.xgboost_population_fit import (
    fit_population_xgboost as fit_population_xgboost,
)
from r0.modules.priors.lib.xgboost_population_graph import (
    PopulationXGBoostNodeFit as PopulationXGBoostNodeFit,
)
from r0.modules.priors.lib.xgboost_population_graph import (
    XGBoostPopulationGraph as XGBoostPopulationGraph,
)
from r0.modules.priors.lib.xgboost_population_graph import (
    fit_xgboost_population_graph as fit_xgboost_population_graph,
)
from r0.modules.priors.lib.xgboost_population_graph_decoding import (
    xgboost_population_graph_from_dict as xgboost_population_graph_from_dict,
)
from r0.modules.priors.lib.xgboost_population_plan import (
    PopulationXGBoostPlan as PopulationXGBoostPlan,
)
from r0.modules.priors.lib.xgboost_population_task import (
    validate_xgboost_population_task as validate_xgboost_population_task,
)
from r0.modules.priors.lib.xgboost_vector import FrozenXGBoostVector as FrozenXGBoostVector
from r0.modules.priors.lib.xgboost_vector import XGBoostVectorTree as XGBoostVectorTree
from r0.modules.priors.lib.xgboost_vector import evaluate_xgboost_vector as evaluate_xgboost_vector
from r0.modules.priors.lib.xgboost_vector_export import (
    export_xgboost_vector as export_xgboost_vector,
)

__all__ = [
    "ForestSamplingPlan",
    "fitted_plan_from_dict",
    "sampled_tree_extension_from_dict",
    "TreeExtensionRequest",
    "SampledTreeExtension",
    "sample_tree_extension",
    "model_leaf_tree_recipe",
    "category_subset_activation",
    "oblique_tree_recipe",
    "SoftTreeBranch",
    "compile_soft_tree",
    "XGBoostNodeFit",
    "XGBoostFittedGraph",
    "with_xgboost_fits",
    "XGBoostFitPlan",
    "XGBoostFit",
    "fit_xgboost",
    "xgboost_fit_from_dict",
    "FrozenXGBoostVector",
    "XGBoostVectorTree",
    "export_xgboost_vector",
    "evaluate_xgboost_vector",
    "FrozenKumoProductFunction",
    "inspect_fitted_tree_scores",
    "FittedFunctionalCausalRecipe",
    "FittedNodeFit",
    "sample_fitted_graph",
    "FrozenDiscretizationFunction",
    "FrozenEMFunction",
    "FrozenMLPFunction",
    "FrozenProductFunction",
    "frozen_function_from_dict",
    "FrozenFunction",
    "admit_frozen_function",
    "evaluate_frozen_function",
    "FrozenLinearFunction",
    "FrozenQuadraticFunction",
    "FrozenRFFFunction",
    "FrozenTreeFunction",
    "FittedTreePlan",
    "FittedTreeRealization",
    "fit_fitted_tree",
    "FrozenFittedTreeFunction",
    "FittedSplitTable",
    "FittedTreeOutput",
]

__all__ += [
    "PopulationXGBoostPlan",
    "PopulationXGBoostFit",
    "fit_population_xgboost",
    "population_xgboost_fit_from_dict",
]

__all__ += [
    "XGBoostPopulationGraph",
    "PopulationXGBoostNodeFit",
    "fit_xgboost_population_graph",
    "xgboost_population_graph_from_dict",
]

__all__ += ["validate_xgboost_population_task"]

__all__ += ["construct_xgboost_population", "xgboost_population_construction_matches"]


__all__ += ["tree_extension_request_from_dict"]

__all__ += ["CategorySubsetSplit", "categorical_model_tree_recipe", "sample_category_subset_splits"]

__all__ += ["score_ensemble_recipe"]

__all__ += ["MissingnessDraw", "MissingnessPlan", "draw_missingness"]

__all__ += ["ObservationTruth", "observe_missingness", "validate_missing_observation"]

__all__ += ["restore_observation_source"]

__all__ += ["MeasurementDraw", "MeasurementStage", "draw_measurements"]

__all__ += ["measurement_stages_from_dict"]

__all__ += ["ColumnEncoding", "EncodedObservation", "encode_observation_columns"]

__all__ += ["column_encodings_from_dict"]


__all__ += ["NumericProjectionSplit", "mixed_model_tree_recipe"]

__all__ += ["FittedQuantileMap", "fit_quantile_map", "fitted_quantile_map_from_dict"]

__all__ += ["QuantileColumnSpec", "quantile_specs_from_dict"]

__all__ += ["GenerationResourceError", "MomentCertificationError"]

__all__ += ["MissingnessCensor", "missingness_plan_from_dict", "missingness_plan_record"]

__all__ += ["TargetNoisePlan", "draw_target_noise", "target_noise_from_dict"]

__all__ += [
    "BatchQuantileBuckets",
    "batch_quantile_buckets_from_dict",
    "fit_batch_quantile_buckets",
]

__all__ += ["TabForestRecipe", "RealizedTabForestRecipe"]

__all__ += [
    "MitraPredictionPopulation",
    "generate_mitra_population",
    "predict_mitra_population",
    "mitra_population_from_dict",
]

__all__ += ["MitraRecipe", "RealizedMitraRecipe"]

__all__ += ["NumericalGenerationError"]

__all__ += [
    "MixedFeaturePlan",
    "MixedFeaturePopulation",
    "sample_mixed_features",
    "mixed_feature_population_from_dict",
]

__all__ += ["DirectForestRecipe", "RealizedDirectForestRecipe"]

__all__ += ["TargetTransformPlan", "apply_target_transform", "target_transform_from_dict"]


__all__ += ["SupportMomentSpec", "apply_support_moments", "support_moment_specs_from_dict"]

__all__ += ["ImputationSpec", "imputation_specs_from_dict", "impute_observation"]

__all__ += ["SupportTargetTransformPlan", "apply_support_target_transform"]


__all__ += ["TargetMixtureNoisePlan", "TargetNoiseComponent"]

__all__ += ["QueryShiftSpec", "apply_query_shifts", "query_shift_specs_from_dict"]

__all__ += ["LatentConfoundingPlan", "apply_latent_confounding", "latent_confounding_from_dict"]
