"""Source-qualified TabICL activation and retained-population entry points."""

from r0.modules.priors.lib.i2_batch_geometry import (
    I2BatchGeometryRequest,
    SampledI2BatchGeometry,
    sample_i2_batch_geometry,
)
from r0.modules.priors.lib.i2_converted_geometry import (
    I2ConvertedGeometryRequest,
    SampledI2ConvertedGeometry,
    sample_i2_converted_geometry,
)
from r0.modules.priors.lib.i2_exhaustion import I2ProposalExhaustedError
from r0.modules.priors.lib.i2_geometry import (
    I2GeometryRequest,
    I2ParentGeometryRequest,
    I2PipelineGeometryRequest,
    SampledI2Geometry,
    SampledI2ParentGeometry,
    SampledI2PipelineGeometry,
    sample_i2_geometry,
)
from r0.modules.priors.lib.i2_graph_proposal_sampling import sample_i2_graph_proposals
from r0.modules.priors.lib.i2_graph_proposals import I2GraphProposalRequest, SampledI2GraphProposals
from r0.modules.priors.lib.i2_typed_batch_geometry import (
    I2TypedBatchRequest,
    SampledI2TypedBatch,
    sample_i2_typed_batch,
)
from r0.modules.priors.lib.tabicl_activation_choice import (
    TabICLActivationChoice,
    sample_tabicl_activation_choice,
)
from r0.modules.priors.lib.tabicl_addressed_source import (
    TabICLAddressedSource,
    sample_tabicl_addressed_source,
)
from r0.modules.priors.lib.tabicl_addressing import TabICLAddressing, TabICLTaskAddress
from r0.modules.priors.lib.tabicl_causal_mlp import TabICLCausalMLP, sample_tabicl_causal_mlp
from r0.modules.priors.lib.tabicl_causal_output import tabicl_causal_mlp_from_dict
from r0.modules.priors.lib.tabicl_class_count import (
    TabICLClassCount,
    sample_tabicl_class_count_record,
)
from r0.modules.priors.lib.tabicl_conversion_decoding import tabicl_conversion_from_dict
from r0.modules.priors.lib.tabicl_conversion_options import TabICLConversionOptions
from r0.modules.priors.lib.tabicl_conversion_record import (
    SampledTabICLConversion,
    sample_tabicl_conversion,
)
from r0.modules.priors.lib.tabicl_converted_mlp import (
    TabICLConvertedMLP,
    convert_tabicl_scalar_mlp,
)
from r0.modules.priors.lib.tabicl_filter import TabICLFilterOptions
from r0.modules.priors.lib.tabicl_fixed_mlp import (
    TabICLAddressedMLP,
    TabICLFixedMLPRequest,
    sample_tabicl_addressed_mlp,
)
from r0.modules.priors.lib.tabicl_fixed_scm import (
    TabICLAddressedSCM,
    TabICLFixedSCMRequest,
    sample_tabicl_addressed_scm,
)
from r0.modules.priors.lib.tabicl_fourier import sample_tabicl_fourier_activation
from r0.modules.priors.lib.tabicl_group_decoding import (
    tabicl_group_prior_from_dict,
    tabicl_subgroup_from_dict,
)
from r0.modules.priors.lib.tabicl_group_prior import (
    TabICLGroupPrior,
    TabICLSubgroup,
    sample_tabicl_group_prior,
    sample_tabicl_subgroup,
)
from r0.modules.priors.lib.tabicl_population_network import (
    TabICLActivationOptions,
    TabICLPopulationNetwork,
    sample_tabicl_population_network,
)
from r0.modules.priors.lib.tabicl_random_scale import sample_tabicl_random_scale
from r0.modules.priors.lib.tabicl_retry_records import TabICLRetriedSource
from r0.modules.priors.lib.tabicl_retry_request import TabICLRetryRequest
from r0.modules.priors.lib.tabicl_retry_sampling import sample_tabicl_retried_source
from r0.modules.priors.lib.tabicl_scalar_decoding import tabicl_scalar_mlp_from_dict
from r0.modules.priors.lib.tabicl_scalar_mlp import TabICLScalarMLP, sample_tabicl_scalar_mlp
from r0.modules.priors.lib.tabicl_selector import sample_tabicl_activation_pipelines
from r0.modules.priors.lib.tabicl_shape_decoding import tabicl_shape_from_dict
from r0.modules.priors.lib.tabicl_shape_options import TabICLShapeOptions
from r0.modules.priors.lib.tabicl_shape_records import TabICLShapeRecord
from r0.modules.priors.lib.tabicl_shape_sampling import sample_tabicl_shape
from r0.modules.priors.lib.tabicl_sine import sample_tabicl_sine
from r0.modules.priors.lib.tabicl_source_request import TabICLSourceRequest
from r0.modules.priors.lib.tabicl_subgroup_tree import (
    TabICLSubgroupTree,
    sample_tabicl_subgroup_tree,
)
from r0.modules.priors.lib.tabicl_subgroup_tree_output import tabicl_subgroup_tree_from_dict

__all__ = [
    "I2TypedBatchRequest",
    "SampledI2TypedBatch",
    "sample_i2_typed_batch",
    "I2ProposalExhaustedError",
    "I2GeometryRequest",
    "I2ConvertedGeometryRequest",
    "SampledI2ConvertedGeometry",
    "sample_i2_converted_geometry",
    "I2BatchGeometryRequest",
    "SampledI2BatchGeometry",
    "sample_i2_batch_geometry",
    "I2PipelineGeometryRequest",
    "I2ParentGeometryRequest",
    "SampledI2Geometry",
    "SampledI2PipelineGeometry",
    "SampledI2ParentGeometry",
    "sample_i2_geometry",
    "I2GraphProposalRequest",
    "SampledI2GraphProposals",
    "sample_i2_graph_proposals",
    "TabICLRetriedSource",
    "TabICLRetryRequest",
    "sample_tabicl_retried_source",
    "TabICLFilterOptions",
    "TabICLSourceRequest",
    "TabICLAddressedSource",
    "sample_tabicl_addressed_source",
    "TabICLShapeOptions",
    "TabICLShapeRecord",
    "sample_tabicl_shape",
    "tabicl_shape_from_dict",
    "TabICLCausalMLP",
    "sample_tabicl_causal_mlp",
    "tabicl_causal_mlp_from_dict",
    "TabICLAddressedSCM",
    "TabICLFixedSCMRequest",
    "sample_tabicl_addressed_scm",
    "TabICLSubgroupTree",
    "sample_tabicl_subgroup_tree",
    "tabicl_subgroup_tree_from_dict",
    "TabICLAddressing",
    "TabICLTaskAddress",
    "TabICLClassCount",
    "sample_tabicl_class_count_record",
    "TabICLFixedMLPRequest",
    "TabICLAddressedMLP",
    "sample_tabicl_addressed_mlp",
    "TabICLConvertedMLP",
    "convert_tabicl_scalar_mlp",
    "TabICLConversionOptions",
    "SampledTabICLConversion",
    "sample_tabicl_conversion",
    "tabicl_conversion_from_dict",
    "tabicl_scalar_mlp_from_dict",
    "TabICLScalarMLP",
    "sample_tabicl_scalar_mlp",
    "TabICLGroupPrior",
    "TabICLSubgroup",
    "sample_tabicl_group_prior",
    "sample_tabicl_subgroup",
    "tabicl_group_prior_from_dict",
    "tabicl_subgroup_from_dict",
    "TabICLActivationChoice",
    "sample_tabicl_activation_choice",
    "TabICLActivationOptions",
    "TabICLPopulationNetwork",
    "sample_tabicl_population_network",
    "sample_tabicl_activation_pipelines",
    "sample_tabicl_fourier_activation",
    "sample_tabicl_random_scale",
    "sample_tabicl_sine",
]
