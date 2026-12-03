"""Caller-bounded decoding of legacy affine, sampled and source causal archives."""

from dataclasses import fields as record_fields
from typing import Any

from r0.modules.priors.lib.activation_sampling import activation_prior_from_dict
from r0.modules.priors.lib.categorical_preferences import categorical_preferences_from_dict
from r0.modules.priors.lib.causal import CausalRecipe, causal_node_from_dict
from r0.modules.priors.lib.causal_graph import CausalGraph, CausalGraphPrior
from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.causal_pipeline import CausalPipelineRecipe
from r0.modules.priors.lib.causal_preferred import PreferredCausalRecipe
from r0.modules.priors.lib.causal_sampled import SampledCausalRecipe
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.linear import LinearRecipe
from r0.modules.priors.lib.matrix_preference_prior import CausalMatrixPrior
from r0.modules.priors.lib.node_pipeline import pipeline_from_dict
from r0.modules.priors.lib.parameter_preferences import parameter_preferences_from_dict
from r0.modules.priors.lib.preference_binding import PreferenceBinding
from r0.modules.priors.lib.source_activation_sampling import source_activation_selections_from_dict
from r0.modules.priors.lib.source_causal import SourceCausalRecipe
from r0.modules.priors.lib.source_causal_prior import SourceActivationPrior, SourceStageBinding
from r0.modules.priors.lib.source_matrix import SourceMatrixCausalRecipe


def causal_recipe_from_dict(fields: dict[str, Any], *, limits: CausalLimits) -> CausalRecipe:
    from r0.modules.priors.lib.generate import recipe_from_dict

    declared = CausalLimits(**fields.get("limits", {}))
    if any(
        getattr(declared, field.name) > getattr(limits, field.name)
        for field in record_fields(limits)
    ):
        raise ValueError("causal declared limits exceed caller limits")
    admit_function_metadata(fields, limits)
    task = recipe_from_dict(fields.get("task", {}))
    if not isinstance(task, LinearRecipe):
        raise ValueError("task controls must use linear-v1 settings")
    fields["task"] = task
    fields["limits"] = declared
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
