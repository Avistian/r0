"""Bounded decoding of subgroup-owned scalar MLP construction."""

from typing import Any

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.fitted_tree_decoding import fitted_object
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.network_innovation_decoding import decode_sampled_innovations
from r0.modules.priors.lib.tabicl_group_decoding import tabicl_subgroup_from_dict
from r0.modules.priors.lib.tabicl_population_output import tabicl_population_network_from_dict
from r0.modules.priors.lib.tabicl_scalar_mlp import TabICLScalarMLP

_DEFAULT = CausalLimits()


def tabicl_scalar_mlp_from_dict(
    data: dict[str, Any], *, limits: CausalLimits = _DEFAULT
) -> TabICLScalarMLP:
    admit_function_metadata(data, limits)
    try:
        fields = fitted_object(data, TabICLScalarMLP)
        subgroup = tabicl_subgroup_from_dict(fields["subgroup"], limits=limits)
        population = tabicl_population_network_from_dict(fields["population"], limits=limits)
        return TabICLScalarMLP(
            subgroup,
            population,
            decode_sampled_innovations(fields["innovations"], population.source),
            fields["version"],
        )
    except (KeyError, TypeError, AttributeError, OverflowError, RecursionError) as error:
        raise ValueError("malformed subgroup scalar MLP archive") from error
