"""Bounded group/subgroup decoding by reconstructing every recorded control."""

from typing import Any

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.fitted_tree_decoding import fitted_object
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot
from r0.modules.priors.lib.raw_draw_records import RawDrawLimits
from r0.modules.priors.lib.sampled_graph_decoding import construction_matches
from r0.modules.priors.lib.tabicl_group_prior import (
    TabICLGroupPrior,
    TabICLSubgroup,
    sample_tabicl_group_prior,
    sample_tabicl_subgroup,
    subgroup_mechanism_policy,
)
from r0.modules.priors.lib.tabicl_population_network import TabICLActivationOptions

_DEFAULT = CausalLimits()


def tabicl_group_prior_from_dict(
    data: dict[str, Any], *, limits: CausalLimits = _DEFAULT
) -> TabICLGroupPrior:
    admit_function_metadata(data, limits)
    fields = fitted_object(data, TabICLGroupPrior)
    raw_limits = RawDrawLimits(**fitted_object(fields["raw_limits"], RawDrawLimits))
    initial = GeneratorSnapshot(**fitted_object(fields["initial"], GeneratorSnapshot))
    result = sample_tabicl_group_prior(
        fields["group_id"],
        rng=initial.restore(byte_limit=raw_limits.state_bytes),
        options=TabICLActivationOptions(
            **fitted_object(fields["options"], TabICLActivationOptions)
        ),
        is_causal=fields["is_causal"],
        raw_limits=raw_limits,
    )
    if not construction_matches(result, data):
        raise ValueError("TabICL group archive differs from exact replay")
    return result


def tabicl_subgroup_from_dict(
    data: dict[str, Any], *, limits: CausalLimits = _DEFAULT
) -> TabICLSubgroup:
    admit_function_metadata(data, limits)
    fields = fitted_object(data, TabICLSubgroup)
    policy = subgroup_mechanism_policy(fields["version"])
    group = tabicl_group_prior_from_dict(fields["group"], limits=limits)
    initial = GeneratorSnapshot(**fitted_object(fields["initial"], GeneratorSnapshot))
    result = sample_tabicl_subgroup(
        group,
        fields["subgroup_id"],
        rng=initial.restore(byte_limit=group.raw_limits.state_bytes),
        mechanism_policy=policy,
    )
    if not construction_matches(result, data):
        raise ValueError("TabICL subgroup archive differs from shared-law replay")
    return result
