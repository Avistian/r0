"""Bound every contextual receipt, then replay each row-bound prefix exactly."""

from typing import Any

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot
from r0.modules.priors.lib.intervention_chain_records import MAX_CHAIN_STEPS, ChainPolicyReceipt
from r0.modules.priors.lib.population_chain_records import (
    PopulationInterventionChain,
    PopulationInterventionChainStep,
)
from r0.modules.priors.lib.population_policy_records import SOURCE_TYPES
from r0.modules.priors.lib.recursive_population_decoding import complete_population_record
from r0.modules.priors.lib.sampled_graph_decoding import construction_matches
from r0.modules.priors.lib.typed_policy_request_decoding import (
    typed_intervention_policy_request_from_dict,
    typed_request_metadata,
)


def population_chain_from_dict(data: Any, *, limits: CausalLimits) -> PopulationInterventionChain:
    from r0.modules.priors.lib.generate import recipe_from_dict
    from r0.modules.priors.lib.population_chain_sampling import append_population_chain

    admit_function_metadata(data, limits)
    raw = complete_population_record(data, PopulationInterventionChain)
    if (
        raw["version"] != "row-population-chain-r0-v1"
        or type(raw["steps"]) not in (tuple, list)
        or not 1 <= len(raw["steps"]) <= MAX_CHAIN_STEPS
    ):
        raise ValueError("Row chain version or step limit differs")
    for value in raw["steps"]:
        step = complete_population_record(value, PopulationInterventionChainStep)
        policy = complete_population_record(step["policy"], ChainPolicyReceipt)
        typed_request_metadata(policy["request"], limits=limits)
        if type(policy["initial"]) not in (tuple, list) or len(policy["initial"]) != 3:
            raise ValueError("Row chain step requires three initial stream snapshots")
    parent = recipe_from_dict(raw["source"], limits=limits)
    if not isinstance(parent, SOURCE_TYPES):
        raise ValueError("Row chain requires a complete row-owned source")
    for value in raw["steps"]:
        request = typed_intervention_policy_request_from_dict(
            value["policy"]["request"], limits=limits
        )
        streams = tuple(
            GeneratorSnapshot(**complete_population_record(s, GeneratorSnapshot)).restore(
                byte_limit=request.raw_limits.state_bytes
            )
            for s in value["policy"]["initial"]
        )
        parent = append_population_chain(parent, request, value["basis"], streams)
        if not construction_matches(parent.steps[-1], value):
            raise ValueError("Row chain step differs from complete parent-bound replay")
    assert isinstance(parent, PopulationInterventionChain)
    if not construction_matches(parent, data):
        raise ValueError("Row chain source differs from complete replay")
    return parent
