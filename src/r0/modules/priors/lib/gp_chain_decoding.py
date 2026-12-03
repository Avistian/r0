"""Bound every contextual receipt, then replay each GP-bound prefix exactly."""

from dataclasses import asdict
from typing import Any

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot
from r0.modules.priors.lib.gp_chain_records import GPInterventionChain, GPInterventionChainStep
from r0.modules.priors.lib.gp_column_decoding import gp_fields, gp_payload_equal
from r0.modules.priors.lib.gp_population_metadata_cost import retained_cost
from r0.modules.priors.lib.gp_root_intervention_decoding import decode_gp_intervention_source
from r0.modules.priors.lib.intervention_chain_records import MAX_CHAIN_STEPS, ChainPolicyReceipt
from r0.modules.priors.lib.typed_policy_request_decoding import (
    typed_intervention_policy_request_from_dict,
    typed_request_metadata,
)


def gp_chain_from_dict(data: Any, *, limits: CausalLimits) -> GPInterventionChain:
    from r0.modules.priors.lib.gp_chain_sampling import append_gp_chain

    retained_cost(data, limits)
    raw = gp_fields(data, GPInterventionChain)
    if (
        raw["version"] != "gp-intervention-chain-r0-v1"
        or type(raw["steps"]) not in (tuple, list)
        or not 1 <= len(raw["steps"]) <= MAX_CHAIN_STEPS
    ):
        raise ValueError("GP chain version or step limit differs")
    for value in raw["steps"]:
        step = gp_fields(value, GPInterventionChainStep)
        policy = gp_fields(step["policy"], ChainPolicyReceipt)
        typed_request_metadata(policy["request"], limits=limits)
        if type(policy["initial"]) not in (tuple, list) or len(policy["initial"]) != 3:
            raise ValueError("GP chain step requires three initial stream snapshots")
    parent = decode_gp_intervention_source(raw["source"], limits=limits)
    for value in raw["steps"]:
        request = typed_intervention_policy_request_from_dict(
            value["policy"]["request"], limits=limits
        )
        streams = tuple(
            GeneratorSnapshot(**gp_fields(s, GeneratorSnapshot)).restore(
                byte_limit=request.raw_limits.state_bytes
            )
            for s in value["policy"]["initial"]
        )
        parent = append_gp_chain(parent, request, value["basis"], streams)
        if not gp_payload_equal(asdict(parent.steps[-1]), value):
            raise ValueError("GP chain step differs from complete parent-bound replay")
    assert isinstance(parent, GPInterventionChain)
    if not gp_payload_equal(asdict(parent), data):
        raise ValueError("GP chain source differs from complete replay")
    return parent
