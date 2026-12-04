"""Bound the whole chain before replaying parent-bound policy receipts."""

from typing import cast

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot
from r0.modules.priors.lib.intervention_chain_records import (
    MAX_CHAIN_STEPS,
    ORIGIN_TYPES,
    ChainOrigin,
    ChainPolicyReceipt,
    InterventionChain,
    InterventionChainStep,
)
from r0.modules.priors.lib.intervention_chain_sampling import append_policy
from r0.modules.priors.lib.intervention_policy_decoding import complete_record
from r0.modules.priors.lib.sampled_graph_decoding import construction_matches
from r0.modules.priors.lib.typed_policy_request_decoding import (
    typed_intervention_policy_request_from_dict,
    typed_request_metadata,
)


def intervention_chain_from_dict(data: object, *, limits: CausalLimits) -> InterventionChain:
    from r0.modules.priors.lib.generate import recipe_from_dict

    admit_function_metadata(data, limits)
    try:
        fields = complete_record(data, InterventionChain)
        if fields["version"] != "intervention-chain-r0-v1":
            raise ValueError("unsupported intervention chain version")
        raw_steps = fields["steps"]
        if type(raw_steps) not in (tuple, list) or not 1 <= len(raw_steps) <= MAX_CHAIN_STEPS:
            raise ValueError("intervention chain step limit exceeded")
        # Admit all policy metadata and snapshots before restoring any stream.
        for raw in raw_steps:
            step = complete_record(raw, InterventionChainStep)
            policy = complete_record(step["policy"], ChainPolicyReceipt)
            typed_request_metadata(policy["request"], limits=limits)
            if type(policy["initial"]) not in (tuple, list) or len(policy["initial"]) != 3:
                raise ValueError("chain step requires three initial snapshots")
        origin = recipe_from_dict(fields["origin"], limits=limits)
        if type(origin) not in ORIGIN_TYPES:
            raise ValueError("chain source wrapper is unsupported")
        parent: ChainOrigin | InterventionChain = cast(ChainOrigin, origin)
        for raw in raw_steps:
            request = typed_intervention_policy_request_from_dict(
                raw["policy"]["request"], limits=limits
            )
            streams = tuple(
                GeneratorSnapshot(**complete_record(s, GeneratorSnapshot)).restore(
                    byte_limit=request.raw_limits.state_bytes
                )
                for s in raw["policy"]["initial"]
            )
            parent = append_policy(parent, request, raw["basis"], streams)
            if not construction_matches(parent.steps[-1], raw):
                raise ValueError("chain policy differs from complete parent-bound replay")
        assert isinstance(parent, InterventionChain)
        if not construction_matches(parent, data):
            raise ValueError("chain archive differs from complete parent-bound replay")
        return parent
    except (TypeError, KeyError, AttributeError, IndexError, OverflowError) as error:
        raise ValueError("malformed intervention chain archive") from error
