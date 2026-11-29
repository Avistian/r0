"""Strict I2 proposal archives replay topology only, never mechanism fitting."""

from dataclasses import fields
from typing import Any

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot
from r0.modules.priors.lib.gp_column_decoding import gp_fields
from r0.modules.priors.lib.i2_graph_proposal_sampling import sample_i2_graph_proposals
from r0.modules.priors.lib.i2_graph_proposals import I2GraphProposalRequest, SampledI2GraphProposals
from r0.modules.priors.lib.joint_observation_plans import FeatureGroup
from r0.modules.priors.lib.raw_draw_records import RawDrawLimits
from r0.modules.priors.lib.sampled_graph_decoding import construction_matches

_DEFAULT = CausalLimits()


def i2_graph_proposal_request_from_dict(
    data: dict[str, Any], *, limits: CausalLimits = _DEFAULT
) -> I2GraphProposalRequest:
    admit_function_metadata(data, limits)
    values = gp_fields(data, I2GraphProposalRequest)
    cap = CausalLimits(**gp_fields(values["limits"], CausalLimits))
    if any(getattr(cap, f.name) > getattr(limits, f.name) for f in fields(limits)):
        raise ValueError("I2 proposal request exceeds caller limits")
    values["limits"] = cap
    values["raw_limits"] = RawDrawLimits(**gp_fields(values["raw_limits"], RawDrawLimits))
    if type(values["groups"]) not in (list, tuple) or len(values["groups"]) != 2:
        raise ValueError("I2 proposal requires x/y groups")
    values["groups"] = tuple(FeatureGroup(**gp_fields(g, FeatureGroup)) for g in values["groups"])
    return I2GraphProposalRequest(**values)


def i2_graph_proposals_from_dict(
    data: dict[str, Any], *, limits: CausalLimits = _DEFAULT
) -> SampledI2GraphProposals:
    admit_function_metadata(data, limits)
    values = gp_fields(data, SampledI2GraphProposals)
    request = i2_graph_proposal_request_from_dict(values["request"], limits=limits)
    initial = values["initial"]
    if type(initial) not in (list, tuple) or len(initial) != 2:
        raise ValueError("I2 proposals require two initial streams")
    snapshots = tuple(GeneratorSnapshot(**gp_fields(s, GeneratorSnapshot)) for s in initial)
    result = sample_i2_graph_proposals(
        request,
        named_rng=snapshots[0].restore(byte_limit=request.raw_limits.state_bytes),
        raw_rng=snapshots[1].restore(byte_limit=request.raw_limits.state_bytes),
    )
    if not construction_matches(result, data):
        raise ValueError("I2 proposal archive differs from complete replay")
    return result
