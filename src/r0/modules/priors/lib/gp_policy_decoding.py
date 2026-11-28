"""Strict full-source and stream replay for sampled GP-root intervention policies."""

from dataclasses import asdict
from typing import Any

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot
from r0.modules.priors.lib.gp_column_decoding import gp_fields, gp_payload_equal
from r0.modules.priors.lib.gp_policy_admission import admit_gp_policy
from r0.modules.priors.lib.gp_policy_records import SampledGPRootPolicy
from r0.modules.priors.lib.gp_policy_sampling import sample_gp_intervention_policy
from r0.modules.priors.lib.gp_population_metadata_cost import retained_cost
from r0.modules.priors.lib.gp_root_intervention_decoding import decode_gp_intervention_source
from r0.modules.priors.lib.typed_policy_request_decoding import (
    typed_intervention_policy_request_from_dict,
)


def gp_policy_from_dict(data: Any, *, limits: CausalLimits) -> SampledGPRootPolicy:
    retained_cost(data, limits)
    raw = gp_fields(data, SampledGPRootPolicy)
    if raw["version"] != "sampled-gp-root-policy-v1" or not gp_payload_equal(
        raw["limits"], raw["request"]["limits"]
    ):
        raise ValueError("GP policy version or limit custody differs")
    admit_gp_policy(raw["source"], raw["request"], limits)
    if type(raw["initial"]) not in (list, tuple) or len(raw["initial"]) != 3:
        raise ValueError("GP policy requires three initial stream snapshots")
    cap = CausalLimits(**raw["limits"])
    request = typed_intervention_policy_request_from_dict(raw["request"], limits=cap)
    source = decode_gp_intervention_source(raw["source"], limits=cap)
    streams = [
        GeneratorSnapshot(**gp_fields(s, GeneratorSnapshot)).restore(
            byte_limit=request.raw_limits.state_bytes
        )
        for s in raw["initial"]
    ]
    result = sample_gp_intervention_policy(
        source, request, selection_rng=streams[0], value_rng=streams[1], calibration_rng=streams[2]
    )
    if not gp_payload_equal(asdict(result), data):
        raise ValueError("sampled GP policy differs from complete replay")
    return result
