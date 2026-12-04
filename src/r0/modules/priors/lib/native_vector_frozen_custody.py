"""Frozen heterogeneous native construction replay without refitting learned functions."""

from dataclasses import asdict
from typing import Any

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot
from r0.modules.priors.lib.gp_column_decoding import gp_fields
from r0.modules.priors.lib.native_vector_decoding import native_vector_request_from_dict
from r0.modules.priors.lib.native_vector_sampling import replayable_native_vector_graph
from r0.modules.priors.lib.sampled_native_vector_graph import SampledNativeVectorGraph
from r0.modules.priors.lib.sampled_native_vector_output import emit_validated_native_vector

_LIMITS = CausalLimits()


def native_vector_graph_from_dict_frozen(
    data: dict[str, Any], *, limits: CausalLimits = _LIMITS
) -> SampledNativeVectorGraph:
    admit_function_metadata(data, limits)
    try:
        fields = gp_fields(data, SampledNativeVectorGraph)
        request = native_vector_request_from_dict(fields["request"], limits=limits)
        admit_function_metadata(data, request.limits)
        if type(fields["initial"]) not in (tuple, list) or len(fields["initial"]) != 4:
            raise ValueError("frozen native vector requires four initial streams")
        streams = tuple(
            GeneratorSnapshot(**gp_fields(s, GeneratorSnapshot)).restore(
                byte_limit=request.raw_limits.state_bytes
            )
            for s in fields["initial"]
        )
        return replayable_native_vector_graph(
            request,
            named_rng=streams[0],
            raw_rng=streams[1],
            calibration_rng=streams[2],
            fit_rng=streams[3],
            _retained=data,
        )
    except (KeyError, TypeError, AttributeError, OverflowError, RecursionError) as error:
        raise ValueError("malformed frozen native vector construction") from error


def generate_frozen_native_vector(
    graph: SampledNativeVectorGraph,
    *,
    seed: int,
    task_id: int,
    device: str = "cpu",
    limits: CausalLimits = _LIMITS,
):
    if type(graph) is not SampledNativeVectorGraph:
        raise ValueError("frozen native vector emission requires exact sampled vector envelope")
    restored = native_vector_graph_from_dict_frozen(asdict(graph), limits=limits)
    return emit_validated_native_vector(restored, seed=seed, task_id=task_id, device=device)
