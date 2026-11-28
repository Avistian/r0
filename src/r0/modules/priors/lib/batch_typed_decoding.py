"""Validate original row geometry before complete typed-batch construction replay."""

from typing import Any

from r0.modules.priors.lib.batch_typed_graph import (
    TypedBatchGraphPass,
    sample_typed_batch_graph_pass,
)
from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.converted_graph_decoding import converted_request_from_dict
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.functional_causal_decoding import functional_record
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot
from r0.modules.priors.lib.sampled_graph_decoding import construction_matches

_LIMITS = CausalLimits()


def typed_batch_graph_pass_from_dict(
    data: dict[str, Any], *, limits: CausalLimits = _LIMITS
) -> TypedBatchGraphPass:
    admit_function_metadata(data, limits)
    try:
        fields = functional_record(data, TypedBatchGraphPass)
        if fields.get("version") != "actual-typed-batch-graph-pass-v1":
            raise ValueError("unsupported typed batch graph version")
        request = converted_request_from_dict(fields["request"], limits=limits)
        admit_function_metadata(data, request.limits)
        if any(type(i) is not int for i in fields["row_ids"]) or tuple(fields["row_ids"]) != tuple(
            range(request.rows)
        ):
            raise ValueError("typed batch original row identities differ")
        widths = tuple(node["width"] for node in fields["plan"]["mechanisms"]["nodes"])
        if (
            len(widths) != request.topology.nodes
            or any(type(w) is not int or not 1 <= w <= request.limits.node_channels for w in widths)
            or sum(widths) > request.limits.total_channels
        ):
            raise ValueError("typed batch retained widths exceed declared geometry")
        if len(fields["nodes"]) != len(widths):
            raise ValueError("typed batch retained node count differs")
        for node, width in zip(fields["nodes"], widths, strict=True):
            for name in ("state", "readout"):
                if len(node[name]) != request.rows or any(len(row) != width for row in node[name]):
                    raise ValueError("typed batch retained row geometry differs")
        if len(fields["initial"]) != 4 or len(fields["final"]) != 4:
            raise ValueError("typed batch requires four stream snapshots")
        initial = tuple(GeneratorSnapshot(**item) for item in fields["initial"])
        streams = tuple(s.restore(byte_limit=request.raw_limits.state_bytes) for s in initial)
        replay = sample_typed_batch_graph_pass(
            request,
            named_rng=streams[0],
            raw_rng=streams[1],
            calibration_rng=streams[2],
            fit_rng=streams[3],
        )
        if not construction_matches(replay, data):
            raise ValueError("typed batch differs from complete graph replay")
        return replay
    except (KeyError, TypeError, OverflowError, RecursionError) as error:
        raise ValueError("malformed typed batch graph") from error
