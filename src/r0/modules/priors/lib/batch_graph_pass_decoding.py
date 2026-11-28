"""Bounded full replay of graph passes fitted to their actual row population."""

from typing import Any

from r0.modules.priors.lib.batch_graph_pass import (
    BatchGraphPass,
    batch_groups,
    sample_batch_graph_pass,
)
from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.functional_causal_decoding import functional_record
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot
from r0.modules.priors.lib.joint_pipeline_decoding import pipeline_prior_from_dict
from r0.modules.priors.lib.parent_composition_plans import ParentCompositionPrior
from r0.modules.priors.lib.sampled_graph_decoding import (
    construction_matches,
    decode_joint_graph_request,
)

_LIMITS = CausalLimits()


def batch_graph_pass_from_dict(
    data: dict[str, Any], *, limits: CausalLimits = _LIMITS
) -> BatchGraphPass:
    """Never trust retained states, fits or decisions without construction replay."""
    admit_function_metadata(data, limits)
    try:
        record = functional_record(data, BatchGraphPass)
        if record.get("version") != "actual-batch-graph-pass-v1":
            raise ValueError("unsupported batch graph pass version")
        request = decode_joint_graph_request(record["request"], limits)
        admit_function_metadata(data, request.limits)
        batch_groups(request)
        if any(type(row) is not int for row in record["row_ids"]) or tuple(
            record["row_ids"]
        ) != tuple(range(request.task.rows)):
            raise ValueError("batch graph original row identities differ")
        if len(record["nodes"]) != len(request.widths):
            raise ValueError("batch graph retained node count differs")
        for node, width in zip(record["nodes"], request.widths, strict=True):
            for name in ("state", "readout"):
                matrix = node[name]
                if len(matrix) != request.task.rows or any(len(row) != width for row in matrix):
                    raise ValueError("batch graph retained population geometry differs")
        if len(record["initial"]) != 4 or len(record["final"]) != 4:
            raise ValueError("batch graph requires four stream snapshots")
        prior = pipeline_prior_from_dict(record["pipeline_prior"])
        composition = (
            ParentCompositionPrior(**record["composition"])
            if record["composition"] is not None
            else None
        )
        initial = tuple(GeneratorSnapshot(**item) for item in record["initial"])
        streams = tuple(s.restore(byte_limit=request.raw_limits.state_bytes) for s in initial)
        replay = sample_batch_graph_pass(
            request,
            pipeline_prior=prior,
            composition=composition,
            named_rng=streams[0],
            raw_rng=streams[1],
            calibration_rng=streams[2],
            fit_rng=streams[3],
        )
        if not construction_matches(replay, data):
            raise ValueError("batch graph differs from complete population replay")
        return replay
    except (KeyError, TypeError, RecursionError, OverflowError) as error:
        raise ValueError("malformed batch graph pass") from error
