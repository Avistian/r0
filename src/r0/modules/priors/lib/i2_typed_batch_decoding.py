"""Typed first-pass replay from frozen functions; later passes retain descendant fits."""

from typing import Any

from r0.modules.priors.lib.batch_continuation import append_batch_pass
from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot
from r0.modules.priors.lib.gp_column_decoding import gp_fields
from r0.modules.priors.lib.i2_converted_frozen import FrozenConvertedFunctions
from r0.modules.priors.lib.i2_converted_geometry import converted_i2_tail
from r0.modules.priors.lib.i2_converted_output import i2_converted_request_from_dict
from r0.modules.priors.lib.i2_graph_proposal_decoding import i2_graph_proposals_from_dict
from r0.modules.priors.lib.i2_typed_batch_geometry import I2TypedBatchRequest, SampledI2TypedBatch
from r0.modules.priors.lib.joint_function_admission import function_record_cost
from r0.modules.priors.lib.record_cost_scope import scoped_record_costs
from r0.modules.priors.lib.sampled_graph_decoding import construction_matches
from r0.modules.priors.lib.typed_batch_materialization import materialize_typed_batch_tail

_LIMITS = CausalLimits()


def i2_typed_batch_request_from_dict(data: dict[str, Any], *, limits: CausalLimits = _LIMITS):
    admit_function_metadata(data, limits)
    f = gp_fields(data, I2TypedBatchRequest)
    if type(f["later_rows"]) not in (tuple, list):
        raise ValueError("typed I2 later rows require explicit sequence")
    return I2TypedBatchRequest(
        i2_converted_request_from_dict(f["source"], limits=limits),
        tuple(f["later_rows"]),
        f["version"],
    )


@scoped_record_costs
def i2_typed_batch_from_dict(data: dict[str, Any], *, limits: CausalLimits = _LIMITS):
    admit_function_metadata(data, limits)
    try:
        f = gp_fields(data, SampledI2TypedBatch)
        if f["version"] != "sampled-i2-typed-actual-batch-v1":
            raise ValueError("unsupported typed I2 batch version")
        request = i2_typed_batch_request_from_dict(f["request"], limits=limits)
        proposals = i2_graph_proposals_from_dict(f["proposals"], limits=request.limits)
        if type(f["initial"]) not in (tuple, list) or len(f["initial"]) != 4:
            raise ValueError("typed I2 batch requires four initial streams")
        initial = tuple(GeneratorSnapshot(**gp_fields(s, GeneratorSnapshot)) for s in f["initial"])
        if proposals.request != request.source.proposals or proposals.initial != initial[:2]:
            raise ValueError("typed I2 batch proposal identity differs")
        if any(type(f[k]) is not int or not 0 <= f[k] < 2**63 for k in ("seed", "task_id")):
            raise ValueError("typed I2 batch requires exact task identity")
        first = None
        continuation = None
        if proposals.accepted:
            converted, plan, registry, named_final = converted_i2_tail(
                request.source, proposals, initial
            )
            raw = f["first"]
            # The frozen resolver consumes only source-owned functions. Actual row
            # pipelines/converter fits are recomputed by the shared materialization tail.
            view = {
                "raw": raw["raw"],
                "realizations": [n["mechanism"] for n in raw["nodes"]],
                "converters": [c["fitted"] for c in raw["categories"]],
            }
            frozen = FrozenConvertedFunctions(view, converted, plan, registry)
            tail_initial = (*proposals.final, *initial[2:])
            streams = {
                n: s.restore(byte_limit=request.source.proposals.raw_limits.state_bytes)
                for n, s in zip(
                    ("named", "raw", "calibration", "fit"),
                    (named_final, *tail_initial[1:]),
                    strict=True,
                )
            }
            first = materialize_typed_batch_tail(
                converted, plan, registry, streams, tail_initial, frozen=frozen, enclosed=True
            )
            frozen.finish(first, raw)
            for rows in request.later_rows:
                continuation = append_batch_pass(
                    first, continuation.passes if continuation else (), rows
                )
        result = SampledI2TypedBatch(
            request, proposals, first, continuation, initial, f["seed"], f["task_id"], f["version"]
        )
        function_record_cost(result, request.limits)
        if not construction_matches(result, data):
            raise ValueError("typed I2 batch envelope differs from frozen reconstruction")
        return result
    except (KeyError, TypeError, AttributeError, OverflowError, RecursionError) as error:
        raise ValueError("malformed typed I2 batch envelope") from error
