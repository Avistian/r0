"""Replay a bounded first fit and every successive graph pass from retained streams."""

from typing import Any

from r0.modules.priors.lib.batch_continuation import BatchGraphContinuation, append_batch_pass
from r0.modules.priors.lib.batch_graph_pass_decoding import batch_graph_pass_from_dict
from r0.modules.priors.lib.batch_typed_decoding import typed_batch_graph_pass_from_dict
from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.functional_causal_decoding import functional_record
from r0.modules.priors.lib.sampled_graph_decoding import construction_matches

_LIMITS = CausalLimits()


def batch_continuation_from_dict(
    data: dict[str, Any], *, limits: CausalLimits = _LIMITS
) -> BatchGraphContinuation:
    admit_function_metadata(data, limits)
    try:
        fields = functional_record(data, BatchGraphContinuation)
        if fields.get("version") != "batch-graph-continuation-v1" or not fields["passes"]:
            raise ValueError("continuation requires its version and later passes")
        # Reject malformed pass controls before any source RNG restoration.
        for index, record in enumerate(fields["passes"], 1):
            if (
                type(record["index"]) is not int
                or record["index"] != index
                or type(record["rows"]) is not int
                or not 1 <= record["rows"] <= 20_000
            ):
                raise ValueError("continuation pass identities or row counts differ")
        raw = fields["first"]
        if raw.get("version") == "actual-batch-graph-pass-v1":
            first = batch_graph_pass_from_dict(raw, limits=limits)
        elif raw.get("version") == "actual-typed-batch-graph-pass-v1":
            first = typed_batch_graph_pass_from_dict(raw, limits=limits)
        else:
            raise ValueError("unsupported continuation first-fit version")
        admit_function_metadata(data, first.request.limits)
        result = BatchGraphContinuation(first, ())
        for record in fields["passes"]:
            result = append_batch_pass(first, result.passes, record["rows"])
            if not construction_matches(result.latest, record):
                raise ValueError("continued graph pass differs from complete replay")
        if not construction_matches(result, data):
            raise ValueError("continuation differs from complete replay")
        return result
    except (KeyError, TypeError, RecursionError, OverflowError) as error:
        raise ValueError("malformed batch graph continuation") from error
