"""Opt-in frozen reconstruction of ordinary converted graph construction records."""

from dataclasses import asdict
from typing import Any

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.converted_graph_decoding import converted_request_from_dict
from r0.modules.priors.lib.converted_graph_materialization import materialize_converted_tail
from r0.modules.priors.lib.converted_graph_planning import plan_converted_graph
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot
from r0.modules.priors.lib.gp_column_decoding import gp_fields
from r0.modules.priors.lib.i2_converted_frozen import FrozenConvertedFunctions
from r0.modules.priors.lib.joint_sampling import JointSamplingContext
from r0.modules.priors.lib.sampled_converted_graph import SampledConvertedGraph
from r0.modules.priors.lib.sampled_converted_output import emit_validated_converted_graph

_LIMITS = CausalLimits()


def converted_graph_from_dict_frozen(
    data: dict[str, Any], *, limits: CausalLimits = _LIMITS
) -> SampledConvertedGraph:
    """Replay plans/raw custody and ancestor algebra, never function materializers.

    This is explicit opt-in. The original complete-resampling decoder and record
    version remain unchanged. Named/raw planning draws are reconstructed exactly;
    learned function records resolve through the same bounded decoder as typed I2.
    """
    admit_function_metadata(data, limits)
    try:
        fields = gp_fields(data, SampledConvertedGraph)
        request = converted_request_from_dict(fields["request"], limits=limits)
        if type(fields["initial"]) not in (tuple, list) or len(fields["initial"]) != 4:
            raise ValueError("frozen converted graph requires four initial streams")
        initial = tuple(
            GeneratorSnapshot(**gp_fields(s, GeneratorSnapshot)) for s in fields["initial"]
        )
        streams = {
            name: snapshot.restore(byte_limit=request.raw_limits.state_bytes)
            for name, snapshot in zip(("named", "raw", "calibration", "fit"), initial, strict=True)
        }
        context = JointSamplingContext(
            streams["named"],
            mode=request.mode,
            categorical_policy=request.categorical_policy,
            global_policy=request.global_policy,
        )
        plan = plan_converted_graph(request, context, streams["raw"])
        registry = context.freeze_registry()
        frozen = FrozenConvertedFunctions(fields, request, plan, registry)
        result = materialize_converted_tail(
            request, plan, registry, streams, initial, frozen=frozen
        )
        frozen.finish(result, data)
        return result
    except (KeyError, TypeError, AttributeError, OverflowError, RecursionError) as error:
        raise ValueError("malformed frozen converted graph") from error


def generate_frozen_converted(
    graph: SampledConvertedGraph,
    *,
    seed: int,
    task_id: int,
    device: str = "cpu",
    limits: CausalLimits = _LIMITS,
):
    """Emit identical existing sampled-converted task bytes after frozen validation."""
    if type(graph) is not SampledConvertedGraph:
        raise ValueError("frozen converted emission requires its exact sampled graph")
    restored = converted_graph_from_dict_frozen(asdict(graph), limits=limits)
    return emit_validated_converted_graph(restored, seed=seed, task_id=task_id, device=device)
