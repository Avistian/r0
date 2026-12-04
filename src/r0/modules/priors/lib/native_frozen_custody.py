"""Frozen learned native functions with replayed domain and ancestor-population custody."""

from dataclasses import asdict
from typing import Any

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.exact_frozen_record import exact_frozen_equal
from r0.modules.priors.lib.fitted_fit_decoding import decode_fitted_raw_draw
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot
from r0.modules.priors.lib.gp_column_decoding import gp_fields
from r0.modules.priors.lib.i2_converted_frozen import FrozenConvertedFunctions
from r0.modules.priors.lib.i2_parent_frozen import frozen_parent_from_dict
from r0.modules.priors.lib.i2_raw_bindings import FrozenRawBindings, FrozenRawSource
from r0.modules.priors.lib.joint_graph_admission import JointGraphAdmission
from r0.modules.priors.lib.joint_operation_registry import JointOperationRegistry
from r0.modules.priors.lib.native_graph_decoding import native_request_from_dict
from r0.modules.priors.lib.native_graph_request import NativeGraphRequest
from r0.modules.priors.lib.native_graph_sampling import replayable_native_graph
from r0.modules.priors.lib.native_vector_request import NativeVectorGraphRequest
from r0.modules.priors.lib.parent_composition_plans import ParentFunctionPlan
from r0.modules.priors.lib.raw_draw_records import RawDrawLimits, RawDrawRecord
from r0.modules.priors.lib.sampled_native_graph import SampledNativeGraph
from r0.modules.priors.lib.sampled_native_output import emit_validated_native_graph
from r0.modules.priors.lib.sampled_native_parent_graph import SampledNativeParentGraph

_LIMITS = CausalLimits()


class FrozenNativeFunctions(FrozenConvertedFunctions):
    """Reuse owned-draw/function resolvers with a native-specific record inventory."""

    def __init__(
        self,
        data: dict[str, Any],
        request: NativeGraphRequest | NativeVectorGraphRequest,
        mechanisms: tuple[Any, ...],
        registry: JointOperationRegistry,
        raw_limits: RawDrawLimits,
    ):
        self.request, self.registry = request, registry
        self.raw = tuple(decode_fitted_raw_draw(gp_fields(d, RawDrawRecord)) for d in data["raw"])
        self.members = {}
        self.used = set()
        if len(data["realizations"]) != len(mechanisms):
            raise ValueError("frozen native mechanism count differs")
        records: list[Any] = []
        for plan, raw in zip(mechanisms, data["realizations"], strict=True):
            if isinstance(plan, ParentFunctionPlan):
                result = frozen_parent_from_dict(
                    raw, plan=plan, decisions=registry.decisions, limits=request.limits
                )
                for member in (
                    *result.children,
                    *((result.joint,) if result.joint else ()),
                    *((result.reducer,) if result.reducer else ()),
                ):
                    if member.plan.operation in self.members:
                        raise ValueError("duplicate native parent function owner")
                    self.members[member.plan.operation] = member
            else:
                result = self._decode(raw)
            if not exact_frozen_equal(result.plan, plan) or plan.operation in self.members:
                raise ValueError("frozen native function plan or owner differs")
            records.append(result)
            if not isinstance(plan, ParentFunctionPlan):
                self.members[plan.operation] = result
        self.bindings = FrozenRawBindings(
            FrozenRawSource(
                request,
                registry,
                JointGraphAdmission(0, 0, raw_limits),
                tuple(records),
                self.raw,
            )
        )


def native_graph_from_dict_frozen(
    data: dict[str, Any], *, limits: CausalLimits = _LIMITS
) -> SampledNativeGraph:
    admit_function_metadata(data, limits)
    try:
        kind = (
            SampledNativeParentGraph
            if data["request"]["version"] == "native-parent-graph-request-v1"
            else SampledNativeGraph
        )
        fields = gp_fields(data, kind)
        request = native_request_from_dict(fields["request"], limits=limits)
        admit_function_metadata(data, request.limits)
        if type(fields["initial"]) not in (tuple, list) or len(fields["initial"]) != 4:
            raise ValueError("frozen native graph requires four initial streams")
        initial = tuple(
            GeneratorSnapshot(**gp_fields(s, GeneratorSnapshot)) for s in fields["initial"]
        )
        streams = tuple(s.restore(byte_limit=request.raw_limits.state_bytes) for s in initial)
        return replayable_native_graph(
            request,
            named_rng=streams[0],
            raw_rng=streams[1],
            calibration_rng=streams[2],
            fit_rng=streams[3],
            _retained=data,
        )
    except (KeyError, TypeError, AttributeError, OverflowError, RecursionError) as error:
        raise ValueError("malformed frozen native construction") from error


def generate_frozen_native(
    graph: SampledNativeGraph,
    *,
    seed: int,
    task_id: int,
    device: str = "cpu",
    limits: CausalLimits = _LIMITS,
):
    if type(graph) not in (SampledNativeGraph, SampledNativeParentGraph):
        raise ValueError("frozen native emission requires exact plain native envelope")
    restored = native_graph_from_dict_frozen(asdict(graph), limits=limits)
    return emit_validated_native_graph(restored, seed=seed, task_id=task_id, device=device)
