"""Frozen function resolvers for typed I2 reconstruction; converters keep their algebra."""

from dataclasses import replace
from typing import Any

from r0.modules.priors.lib.converted_graph_admission import admit_converted_construction
from r0.modules.priors.lib.converted_graph_planning import ConvertedGraphPlan
from r0.modules.priors.lib.converted_graph_request import ConvertedGraphRequest
from r0.modules.priors.lib.exact_frozen_record import exact_frozen_equal
from r0.modules.priors.lib.fitted_fit_decoding import decode_fitted_raw_draw
from r0.modules.priors.lib.gp_column_decoding import gp_fields
from r0.modules.priors.lib.i2_parent_frozen import frozen_parent_from_dict
from r0.modules.priors.lib.i2_raw_bindings import FrozenRawBindings, FrozenRawSource
from r0.modules.priors.lib.joint_function_realization_decoding import (
    joint_function_realization_from_dict,
)
from r0.modules.priors.lib.joint_graph_admission import JointGraphAdmission
from r0.modules.priors.lib.joint_operation_registry import JointOperationRegistry
from r0.modules.priors.lib.joint_root_realization_decoding import joint_root_realization_from_dict
from r0.modules.priors.lib.native_graph_request import NativeGraphRequest
from r0.modules.priors.lib.native_vector_request import NativeVectorGraphRequest
from r0.modules.priors.lib.parent_composition_plans import ParentFunctionPlan
from r0.modules.priors.lib.raw_draw_capture import recorded_draw
from r0.modules.priors.lib.raw_draw_records import RawDrawRecord
from r0.modules.priors.lib.sampled_graph_decoding import construction_matches


class FrozenConvertedFunctions:
    def __init__(
        self,
        data: dict[str, Any],
        request: ConvertedGraphRequest,
        plan: ConvertedGraphPlan,
        registry: JointOperationRegistry,
    ):
        self.request: ConvertedGraphRequest | NativeGraphRequest | NativeVectorGraphRequest = (
            request
        )
        self.registry = registry
        raw_limits = admit_converted_construction(request, plan, registry)
        self.raw = tuple(decode_fitted_raw_draw(gp_fields(d, RawDrawRecord)) for d in data["raw"])
        self.members: dict[tuple[str, ...], Any] = {}
        self.used: set[tuple[str, ...]] = set()
        records: list[Any] = []
        if len(data["realizations"]) != len(plan.mechanisms.nodes):
            raise ValueError("typed I2 mechanism count differs")
        for node, record in zip(plan.mechanisms.nodes, data["realizations"], strict=True):
            if isinstance(node.mechanism, ParentFunctionPlan):
                result = frozen_parent_from_dict(
                    record, plan=node.mechanism, decisions=registry.decisions, limits=request.limits
                )
                for member in (
                    *result.children,
                    *((result.joint,) if result.joint else ()),
                    *((result.reducer,) if result.reducer else ()),
                ):
                    self.members[member.plan.operation] = member
            else:
                result = self._decode(record)
                self.members[result.plan.operation] = result
            if not exact_frozen_equal(result.plan, node.mechanism):
                raise ValueError("typed I2 frozen mechanism differs from plan")
            records.append(result)
        for converter in data["converters"]:
            for key in ("embeddings", "function"):
                if converter[key] is not None:
                    result = self._decode(converter[key])
                    if result.plan.operation in self.members:
                        raise ValueError("duplicate frozen converter function owner")
                    self.members[result.plan.operation] = result
                    records.append(result)
        geometry = request.geometry()
        child = replace(
            geometry.graph_request(
                plan.topology.parents, plan.layout, plan.widths, limits=request.limits
            ),
            authored_pipelines=(),
        )
        self.bindings = FrozenRawBindings(
            FrozenRawSource(
                child, registry, JointGraphAdmission(0, 0, raw_limits), tuple(records), self.raw
            )
        )

    def _decode(self, data: dict[str, Any]):
        if data.get("version") == "joint-root-realization-v1":
            return joint_root_realization_from_dict(
                data, decisions=self.registry.decisions, limits=self.request.limits
            )
        return joint_function_realization_from_dict(
            data, decisions=self.registry.decisions, limits=self.request.limits
        )

    def _take(self, plan: Any, kwargs: dict[str, Any]):
        owner = plan.operation
        if owner not in self.members or owner in self.used:
            raise ValueError("missing or reused frozen function owner")
        result = self.members[owner]
        if not exact_frozen_equal(plan, result.plan):
            raise ValueError("frozen function plan differs")
        self.used.add(owner)
        capture = kwargs["capture"]
        streams = {"raw": kwargs["rng"]}
        if kwargs.get("fit_rng") is not None:
            streams["fit"] = kwargs["fit_rng"]
        if kwargs.get("calibration_rng") is not None:
            streams["calibration"] = kwargs["calibration_rng"]
        start = len(capture.freeze())
        cursor = start
        while cursor < len(self.raw) and self.raw[cursor].owner[: len(owner)] == owner:
            draw = self.raw[cursor]
            self.bindings.validate_primitive(cursor, streams[draw.stream])
            if cursor not in self.bindings.covered:
                raise ValueError("frozen function raw draw lacks retained binding")
            recorded_draw(
                streams[draw.stream],
                capture,
                owner=draw.owner,
                role=draw.role,
                distribution=draw.distribution,
                shape=draw.shape,
                parameters=draw.parameters,
            )
            if not exact_frozen_equal(capture.freeze()[-1], draw):
                raise ValueError("frozen function raw transcript differs")
            cursor += 1
        if cursor == start:
            raise ValueError("frozen function has no owned construction draws")
        return result

    def root(self, plan: Any, decisions: Any, **kwargs: Any):
        result = self._take(plan, kwargs)
        if result.calibration_id != kwargs["calibration_id"]:
            raise ValueError("frozen root calibration identity differs")
        return result

    def function(self, plan: Any, decisions: Any, **kwargs: Any):
        result = self._take(plan, kwargs)
        calibration = getattr(result, "calibration", None)
        if calibration is not None:
            import numpy as np

            if calibration.identity != kwargs["calibration_id"] or not np.array_equal(
                np.asarray(calibration.sample), kwargs["calibration"]
            ):
                raise ValueError("frozen function calibration differs from finalized ancestors")
        return result

    def finish(self, result: Any, data: dict[str, Any]) -> None:
        if self.used != set(self.members) or not construction_matches(result, data):
            raise ValueError("typed I2 frozen construction differs")
