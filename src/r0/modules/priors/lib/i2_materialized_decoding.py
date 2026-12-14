"""Frozen plain joint graphs: raw replay and parent-fit provenance, without refitting."""

import copy
from dataclasses import replace
from typing import Any

import torch

from r0.modules.priors.lib.exact_frozen_record import exact_frozen_equal
from r0.modules.priors.lib.fitted_fit_decoding import decode_fitted_raw_draw
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.functional_causal_decoding import functional_recipe_from_dict
from r0.modules.priors.lib.functional_causal_evaluation import sample_functional_prefix
from r0.modules.priors.lib.functional_prefix import FunctionalPrefix
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot, snapshot_generator
from r0.modules.priors.lib.gp_column_decoding import gp_fields
from r0.modules.priors.lib.graph_precision import graph_precision
from r0.modules.priors.lib.i2_raw_bindings import FrozenRawBindings
from r0.modules.priors.lib.joint_function_realization_decoding import (
    joint_function_realization_from_dict,
)
from r0.modules.priors.lib.joint_graph_admission import admit_joint_graph
from r0.modules.priors.lib.joint_graph_plans import JointGraphPlan
from r0.modules.priors.lib.joint_graph_request import JointGraphRequest
from r0.modules.priors.lib.joint_operation_registry import JointOperationRegistry
from r0.modules.priors.lib.joint_root_plans import JointRootPlan
from r0.modules.priors.lib.joint_root_realization import (
    JointRootRealization,
    RootFunctionRealization,
)
from r0.modules.priors.lib.joint_root_realization_decoding import joint_root_realization_from_dict
from r0.modules.priors.lib.linear_versions import FP32_LINEAR
from r0.modules.priors.lib.materialized_joint_graph import MaterializedJointGraph
from r0.modules.priors.lib.materialized_parent_graph import MaterializedParentGraph
from r0.modules.priors.lib.parent_function_realization import (
    ParentCalibrationReceipt,
    ParentFunctionRealization,
)
from r0.modules.priors.lib.raw_draw_capture import RawDrawLedger
from r0.modules.priors.lib.raw_draw_records import RawDrawRecord
from r0.modules.priors.lib.sampled_functional_graph import GraphCalibrationReceipt
from r0.modules.priors.lib.sampled_graph_decoding import construction_matches


def validate_materialized_raw(
    graph: MaterializedJointGraph | MaterializedParentGraph,
    initial: tuple[GeneratorSnapshot, ...],
    final: tuple[GeneratorSnapshot, ...],
    pipeline_ranges: tuple[tuple[int, int], ...] = (),
) -> None:
    graph.validate_structure(initial, final)
    roles = ("named", "raw", "calibration", "fit")
    streams = {
        role: state.restore(byte_limit=graph.request.raw_limits.state_bytes)
        for role, state in zip(roles, initial, strict=True)
    }
    bindings = FrozenRawBindings(graph)
    for start, stop in pipeline_ranges:
        bindings.covered.update(range(start, stop))
    starts = {receipt.raw_start: receipt for receipt in graph.calibrations}
    for i, draw in enumerate(graph.raw):
        if i in starts:
            receipt = starts[i]
            bindings.covered.update(range(i, receipt.raw_stop))
            clone = copy.deepcopy(streams["calibration"])
            ledger = RawDrawLedger(limits=graph.admission.raw_limits)
            with ledger.transactions({"calibration": clone}) as (staged, capture):
                prefix = FunctionalPrefix(
                    graph.runtime.nodes[: receipt.node],
                    graph.request.calibration_rows,
                    graph.request.limits,
                )
                values = sample_functional_prefix(
                    prefix,
                    rng=staged["calibration"],
                    fp32=graph.request.task.version == FP32_LINEAR,
                    owner=(
                        "graph",
                        "construction",
                        f"node:{receipt.node}",
                        receipt.role
                        if isinstance(receipt, ParentCalibrationReceipt)
                        else "function-fit",
                    ),
                    capture=capture,
                )
            expected_draws = tuple(replace(r, sequence=r.sequence + i) for r in ledger.freeze())
            if not exact_frozen_equal(expected_draws, graph.raw[i : receipt.raw_stop]):
                raise ValueError("materialized graph parent calibration transcript differs")
            parents = torch.cat(tuple(values.states[p] for p in receipt.parents), dim=1)
            realization = graph.realizations[receipt.node]
            if isinstance(receipt, ParentCalibrationReceipt):
                from r0.modules.priors.lib.i2_parent_frozen import parent_calibration_values

                if not isinstance(realization, ParentFunctionRealization):
                    raise ValueError("parent calibration receipt has no parent function")
                parents, sample = parent_calibration_values(realization, receipt.role, parents)
            else:
                sample = getattr(realization, "calibration", None)
            if sample is None or not torch.equal(parents, parents.new_tensor(sample.sample)):
                raise ValueError("materialized graph fit inputs differ from frozen parents")
        if draw.stream not in ("raw", "calibration", "fit"):
            raise ValueError("materialized graph raw stream is unsupported")
        bindings.validate_primitive(i, streams["raw"])
        draw.replay(streams[draw.stream])
    if bindings.covered != set(range(len(graph.raw))):
        raise ValueError("graph retains raw draws without frozen construction ownership")
    for role, expected in zip(roles, final, strict=True):
        if role != "named" and not exact_frozen_equal(
            snapshot_generator(streams[role], byte_limit=graph.request.raw_limits.state_bytes),
            expected,
        ):
            raise ValueError("materialized graph final stream differs")


def materialized_joint_graph_from_dict(
    data: dict[str, Any],
    *,
    expected_request: JointGraphRequest,
    expected_plan: JointGraphPlan,
    expected_registry: JointOperationRegistry,
    initial: tuple[GeneratorSnapshot, ...],
    final: tuple[GeneratorSnapshot, ...],
    pipeline_ranges: tuple[tuple[int, int], ...] = (),
) -> MaterializedJointGraph:
    limits = expected_request.limits
    admit_function_metadata(data, limits)
    values = gp_fields(data, MaterializedJointGraph)
    for key, expected in (
        ("request", expected_request),
        ("plan", expected_plan),
        ("registry", expected_registry),
    ):
        if not construction_matches(expected, values[key]):
            raise ValueError("materialized graph named controls differ")
    realizations: list[JointRootRealization | RootFunctionRealization] = []
    raw_realizations = values["realizations"]
    if type(raw_realizations) not in (list, tuple) or len(raw_realizations) != len(
        expected_plan.nodes
    ):
        raise ValueError("materialized graph realization count differs")
    with graph_precision(expected_request.task.version):
        for node, raw in zip(expected_plan.nodes, raw_realizations, strict=True):
            if isinstance(node.mechanism, JointRootPlan):
                realizations.append(
                    joint_root_realization_from_dict(
                        raw, decisions=expected_registry.decisions, limits=limits
                    )
                )
            else:
                realizations.append(
                    joint_function_realization_from_dict(
                        raw, decisions=expected_registry.decisions, limits=limits
                    )
                )
    if type(values["calibrations"]) not in (list, tuple) or len(values["calibrations"]) > len(
        expected_plan.nodes
    ):
        raise ValueError("materialized graph calibration count differs")
    calibrations: list[GraphCalibrationReceipt] = []
    for raw in values["calibrations"]:
        fields = gp_fields(raw, GraphCalibrationReceipt)
        fields["parents"] = tuple(fields["parents"])
        calibrations.append(GraphCalibrationReceipt(**fields))
    if (
        type(values["raw"]) not in (list, tuple)
        or len(values["raw"]) > expected_request.raw_limits.draws
    ):
        raise ValueError("materialized graph raw count exceeds limits")
    draws = tuple(decode_fitted_raw_draw(gp_fields(raw, RawDrawRecord)) for raw in values["raw"])
    result = MaterializedJointGraph(
        expected_request,
        expected_plan,
        expected_registry,
        expected_plan.owners(),
        tuple(realizations),
        tuple(calibrations),
        draws,
        admit_joint_graph(expected_request, expected_plan, expected_registry),
        functional_recipe_from_dict(values["runtime"], limits=limits),
        values["version"],
    )
    if not construction_matches(result, data):
        raise ValueError("materialized graph archive differs from frozen reconstruction")
    with graph_precision(expected_request.task.version):
        validate_materialized_raw(result, initial, final, pipeline_ranges)
    return result
