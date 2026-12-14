"""Frozen parent graph decoding within an already verified I2 proposal scope."""

from typing import Any

from r0.modules.priors.lib.fitted_fit_decoding import decode_fitted_raw_draw
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.functional_causal_decoding import functional_recipe_from_dict
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot
from r0.modules.priors.lib.gp_column_decoding import gp_fields
from r0.modules.priors.lib.graph_precision import graph_precision
from r0.modules.priors.lib.i2_materialized_decoding import validate_materialized_raw
from r0.modules.priors.lib.i2_parent_frozen import frozen_parent_from_dict
from r0.modules.priors.lib.joint_graph_admission import admit_joint_graph
from r0.modules.priors.lib.joint_graph_plans import JointGraphPlan
from r0.modules.priors.lib.joint_graph_request import JointGraphRequest
from r0.modules.priors.lib.joint_operation_registry import JointOperationRegistry
from r0.modules.priors.lib.joint_root_plans import JointRootPlan
from r0.modules.priors.lib.joint_root_realization import JointRootRealization
from r0.modules.priors.lib.joint_root_realization_decoding import joint_root_realization_from_dict
from r0.modules.priors.lib.materialized_parent_graph import MaterializedParentGraph
from r0.modules.priors.lib.parent_composition_plans import (
    ParentCompositionPrior,
    ParentFunctionPlan,
)
from r0.modules.priors.lib.parent_function_realization import (
    ParentCalibrationReceipt,
    ParentFunctionRealization,
)
from r0.modules.priors.lib.raw_draw_records import RawDrawRecord
from r0.modules.priors.lib.sampled_graph_decoding import construction_matches


def materialized_parent_from_dict(
    data: dict[str, Any],
    *,
    expected_request: JointGraphRequest,
    expected_plan: JointGraphPlan,
    expected_registry: JointOperationRegistry,
    composition: ParentCompositionPrior,
    initial: tuple[GeneratorSnapshot, ...],
    final: tuple[GeneratorSnapshot, ...],
    pipeline_ranges: tuple[tuple[int, int], ...] = (),
) -> MaterializedParentGraph:
    limits = expected_request.limits
    admit_function_metadata(data, limits)
    values = gp_fields(data, MaterializedParentGraph)
    for key, expected in (
        ("request", expected_request),
        ("plan", expected_plan),
        ("registry", expected_registry),
        ("composition", composition),
    ):
        if not construction_matches(expected, values[key]):
            raise ValueError("I2 parent named controls differ")
    if type(values["realizations"]) not in (tuple, list) or len(values["realizations"]) != len(
        expected_plan.nodes
    ):
        raise ValueError("I2 parent realization count differs")
    realizations: list[JointRootRealization | ParentFunctionRealization] = []
    with graph_precision(expected_request.task.version):
        for node, raw in zip(expected_plan.nodes, values["realizations"], strict=True):
            if isinstance(node.mechanism, JointRootPlan):
                realizations.append(
                    joint_root_realization_from_dict(
                        raw, decisions=expected_registry.decisions, limits=limits
                    )
                )
            elif isinstance(node.mechanism, ParentFunctionPlan):
                realizations.append(
                    frozen_parent_from_dict(
                        raw,
                        plan=node.mechanism,
                        decisions=expected_registry.decisions,
                        limits=limits,
                    )
                )
            else:
                raise ValueError("I2 parent graph requires parent plans")
    if (
        type(values["raw"]) not in (tuple, list)
        or len(values["raw"]) > expected_request.raw_limits.draws
    ):
        raise ValueError("I2 parent raw count exceeds limits")
    raw = tuple(decode_fitted_raw_draw(gp_fields(d, RawDrawRecord)) for d in values["raw"])
    if type(values["calibrations"]) not in (tuple, list) or len(values["calibrations"]) > len(raw):
        raise ValueError("I2 parent calibration count exceeds raw ledger")
    receipts: list[ParentCalibrationReceipt] = []
    for item in values["calibrations"]:
        fields = gp_fields(item, ParentCalibrationReceipt)
        fields["parents"] = tuple(fields["parents"])
        receipts.append(ParentCalibrationReceipt(**fields))
    result = MaterializedParentGraph(
        expected_request,
        expected_plan,
        expected_registry,
        expected_plan.owners(),
        tuple(realizations),
        tuple(receipts),
        raw,
        admit_joint_graph(expected_request, expected_plan, expected_registry),
        functional_recipe_from_dict(values["runtime"], limits=limits),
        composition,
        values["version"],
    )
    if not construction_matches(result, data):
        raise ValueError("I2 parent archive differs from frozen reconstruction")
    with graph_precision(expected_request.task.version):
        validate_materialized_raw(result, initial, final, pipeline_ranges)
    return result
