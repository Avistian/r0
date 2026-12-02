"""Frozen parent-member equations and independent calibration inputs for I2."""

from typing import Any

import torch

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.frozen_function_decoding import frozen_function_from_dict
from r0.modules.priors.lib.frozen_function_evaluation import evaluate_admitted_function
from r0.modules.priors.lib.gp_column_decoding import gp_fields
from r0.modules.priors.lib.joint_function_realization_decoding import (
    joint_function_realization_from_dict,
)
from r0.modules.priors.lib.joint_sampling_records import JointSamplingRecord
from r0.modules.priors.lib.parent_composition_plans import ParentFunctionPlan
from r0.modules.priors.lib.parent_function_realization import ParentFunctionRealization
from r0.modules.priors.lib.sampled_graph_decoding import construction_matches


def frozen_parent_from_dict(
    data: dict[str, Any],
    *,
    plan: ParentFunctionPlan,
    decisions: JointSamplingRecord,
    limits: CausalLimits,
) -> ParentFunctionRealization:
    fields = gp_fields(data, ParentFunctionRealization)
    if not construction_matches(plan, fields["plan"]):
        raise ValueError("I2 parent plan differs from named continuation")
    if type(fields["children"]) not in (tuple, list) or len(fields["children"]) != len(
        plan.children
    ):
        raise ValueError("I2 parent children differ from plan")
    children = tuple(
        joint_function_realization_from_dict(c, decisions=decisions, limits=limits)
        for c in fields["children"]
    )
    joint = (
        None
        if fields["joint"] is None
        else joint_function_realization_from_dict(
            fields["joint"], decisions=decisions, limits=limits
        )
    )
    reducer = (
        None
        if fields["reducer"] is None
        else joint_function_realization_from_dict(
            fields["reducer"], decisions=decisions, limits=limits
        )
    )
    result = ParentFunctionRealization(
        plan,
        children,
        joint,
        reducer,
        frozen_function_from_dict(fields["function"], limits=limits),
        fields["version"],
    )
    result.validate(decisions)
    if not construction_matches(result, data):
        raise ValueError("I2 frozen parent equation differs")
    return result


def parent_calibration_values(
    realization: ParentFunctionRealization, role: str, values: torch.Tensor
):
    if role == "joint-fit":
        member = realization.joint
        expected = values
    elif role == "reducer-fit":
        member = realization.reducer
        transformed = (
            [evaluate_admitted_function(realization.joint.function, values)]
            if realization.joint
            else []
        )
        offset = 0
        for child in realization.children:
            width = child.function.input_width
            transformed.append(
                evaluate_admitted_function(child.function, values[:, offset : offset + width])
            )
            offset += width
        expected = torch.cat(transformed, dim=1)
    else:
        roles = [f"parent:{i}-fit" for i in range(len(realization.children))]
        if role not in roles:
            raise ValueError("unknown I2 parent calibration role")
        index = roles.index(role)
        member = realization.children[index]
        offset = sum(c.function.input_width for c in realization.children[:index])
        expected = values[:, offset : offset + member.function.input_width]
    sample = getattr(member, "calibration", None)
    if sample is None:
        raise ValueError("I2 parent fit receipt lacks retained population")
    return expected, sample
