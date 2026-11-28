"""Shared source geometry/noise laws; fitting-population choice stays explicit."""

import numpy as np

from r0.modules.priors.lib.activation_sampling import finite_number
from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.frozen_function_primitives import FrozenLinearFunction
from r0.modules.priors.lib.functional_causal import FunctionalCausalRecipe
from r0.modules.priors.lib.functional_causal_node import FunctionalCausalNode
from r0.modules.priors.lib.joint_root_base import JointRootBase
from r0.modules.priors.lib.linear import LinearRecipe
from r0.modules.priors.lib.prototype_root_base import PrototypeRootBase
from r0.modules.priors.lib.sampled_source_root_base import SampledSourceRootBase
from r0.modules.priors.lib.source_root_base import SourceRootBase

type TabICLRoot = JointRootBase | SourceRootBase | SampledSourceRootBase | PrototypeRootBase


def validate_tabicl_tree_controls(
    task: LinearRecipe,
    noise_std: float,
    pre_sample_noise_std: bool,
    root: TabICLRoot | None,
    limits: CausalLimits,
) -> None:
    if (
        type(task) is not LinearRecipe
        or type(limits) is not CausalLimits
        or not finite_number(noise_std)
        or noise_std < 0
        or type(pre_sample_noise_std) is not bool
        or root is not None
        and (
            type(root)
            not in (JointRootBase, SourceRootBase, SampledSourceRootBase, PrototypeRootBase)
            or root.width != task.features
        )
    ):
        raise ValueError("invalid TabICL tree task, noise or limits")


def sample_tabicl_tree_architecture(
    task: LinearRecipe,
    *,
    active: np.random.Generator,
    fit_rows: int,
    noise_std: float,
    pre_sample_noise_std: bool,
    root: TabICLRoot | None,
    limits: CausalLimits,
) -> FunctionalCausalRecipe:
    """Caller validates controls and owns the outer all-stream transaction."""
    outputs = task.classes if task.task_type == "multiclass" else 1
    hidden_layers = int(active.integers(1, 3))
    hidden_width = int(active.integers(3, 10))
    widths = (task.features,) + (hidden_width,) * hidden_layers + (outputs,)
    limits.admit_dimensions(
        widths,
        ((),) + tuple((i,) for i in range(len(widths) - 1)),
        rows=task.rows,
        calibration_rows=fit_rows,
        features=task.features,
        outputs=outputs,
        extra_parameters=task.features**2
        + sum(a * b for a, b in zip(widths, widths[1:], strict=False)),
    )
    root_matrix = tuple(
        tuple(float(i == j) for j in range(task.features)) for i in range(task.features)
    )
    nodes: list[FunctionalCausalNode] = [
        FunctionalCausalNode(
            (),
            FrozenLinearFunction(root_matrix),
            root or JointRootBase("gaussian", task.features),
            version="functional-causal-node-v2"
            if isinstance(root, (SourceRootBase, PrototypeRootBase))
            else "functional-causal-node-v1",
        )
    ]
    for index, width in enumerate(widths[1:], 1):
        noise = (
            (0.0,) * width
            if index == 1
            else (
                tuple(float(v) for v in np.abs(active.normal(0, noise_std, width)))
                if pre_sample_noise_std
                else (noise_std,) * width
            )
        )
        matrix = tuple((0.0,) * widths[index - 1] for _ in range(width))
        nodes.append(
            FunctionalCausalNode((index - 1,), FrozenLinearFunction(matrix), noise_scale=noise)
        )
    return FunctionalCausalRecipe(
        task,
        tuple(nodes),
        tuple((0, j) for j in range(task.features)),
        tuple((len(widths) - 1, j) for j in range(outputs)),
        limits,
    )
