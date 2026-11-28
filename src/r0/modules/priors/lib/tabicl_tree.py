"""Pinned noncausal tree architecture with independent frozen XGBoost fits."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.joint_root_base import JointRootBase
from r0.modules.priors.lib.linear import LinearRecipe
from r0.modules.priors.lib.prototype_root_base import PrototypeRootBase
from r0.modules.priors.lib.source_root_base import SourceRootBase

if TYPE_CHECKING:
    from r0.modules.priors.lib.sampled_xgboost_graph import SampledXGBoostGraph

_DEFAULT = CausalLimits()


def sample_tabicl_tree_graph(
    task: LinearRecipe,
    *,
    architecture_rng: np.random.Generator,
    parameter_rng: np.random.Generator,
    input_rng: np.random.Generator,
    target_rng: np.random.Generator,
    backend_rng: np.random.Generator,
    fit_rows: int = 128,
    noise_std: float = 0.01,
    pre_sample_noise_std: bool = False,
    root: JointRootBase | SourceRootBase | PrototypeRootBase | None = None,
    limits: CausalLimits = _DEFAULT,
) -> SampledXGBoostGraph:
    """Sample source geometry; fit each tree on an independent Gaussian table.

    This is the named independent-fit adaptation, not upstream per-batch fitting
    on actual layer inputs. Features are roots and targets are the final layer.
    An authored root extends the source architecture without changing fit inputs.
    """
    from r0.modules.priors.lib.raw_draw_capture import raw_transactions
    from r0.modules.priors.lib.sampled_xgboost_graph import sample_parameterized_xgboost_graph
    from r0.modules.priors.lib.tabicl_tree_architecture import (
        sample_tabicl_tree_architecture,
        validate_tabicl_tree_controls,
    )
    from r0.modules.priors.lib.xgboost_fit_plan import XGBoostFitPlan
    from r0.modules.priors.lib.xgboost_parameter_sampling import XGBoostParameterPrior

    validate_tabicl_tree_controls(task, noise_std, pre_sample_noise_std, root, limits)
    outputs = task.classes if task.task_type == "multiclass" else 1
    # Validate fit geometry before copying caller streams.
    XGBoostFitPlan(input_width=task.features, output_width=outputs, rows=fit_rows)
    with raw_transactions(
        dict(
            architecture=architecture_rng,
            parameters=parameter_rng,
            inputs=input_rng,
            targets=target_rng,
            backend=backend_rng,
        ),
        None,
    ) as (streams, _):
        base = sample_tabicl_tree_architecture(
            task,
            active=streams["architecture"],
            fit_rows=fit_rows,
            noise_std=noise_std,
            pre_sample_noise_std=pre_sample_noise_std,
            root=root,
            limits=limits,
        )
        priors = tuple(
            (
                index,
                XGBoostParameterPrior(
                    XGBoostFitPlan(
                        input_width=node.function.input_width,
                        output_width=node.function.output_width,
                        rows=fit_rows,
                    )
                ),
            )
            for index, node in enumerate(base.nodes[1:], 1)
        )
        return sample_parameterized_xgboost_graph(
            base,
            tuple(priors),
            parameter_rng=streams["parameters"],
            input_rng=streams["inputs"],
            target_rng=streams["targets"],
            backend_rng=streams["backend"],
        )
