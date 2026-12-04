"""Dispatch retained source populations before ordinary iid graph inspection."""

from collections.abc import Callable, Sequence
from typing import Any

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.gp_inspection_dispatch import gp_inspection
from r0.modules.priors.lib.training_task import TrainingTask


def source_inspection(
    task: TrainingTask,
    raw: dict[str, Any],
    indices: Sequence[int],
    add: Callable[..., None],
    *,
    component: int | None,
    limits: CausalLimits | None,
) -> dict[str, Any] | None:
    if raw.get("version") == "sampled-typed-intervention-policy-v1":
        from r0.modules.priors.lib.typed_policy_output import typed_policy_steps

        if component is not None:
            raise ValueError("typed policies do not have composite children")
        return typed_policy_steps(task, indices, add, limits=limits)
    if raw.get("version") == "sampled-intervention-policy-v1":
        from r0.modules.priors.lib.intervention_policy_output import policy_steps

        if component is not None:
            raise ValueError("sampled policies do not have composite children")
        return policy_steps(task, indices, add, limits=limits)

    if raw.get("version") == "causal-intervention-v1":
        from r0.modules.priors.lib.causal_intervention_inspection import intervention_steps

        if component is not None:
            raise ValueError("interventions do not have composite children")
        return intervention_steps(task, indices, add, limits=limits)
    if raw.get("version") == "sampled-i2-proposed-geometry-v1":
        from r0.modules.priors.lib.i2_geometry_inspection import i2_geometry_steps

        if component is not None:
            raise ValueError("I2 geometry has no composite children")
        return i2_geometry_steps(task, indices, add, limits=limits)
    if raw.get("version") == "tabicl-retried-source-r0-v1":
        from r0.modules.priors.lib.tabicl_retry_inspection import tabicl_retried_source_steps

        if component is not None:
            raise ValueError("retried source has no composite children")
        return tabicl_retried_source_steps(task, indices, add, limits=limits)
    if raw.get("version") == "tabicl-addressed-source-r0-v1":
        from r0.modules.priors.lib.tabicl_addressed_source_inspection import (
            tabicl_addressed_source_steps,
        )

        if component is not None:
            raise ValueError("addressed source has no composite children")
        return tabicl_addressed_source_steps(task, indices, add, limits=limits)
    if raw.get("version") == "tabicl-causal-mlp-v1":
        from r0.modules.priors.lib.tabicl_causal_inspection import tabicl_causal_mlp_steps

        if component is not None:
            raise ValueError("causal MLP has no composite children")
        return tabicl_causal_mlp_steps(task, indices, add, limits=limits)
    if raw.get("version") == "tabicl-addressed-noncausal-scm-r0-v1":
        from r0.modules.priors.lib.tabicl_fixed_scm_inspection import tabicl_addressed_scm_steps

        if component is not None:
            raise ValueError("addressed SCM has no composite children")
        return tabicl_addressed_scm_steps(task, indices, add, limits=limits)
    if raw.get("version") == "tabicl-subgroup-tree-v1":
        from r0.modules.priors.lib.tabicl_subgroup_tree_inspection import tabicl_subgroup_tree_steps

        if component is not None:
            raise ValueError("TabICL subgroup tree has no composite children")
        return tabicl_subgroup_tree_steps(task, indices, add, limits=limits)
    if raw.get("version") == "tabicl-addressed-mlp-r0-v1":
        from r0.modules.priors.lib.tabicl_fixed_inspection import tabicl_addressed_steps

        if component is not None:
            raise ValueError("addressed MLP has no composite children")
        return tabicl_addressed_steps(task, indices, add, limits=limits)
    if raw.get("version") == "tabicl-converted-mlp-v1":
        from r0.modules.priors.lib.tabicl_converted_inspection import tabicl_converted_steps

        if component is not None:
            raise ValueError("converted TabICL MLP has no composite children")
        return tabicl_converted_steps(task, indices, add, limits=limits)
    if raw.get("version") == "tabicl-subgroup-scalar-mlp-v1":
        from r0.modules.priors.lib.tabicl_scalar_inspection import tabicl_scalar_steps

        if component is not None:
            raise ValueError("TabICL scalar MLP has no composite children")
        return tabicl_scalar_steps(task, indices, add, limits=limits)
    if raw.get("version") == "tabicl-population-network-v1":
        from r0.modules.priors.lib.tabicl_population_inspection import tabicl_population_steps

        if component is not None:
            raise ValueError("TabICL population networks have no composite children")
        return tabicl_population_steps(task, indices, add, limits=limits)
    return gp_inspection(task, raw, indices, add, component=component, limits=limits)
