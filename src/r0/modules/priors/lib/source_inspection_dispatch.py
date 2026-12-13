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
    if raw.get("version") == "row-population-chain-r0-v1":
        from r0.modules.priors.lib.population_chain_inspection import population_chain_steps

        if component is not None:
            raise ValueError("Row chains do not have composite children")
        return population_chain_steps(task, indices, add, limits=limits)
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
    if raw.get("version") in (
        "full-hyperprior-intervention-r0-v1",
        "full-hyperprior-intervention-r0-v2",
    ):
        from r0.modules.priors.lib.full_hyperprior_inspection import full_hyperprior_steps

        if component is not None:
            raise ValueError("full hyperprior intervention has no composite children")
        return full_hyperprior_steps(task, indices, add, limits=limits)

    if raw.get("version") == "p1-sampled-class-boundaries-r0-v1":
        from r0.modules.priors.lib.paper_boundary_inspection import paper_boundary_steps

        if component is not None:
            raise ValueError("paper boundary adapter has no composite children")
        return paper_boundary_steps(task, indices, add, limits=limits)

    if raw.get("version") == "pfn-gp-gamma-hyperprior-v1":
        from r0.modules.priors.lib.pfn_gp_inspection import pfn_gp_steps

        if component is not None:
            raise ValueError("PFN GP has no composite children")
        return pfn_gp_steps(task, indices, add, limits=limits)

    if raw.get("version") == "environment-count-mixture-r0-v1":
        from r0.modules.priors.lib.environment_mixture_inspection import environment_mixture_steps

        if component is not None:
            raise ValueError("environment mixture has no composite children")
        return environment_mixture_steps(task, indices, add, limits=limits)
    if raw.get("version") == "environment-assembly-r0-v1":
        from r0.modules.priors.lib.environment_inspection import assembly_steps

        if component is not None:
            raise ValueError("environment assembly has no composite children")
        return assembly_steps(task, indices, add, limits=limits)
    if raw.get("version") == "reweighted-environment-r0-v1":
        from r0.modules.priors.lib.environment_inspection import environment_steps

        if component is not None:
            raise ValueError("environment selection has no composite children")
        return environment_steps(task, indices, add, limits=limits)
    if raw.get("version") == "distribution-scaled-edge-r0-v1":
        from r0.modules.priors.lib.distribution_edge_inspection import distribution_edge_steps

        if component is not None:
            raise ValueError("distribution-scaled edges have no composite children")
        return distribution_edge_steps(task, indices, add, limits=limits)
    if raw.get("version") in ("mitra-task-realized-r0-v1", "mitra-fit128-realized-r0-v1"):
        from r0.modules.priors.lib.mitra_inspection import mitra_steps

        if component is not None:
            raise ValueError("Mitra sources have no composite children")
        return mitra_steps(task, indices, add, limits=limits)
    if raw.get("version") == "sampled-i2-typed-actual-batch-v1":
        from r0.modules.priors.lib.i2_typed_batch_inspection import i2_typed_batch_steps

        if component is not None:
            raise ValueError("typed I2 batch has no composite children")
        return i2_typed_batch_steps(task, indices, add, limits=limits)
    if raw.get("version") == "sampled-i2-converted-geometry-v1":
        from r0.modules.priors.lib.i2_converted_inspection import i2_converted_steps

        if component is not None:
            raise ValueError("typed I2 has no composite children")
        return i2_converted_steps(task, indices, add, limits=limits)
    if raw.get("version") == "sampled-i2-actual-batch-v1":
        from r0.modules.priors.lib.i2_batch_inspection import i2_batch_steps

        if component is not None:
            raise ValueError("I2 batch has no composite children")
        return i2_batch_steps(task, indices, add, limits=limits)
    if raw.get("version") in (
        "sampled-i2-proposed-geometry-v1",
        "sampled-i2-pipeline-geometry-v2",
        "sampled-i2-parent-geometry-v3",
    ):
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
