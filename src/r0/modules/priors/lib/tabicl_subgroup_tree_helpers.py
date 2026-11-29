"""Source bindings and actual-parent evaluation for subgroup-bound trees."""

from dataclasses import replace

import numpy as np

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.functional_causal import FunctionalCausalRecipe
from r0.modules.priors.lib.functional_causal_evaluation import (
    evaluate_functional_prefix,
    functional_rng,
)
from r0.modules.priors.lib.functional_prefix import FunctionalPrefix
from r0.modules.priors.lib.joint_function_admission import function_record_cost
from r0.modules.priors.lib.linear import LinearRecipe
from r0.modules.priors.lib.raw_draw_capture import RawDrawLedger
from r0.modules.priors.lib.raw_draw_records import RawDrawLimits
from r0.modules.priors.lib.root_populations import RootPopulations
from r0.modules.priors.lib.sampled_population_xgboost import admit_sampled_population_xgboost
from r0.modules.priors.lib.sampled_source_root_profile import SampledSourceRootProfile
from r0.modules.priors.lib.source_root_base import SourceRootBase
from r0.modules.priors.lib.source_root_batch import draw_source_root_batch_reference
from r0.modules.priors.lib.source_root_profiles import SourceRootProfile
from r0.modules.priors.lib.tabicl_conversion_options import TabICLConversionOptions
from r0.modules.priors.lib.tabicl_group_prior import TabICLSubgroup
from r0.modules.priors.lib.tabicl_population_tree import tabicl_population_blueprint
from r0.modules.priors.lib.xgboost_parameter_sampling import XGBoostParameterPrior
from r0.modules.priors.lib.xgboost_population_graph import admit_xgboost_population_graph
from r0.modules.priors.lib.xgboost_population_plan import PopulationXGBoostPlan


def tree_root_profile(subgroup: TabICLSubgroup, task: LinearRecipe, raw: RawDrawLimits):
    if type(subgroup) is not TabICLSubgroup or type(task) is not LinearRecipe:
        raise ValueError("tree requires exact subgroup and scalar carrier")
    subgroup.validate_replay()
    if subgroup.mechanism != "tree" or task.task_type != "regression" or task.noise_ratio != 0:
        raise ValueError("tree requires a tree subgroup and noiseless regression carrier")
    # Pinned TreeSCM overrides causal mode and MLP depth/width per table.
    return SourceRootProfile(
        task.features,
        selector="tabicl-code-" + str(subgroup.group.switch("sampling")),
        presample_gaussian=subgroup.group.switch("pre_sample_cause_stats") is True,
        raw_limits=raw,
    )


def tree_options(subgroup: TabICLSubgroup, task: LinearRecipe, options: TabICLConversionOptions):
    if (
        type(options) is not TabICLConversionOptions
        or options.multiclass_type != subgroup.group.switch("multiclass_type")
        or not task.features <= options.max_features <= 256
        or options.classes > 100
        or options.raw_limits != subgroup.group.raw_limits
    ):
        raise ValueError("tree conversion differs from group controls or carrier limits")


def tree_blueprint(
    subgroup: TabICLSubgroup,
    task: LinearRecipe,
    roots: SampledSourceRootProfile,
    rng: np.random.Generator,
    limits: CausalLimits,
    raw: RawDrawLimits,
):
    return tabicl_population_blueprint(
        task,
        architecture_rng=rng,
        population="batch-refit-reference",
        fit_rows=task.rows,
        noise_std=subgroup.value("noise_std"),
        pre_sample_noise_std=subgroup.group.switch("pre_sample_noise_std") is True,
        root=SourceRootBase(roots.law),
        limits=limits,
        raw_limits=raw,
    )


def tree_root_rows(
    roots: SampledSourceRootProfile,
    rows: int,
    rng: np.random.Generator,
    limits: CausalLimits,
    ledger: RawDrawLedger,
):
    modes = tuple(
        "standardize"
        if c.family == "categorical"
        else "center"
        if c.family == "zipf"
        else "identity"
        for c in roots.law.coordinates
    )
    return draw_source_root_batch_reference(
        roots.law,
        modes=modes,
        rows=rows,
        rng=rng,
        capture=ledger,
        limits=limits,
    )


def tree_parent_inputs(
    runtime: FunctionalCausalRecipe, node: int, context: RootPopulations, seed: int, task_id: int
):
    prefix = FunctionalPrefix(runtime.nodes[:node], runtime.task.rows, runtime.limits)
    result = evaluate_functional_prefix(
        prefix,
        rng=lambda *keys: functional_rng(seed, task_id, *keys),
        root_populations=context,
    )
    return np.concatenate([result.states[p].numpy() for p in runtime.nodes[node].parents], axis=1)


def admit_tree_context(
    base: FunctionalCausalRecipe,
    priors: tuple[tuple[int, XGBoostParameterPrior], ...],
    retained: object,
    options: TabICLConversionOptions,
    seed: int,
    task_id: int,
) -> None:
    """Reserve normalized roots, subgroup custody and conversion before backend work."""
    limits, raw = options.limits, options.raw_limits
    reservation = admit_sampled_population_xgboost(
        base, priors, "batch-refit-reference", seed, task_id, limits, raw
    )
    numbers, storage = function_record_cost(retained, limits)
    # Output table, category boundaries, occupied permutations and scalar gates.
    # This is a conservative operational bound, not a change to sampled counts.
    rows, width = base.task.rows, base.task.features
    conversion_numbers = rows * (options.max_features + 1) + (width + 1) * (
        2 * options.category_limit + rows + 16
    )
    worst: list[tuple[int, PopulationXGBoostPlan]] = []
    for node, prior in priors:
        assert isinstance(prior.base, PopulationXGBoostPlan)
        worst.append((node, replace(prior.base, depth=prior.depth_cap, estimators=prior.count_cap)))
    admit_xgboost_population_graph(
        base,
        tuple(worst),
        "batch-refit-reference",
        seed,
        task_id,
        limits,
        raw,
        parameter_reservation=(
            reservation[0] + 4 * (numbers + conversion_numbers),
            reservation[1] + 4 * (storage + 128 * conversion_numbers) + 8 * raw.state_bytes,
        ),
    )
