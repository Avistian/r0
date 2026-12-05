"""Classify requests that sample a fresh source mechanism at each task identity."""

import json

from r0.modules.generation.lib.requests import RunRequest


def fresh_source_request(request: RunRequest) -> bool:
    from r0.modules.generation.lib.dataset_family import is_dataset_family, select_dataset_family

    if is_dataset_family(request):
        return fresh_source_request(select_dataset_family(request, request.start)[0])
    if request.construction is not None and (
        json.loads(request.construction.controls_json).get("topology") == "source-quality-retry"
    ):
        from r0.modules.generation.lib.quality_freshness import quality_request_is_fresh

        return quality_request_is_fresh(request)

    from r0.modules.priors import CausalLimits, DirectForestRecipe, MitraRecipe, TabForestRecipe

    if isinstance(request.recipe, (TabForestRecipe, MitraRecipe, DirectForestRecipe)):
        # This request fits a new independent tree for each source task identity.
        # A frozen RealizedTabForestRecipe is intentionally not admitted here.
        return True
    from r0.modules.priors.lib.probability_forest_recipe import ProbabilityForestRecipe

    if isinstance(request.recipe, ProbabilityForestRecipe):
        prior = request.recipe.leaves
        return (
            prior.family == "dirichlet"
            or (prior.family == "logistic-normal" and prior.scale > 0)
            or (prior.family == "one-hot" and sum(v > 0 for v in prior.parameters) > 1)
        )
    if request.sampling is not None:
        return True
    if request.construction is not None:
        if (
            json.loads(request.construction.controls_json).get("topology")
            == "diverse-network-observations"
        ):
            from r0.modules.generation.lib.diverse_observation_freshness import (
                diverse_construction_is_fresh,
            )

            return diverse_construction_is_fresh(
                request.construction, limits=request.causal_limits or CausalLimits()
            )
        if (
            json.loads(request.construction.controls_json).get("topology")
            == "shared-population-fit"
        ):
            from r0.modules.generation.lib.shared_fit_freshness import (
                shared_fit_construction_is_fresh,
            )

            return shared_fit_construction_is_fresh(
                request.construction, limits=request.causal_limits or CausalLimits()
            )
        if json.loads(request.construction.controls_json).get("topology") in (
            "tabicl-population-tree",
            "tabicl-fixed-mlp",
            "tabicl-fixed-scm",
            "tabicl-source",
            "tabicl-retried-source",
            "tabicl-i2-geometry",
        ):
            return True
        if json.loads(request.construction.controls_json).get("topology") == "categorical-source":
            from r0.modules.generation.lib.categorical_source import categorical_controls

            raw, _ = categorical_controls(request.construction)
            return raw["require_fresh"]
        if json.loads(request.construction.controls_json).get("topology") in (
            "population-fitted",
            "sampled-population-fitted",
        ):
            from r0.modules.generation.lib.population_freshness import (
                population_construction_is_fresh,
            )

            return population_construction_is_fresh(
                request.construction, limits=request.causal_limits or CausalLimits()
            )
        if json.loads(request.construction.controls_json).get("topology") == "class-frequency":
            from r0.modules.generation.lib.class_frequency_construction import frequency_source

            frequency_source(request.construction)
            return True
        # Other construction adapters can retain the same construction seed for
        # every episode. Do not infer independent mechanisms from unique task IDs.
        if json.loads(request.construction.controls_json).get("topology") == "per-task":
            from r0.modules.generation.lib.task_construction import task_construction_is_fresh

            return task_construction_is_fresh(
                request.construction, limits=request.causal_limits or CausalLimits()
            )
        return json.loads(request.construction.controls_json).get("topology") in (
            "tree-extension",
            "tree-ensemble",
            "actual-batch-graph",
            "actual-typed-batch-graph",
        )
    return False
