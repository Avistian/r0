"""Headless per-task shared fitting; matching reconstructs tables, never estimators."""

from typing import Any, cast

from r0.modules import priors as p
from r0.modules.priors.lib.construction_identity import construction_identity
from r0.modules.priors.lib.shared_fit_backend import SharedFitPlan


def _parts(controls: dict[str, Any], *, derived_seed: int, limits: p.CausalLimits):
    if set(controls) != {"topology", "skeleton", "fits", "population", "resampling"}:
        raise ValueError("shared fitting requires skeleton, fits, population and row policy")
    source = p.recipe_from_dict(controls["skeleton"], limits=limits)
    if type(source) is not p.FunctionalCausalRecipe:
        raise ValueError("shared fitting source must be an authored functional skeleton")
    entries = controls["fits"]
    if type(entries) is not list or not 2 <= len(cast(list[Any], entries)) <= 128:
        raise ValueError("shared fitting requires a bounded sibling selection")
    plans: list[tuple[int, SharedFitPlan]] = []
    for entry in cast(list[Any], entries):
        if type(entry) is not dict or set(cast(dict[str, Any], entry)) != {"node", "plan"}:
            raise ValueError("shared fitting entries require node and plan")
        entry = cast(dict[str, Any], entry)
        plans.append((entry["node"], p.shared_fit_plan_from_dict(entry["plan"])))
    raw = controls["population"]
    if type(raw) is not dict:
        raise ValueError("shared fitting population must be an explicit object")
    raw = cast(dict[str, Any], raw)
    if raw.get("kind") == "sampled":
        if set(raw) != {"kind", "plan", "mixed", "provenance"}:
            raise ValueError("sampled population requires plan, laws and provenance")
        pool = p.sample_shared_fit_population(
            p.PopulationTreePlan(**raw["plan"]),
            p.mixed_population_from_dict(raw["mixed"]),
            seed=derived_seed,
            parent_identity=p.shared_fit_parent_identity(source, plans[0][0]),
            provenance=raw["provenance"],
            limits=limits,
        )
    elif raw.get("kind") == "authored":
        if set(raw) != {"kind", "record"}:
            raise ValueError("authored shared population requires its complete retained record")
        pool = p.shared_fit_population_from_dict(raw["record"], limits=limits)
        if pool.seed is not None:
            raise ValueError("authored population cannot alias a sampled population")
    else:
        raise ValueError("shared fitting requires authored or sampled population")
    policy = controls["resampling"]
    if type(policy) is not dict:
        raise ValueError("shared resampling requires explicit controls")
    policy = cast(dict[str, Any], policy)
    prior = None
    if policy.get("kind") == "fixed":
        if set(policy) != {"kind", "mode", "rows"}:
            raise ValueError("fixed row policy requires mode and rows")
        resampling = p.SharedFitResampling(policy["mode"], policy["rows"], derived_seed)
    elif policy.get("kind") == "sampled":
        if set(policy) != {"kind", "choices", "probabilities"}:
            raise ValueError("sampled row policy requires joint choices and probabilities")
        prior = p.SharedFitResamplingPrior(
            tuple(tuple(c) for c in policy["choices"]), tuple(policy["probabilities"])
        )
        resampling = prior.sample(derived_seed)
    else:
        raise ValueError("shared fitting requires fixed or sampled outer row policy")
    # Chosen row counts are retained in each realized backend plan. Explicit authored
    # plan counts must agree; callers can omit rows to permit the sampled portfolio.
    from dataclasses import replace

    realized: list[tuple[int, SharedFitPlan]] = []
    for (index, plan), entry in zip(plans, cast(list[Any], entries), strict=True):
        if "rows" in entry["plan"] and plan.rows != resampling.rows:
            raise ValueError("explicit fit rows differ from selected outer row policy")
        realized.append((index, replace(plan, rows=resampling.rows)))
    return source, pool, tuple(realized), resampling, prior


def construct_shared_fit(
    controls: dict[str, Any],
    *,
    construction_seed: int,
    seed: int,
    task_id: int,
    limits: p.CausalLimits,
) -> p.SharedPopulationGraph:
    identity = construction_identity(
        controls, construction_seed=construction_seed, episode_seed=seed, task_id=task_id
    )
    derived = identity["derived_seed"]
    source, pool, plans, resampling, prior = _parts(controls, derived_seed=derived, limits=limits)
    return p.fit_shared_population_graph(
        source, pool, plans, resampling=resampling, seed=derived, resampling_prior=prior
    )


def shared_fit_construction_matches(
    record: dict[str, Any],
    controls: dict[str, Any],
    *,
    construction_seed: int,
    seed: int,
    task_id: int,
    limits: p.CausalLimits,
) -> bool:
    """Match explicit controls and derived streams without backend construction."""
    try:
        graph = p.shared_population_graph_from_dict(record["recipe"], limits=limits)
        derived = construction_identity(
            controls, construction_seed=construction_seed, episode_seed=seed, task_id=task_id
        )["derived_seed"]
        source, pool, plans, resampling, prior = _parts(
            controls, derived_seed=derived, limits=limits
        )
        return (
            graph.seed == derived
            and graph.source == source
            and graph.population == pool
            and graph.resampling == resampling
            and graph.resampling_prior == prior
            and tuple((f.node, f.plan) for f in graph.fits) == plans
        )
    except (ValueError, TypeError, KeyError):
        return False
