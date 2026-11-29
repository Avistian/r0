"""Admit episode-owned population fits without constructing a backend."""

import json
from typing import Any, cast

from r0.modules import priors as p
from r0.modules.generation.lib.construction import GraphConstruction


def population_construction_is_fresh(
    construction: GraphConstruction, *, limits: p.CausalLimits
) -> bool:
    source = json.loads(construction.controls_json)
    if set(source) != {"topology", "skeleton", "fits", "population", "mixed"}:
        raise ValueError("population freshness requires explicit skeleton, fits and lifecycle")
    mode = source["population"]
    if mode not in ("support-only", "batch-refit-reference", "mixed-independent"):
        raise ValueError("invalid population fitting lifecycle")
    sampled = source["topology"] == "sampled-population-fitted"
    if not sampled and source["topology"] != "population-fitted":
        raise ValueError("population freshness requires an episode-owned constructor")
    recipe = p.recipe_from_dict(source["skeleton"], limits=limits)
    if type(recipe) is not p.FunctionalCausalRecipe:
        raise ValueError("population fitting requires an authored functional skeleton")
    mixed = None if source["mixed"] is None else p.mixed_population_from_dict(source["mixed"])
    if (mixed is not None) != (mode == "mixed-independent"):
        raise ValueError("population fitting lifecycle and mixed law differ")
    entries = source["fits"]
    if type(entries) is not list or not 1 <= len(cast(list[Any], entries)) <= limits.nodes:
        raise ValueError("population freshness requires bounded fitting selections")
    reachable = {i for i, _ in (*recipe.observed, *recipe.target)}
    pending = list(reachable)
    while pending:
        for parent in recipe.nodes[pending.pop()].parents:
            if parent not in reachable:
                reachable.add(parent)
                pending.append(parent)
    seen: set[int] = set()
    fresh = False
    for entry in cast(list[Any], entries):
        field = "prior" if sampled else "plan"
        if type(entry) is not dict or set(cast(dict[str, Any], entry)) != {"node", field}:
            raise ValueError("population selection requires node and plan or prior")
        entry = cast(dict[str, Any], entry)
        node = entry["node"]
        if type(node) is not int or not 0 < node < len(recipe.nodes) or node in seen:
            raise ValueError("population selection requires unique valid node indices")
        seen.add(node)
        if type(entry[field]) is not dict:
            raise ValueError("population plan or prior must be an object")
        raw = dict(cast(dict[str, Any], entry[field]))
        if sampled:
            if raw.get("population", mode) != mode or type(raw.get("base")) is not dict:
                raise ValueError("population prior requires matching lifecycle and base plan")
            raw["population"] = mode
        base = dict(raw["base"]) if sampled else raw
        if mode != "mixed-independent":
            rows = recipe.task.context_rows if mode == "support-only" else recipe.task.rows
            if "rows" in base and base["rows"] != rows:
                raise ValueError("population plan rows differ from actual episode rows")
            base["rows"] = rows
        if sampled:
            raw["base"] = base
            plans = p.population_parameter_prior_from_dict(raw, limits=limits).options()
        else:
            plans = (p.population_plan_from_dict(base),)
        for plan in plans:
            plan.admit(limits)
            equation = recipe.nodes[node]
            if (
                not equation.parents
                or equation.pipeline is not None
                or (plan.input_width, plan.output_width)
                != (equation.function.input_width, equation.function.output_width)
            ):
                raise ValueError("population fit geometry or frozen pipeline differs")
            # Independent fitting streams alone are insufficient when the declared
            # classifier law can only emit class zero, even on accepted proposals.
            variable_targets = (
                plan.task == "regression"
                or mixed is None
                or mixed.target_cardinality == "declared"
                or (mixed.geometric_probability < 1 and mixed.maximum_cardinality > 1)
            )
            fresh |= node in reachable and variable_targets
    return fresh
