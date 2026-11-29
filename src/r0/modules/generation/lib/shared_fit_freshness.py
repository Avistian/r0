"""Conservative shared-population freshness, without drawing tables or fitting."""

import json
from typing import Any, cast

from r0.modules import priors as p
from r0.modules.generation.lib.construction import GraphConstruction
from r0.modules.priors.lib.shared_fit_backend import plan_contract


def shared_fit_construction_is_fresh(
    construction: GraphConstruction, *, limits: p.CausalLimits
) -> bool:
    raw = json.loads(construction.controls_json)
    if set(raw) != {"topology", "skeleton", "fits", "population", "resampling"}:
        raise ValueError("shared freshness requires complete construction controls")
    source = p.recipe_from_dict(raw["skeleton"], limits=limits)
    if type(source) is not p.FunctionalCausalRecipe:
        raise ValueError("shared freshness requires its functional skeleton")
    population = raw["population"]
    if type(population) is not dict:
        raise ValueError("shared freshness requires explicit population controls")
    population = cast(dict[str, Any], population)
    # Authored tables and frozen graph envelopes are deliberately not automatically
    # qualified by differing backend seeds or random outer row indices alone.
    if population.get("kind") == "authored":
        return False
    if population.get("kind") != "sampled" or set(population) != {
        "kind",
        "plan",
        "mixed",
        "provenance",
    }:
        raise ValueError("shared freshness requires sampled population laws")
    pool = p.PopulationTreePlan(**population["plan"])
    pool.admit(limits)
    mixed = p.mixed_population_from_dict(population["mixed"])
    variable = (
        pool.task == "regression"
        or mixed.target_cardinality == "declared"
        or (mixed.geometric_probability < 1 and mixed.maximum_cardinality > 1)
    )
    reachable = {i for i, _ in (*source.observed, *source.target)}
    pending = list(reachable)
    while pending:
        for parent in source.nodes[pending.pop()].parents:
            if parent not in reachable:
                reachable.add(parent)
                pending.append(parent)
    entries = raw["fits"]
    if type(entries) is not list or not 2 <= len(cast(list[Any], entries)) <= 128:
        raise ValueError("shared freshness requires bounded sibling selections")
    selected: list[int] = []
    parents: tuple[int, ...] | None = None
    for entry in cast(list[Any], entries):
        if type(entry) is not dict or set(cast(dict[str, Any], entry)) != {"node", "plan"}:
            raise ValueError("shared freshness requires explicit node and plan")
        entry = cast(dict[str, Any], entry)
        node = entry["node"]
        if type(node) is not int or not 0 < node < len(source.nodes) or node in selected:
            raise ValueError("shared freshness requires unique valid nodes")
        selected.append(node)
        equation = source.nodes[node]
        parents = equation.parents if parents is None else parents
        plan = p.shared_fit_plan_from_dict(entry["plan"])
        if (
            not parents
            or equation.parents != parents
            or equation.pipeline is not None
            or (plan.input_width, plan.output_width)
            != (equation.function.input_width, equation.function.output_width)
            or plan_contract(plan) != (pool.input_width, pool.output_width, pool.task, pool.classes)
        ):
            raise ValueError("shared freshness requires compatible parent and target geometry")
    if any(parent in selected for parent in parents or ()):
        raise ValueError("shared fit nodes must be siblings")
    return variable and any(index in reachable for index in selected)
