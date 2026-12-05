"""Explicit per-task construction streams for qualified sampled graph/network paths."""

import json
from typing import Any, cast

from r0.modules import priors as p
from r0.modules.generation.lib.construction import GraphConstruction
from r0.modules.priors.lib.construction_identity import VERSION, construction_identity

_VERSION = VERSION
_QUALIFIED = frozenset(
    {
        "explicit",
        "cauchy",
        "geometry",
        "attachment-geometry",
        "motif-geometry",
        "chain-skip-geometry",
        "network",
        "network-hyperprior",
        "network-observations",
        "source-root-network",
        "prototype-root-network",
        "network-innovations",
        "gamma-converted",
        "edge-innovations",
        "sampled-fitted",
        "sampled-converted",
    }
)


def task_construction_source(construction: GraphConstruction) -> dict[str, Any]:
    data = json.loads(construction.controls_json)
    if set(data) != {"topology", "source", "version"} or (
        data["topology"] != "per-task"
        or data["version"] != _VERSION
        or type(data["source"]) is not dict
    ):
        raise ValueError("per-task construction requires its version and source controls")
    source = cast(dict[str, Any], data["source"])
    if type(source.get("topology")) is not str or source["topology"] not in _QUALIFIED:
        raise ValueError("source construction is not qualified for per-task resampling")
    if source["topology"] in (
        "network-observations",
        "source-root-network",
        "prototype-root-network",
        "network-innovations",
    ):
        nested: Any = source.get("source")
        while type(nested) is dict and cast(dict[str, Any], nested).get("topology") in (
            "source-root-network",
            "network-innovations",
            "prototype-root-network",
        ):
            nested = cast(dict[str, Any], nested).get("source")
        if type(cast(Any, nested)) is not dict or cast(dict[str, Any], nested).get(
            "topology"
        ) not in (
            "network",
            "network-hyperprior",
            "network-latent-hyperprior",
        ):
            raise ValueError("per-task observations require a sampled network source")
    return source


def per_task_construction(source: GraphConstruction) -> GraphConstruction:
    """Opt into new mechanism draws while retaining fixed-mode defaults elsewhere."""
    if type(source) is not GraphConstruction:
        raise ValueError("per-task sampling requires a graph construction")
    result = GraphConstruction(
        json.dumps(
            {
                "topology": "per-task",
                "version": _VERSION,
                "source": json.loads(source.controls_json),
            },
            sort_keys=True,
            allow_nan=False,
        ),
        source.seed,
    )
    task_construction_source(result)
    return result


def resolve_task_construction(
    construction: GraphConstruction, *, episode_seed: int, task_id: int
) -> tuple[GraphConstruction, dict[str, Any]]:
    source = task_construction_source(construction)
    receipt = construction_identity(
        source, construction_seed=construction.seed, episode_seed=episode_seed, task_id=task_id
    )
    document = json.dumps(source, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return GraphConstruction(document, receipt["derived_seed"]), receipt


def task_construction_is_fresh(construction: GraphConstruction, *, limits: p.CausalLimits) -> bool:
    """Require a potential stochastic fit or edge effect on a readout path.

    Other qualified constructors keep their existing contracts. This necessary
    structural/law check is not a general proof of output diversity or identifiability.
    """
    source = task_construction_source(construction)
    if source["topology"] == "sampled-fitted":
        if set(source) != {"topology", "skeleton", "fits"}:
            raise ValueError("sampled fit construction requires skeleton and priors")
        recipe = p.recipe_from_dict(source["skeleton"], limits=limits)
        if not isinstance(recipe, p.FunctionalCausalRecipe):
            raise ValueError("sampled fitting requires a functional skeleton")
        reachable = {i for i, _ in (*recipe.observed, *recipe.target)}
        pending = list(reachable)
        while pending:
            for parent in recipe.nodes[pending.pop()].parents:
                if parent not in reachable:
                    reachable.add(parent)
                    pending.append(parent)
        return any(entry["node"] in reachable for entry in source["fits"])
    if source["topology"] != "edge-innovations":
        return True
    if set(source) != {"topology", "source", "prior"}:
        raise ValueError("edge construction requires source and prior")
    try:
        prior = p.EdgeInnovationPrior(**source["prior"])
    except TypeError as error:
        raise ValueError("edge construction requires a valid scale prior") from error
    recipe = p.recipe_from_dict(source["source"], limits=limits)
    if isinstance(recipe, p.FunctionalCausalRecipe):
        nodes = recipe.nodes
        readouts = {i for i, _ in (*recipe.observed, *recipe.target)}
    elif isinstance(recipe, p.ConvertedCausalRecipe):
        nodes = tuple(node.equation for node in recipe.nodes)
        readouts = {readout.node for readout in (*recipe.observed, recipe.target)}
    else:
        raise ValueError("edge construction requires an authored functional or converted source")
    # Every parent edge into a readout receives this prior. If all readouts are
    # roots, random scales elsewhere cannot alter the observed source task.
    return (
        prior.law != "constant"
        and prior.low < prior.high
        and any(nodes[i].parents for i in readouts)
    )
