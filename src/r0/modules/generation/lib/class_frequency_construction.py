"""Fresh source construction followed by explicit class-frequency adaptation."""

import json
from dataclasses import asdict, replace
from typing import Any, cast

from r0.modules import priors as p
from r0.modules.generation.lib.construction import GraphConstruction
from r0.modules.priors.lib.function_metadata import admit_function_metadata

_VERSION = "class-frequency-construction-v1"
_FRESH = {
    "per-task",
    "actual-batch-graph",
    "actual-typed-batch-graph",
    "tree-extension",
    "tree-ensemble",
}


def frequency_source(
    construction: GraphConstruction,
) -> tuple[GraphConstruction, p.ClassFrequencyPrior, str]:
    controls = json.loads(construction.controls_json)
    if (
        set(controls) != {"topology", "source", "prior", "population", "version"}
        or controls["topology"] != "class-frequency"
        or controls["version"] != _VERSION
        or type(controls["source"]) is not dict
        or controls["population"] not in ("support", "population")
    ):
        raise ValueError("frequency construction requires complete source, prior and fit policy")
    source = cast(dict[str, Any], controls["source"])
    if type(source.get("topology")) is not str or source["topology"] not in _FRESH:
        raise ValueError("frequency source must be qualified for fresh per-task construction")
    base = GraphConstruction(json.dumps(source), construction.seed)
    if source.get("topology") == "per-task":
        from r0.modules.generation.lib.task_construction import task_construction_source

        task_construction_source(base)
    prior = controls["prior"]
    if type(prior) is not dict:
        raise ValueError("frequency construction requires a complete Dirichlet prior")
    prior = cast(dict[str, Any], prior)
    if set(prior) != {"concentration", "version"}:
        raise ValueError("frequency construction requires a complete Dirichlet prior")
    if (
        prior["version"] == "dirichlet-support-rank-prior-r0-v1"
        and controls["population"] != "support"
    ):
        raise ValueError("rank class conversion requires support-only fitting")
    return (
        base,
        p.class_frequency_prior_from_dict(prior),
        controls["population"],
    )


def frequency_task_record(construction: GraphConstruction) -> dict[str, Any]:
    source, prior, _ = frequency_source(construction)
    task = p.recipe_from_dict(source.task_record())
    if not isinstance(task, p.LinearRecipe) or task.task_type != "regression":
        raise ValueError("frequency source construction must declare regression targets")
    count = len(prior.concentration)
    return asdict(
        replace(
            task,
            task_type="binary" if count == 2 else "multiclass",
            classes=count,
            noise_ratio=0.0,
            separation=1.0,
            class_offsets=(),
        )
    )


def class_frequency_construction(
    source: GraphConstruction, prior: p.ClassFrequencyPrior, *, population: str = "support"
) -> GraphConstruction:
    if type(source) is not GraphConstruction or type(prior) not in (
        p.ClassFrequencyPrior,
        p.SupportRankClassPrior,
    ):
        raise ValueError("frequency construction requires an explicit graph source and prior")
    result = GraphConstruction(
        json.dumps(
            {
                "topology": "class-frequency",
                "source": json.loads(source.controls_json),
                "prior": asdict(prior),
                "population": population,
                "version": _VERSION,
            }
        ),
        source.seed,
    )
    frequency_task_record(result)
    return result


def construct_class_frequency(
    construction: GraphConstruction, limits: p.CausalLimits, *, episode_seed: int, task_id: int
) -> p.ClassFrequencyRecipe:
    controls = json.loads(construction.controls_json)
    admit_function_metadata(controls, limits)
    source, prior, population = frequency_source(construction)
    # Validate declared target type before sampling the source graph.
    frequency_task_record(construction)
    base = source.build(limits, episode_seed=episode_seed, task_id=task_id)
    return p.ClassFrequencyRecipe(base, prior, population=population, limits=limits)
