"""Per-task network column-diversity construction, separate from legacy random selection."""

import json
from dataclasses import asdict
from typing import Any

from r0.modules import priors as p
from r0.modules.priors.lib.construction_identity import construction_identity


def construct_diverse_network(
    controls: dict[str, Any],
    *,
    construction_seed: int,
    seed: int,
    task_id: int,
    limits: p.CausalLimits,
) -> p.DiverseObservationRecipe:
    from r0.modules.generation.lib.construction import construct_graph

    if set(controls) != {"topology", "source", "task", "selector"}:
        raise ValueError("diverse network construction requires source, task and selector")
    derived = construction_identity(
        controls, construction_seed=construction_seed, episode_seed=seed, task_id=task_id
    )["derived_seed"]
    source = construct_graph(controls["source"], seed=derived, limits=limits)
    if not isinstance(source, (p.NetworkRecipe, p.NetworkInnovationRecipe)):
        raise ValueError("diverse network selection requires a continuous standalone source")
    task = p.recipe_from_dict(controls["task"], limits=limits)
    if type(task) is not p.LinearRecipe:
        raise ValueError("diverse selection requires linear task adapter controls")
    request = p.NetworkObservationRequest(
        source,
        task.features,
        outputs=task.classes if task.task_type == "multiclass" else 1,
        profile="r0-propagated-block-v1",
        selection="unrestricted",
        target="internal",
        feature_order="preserved",
    )
    selector: dict[str, Any] = controls["selector"]
    if type(selector) is not dict:
        raise ValueError("selector controls must be an explicit object")
    plan_type = (
        p.CommunitySelectionPlan
        if selector.get("version") == "community-selector-r0-v1"
        else p.EntropySelectionPlan
        if selector.get("version") == "knn-entropy-selector-r0-v1"
        else p.DiversitySelectionPlan
    )
    return p.select_diverse_network_observations(request, task, plan_type(**selector), seed=derived)


def diverse_network_matches(
    record: dict[str, Any],
    controls: dict[str, Any],
    *,
    construction_seed: int,
    seed: int,
    task_id: int,
    limits: p.CausalLimits,
) -> bool:
    try:
        saved = p.diverse_observation_from_dict(record["recipe"], limits=limits)
        expected = construct_diverse_network(
            controls, construction_seed=construction_seed, seed=seed, task_id=task_id, limits=limits
        )
        return json.dumps(asdict(saved), sort_keys=True) == json.dumps(
            asdict(expected), sort_keys=True
        )
    except (TypeError, ValueError, KeyError):
        return False
