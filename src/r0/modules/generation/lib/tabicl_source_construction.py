"""Dynamic source campaign controls; the fixed task field is a planning sentinel."""

import json
from dataclasses import asdict
from typing import Any

from r0.modules import priors as p
from r0.modules.generation.lib.construction import GraphConstruction
from r0.modules.priors.lib.tabicl_addressed_source_output import (
    tabicl_addressed_source_from_dict,
    tabicl_source_request_from_dict,
)

_VERSION = "tabicl-source-construction-r0-v1"


def source_planning_task() -> p.LinearRecipe:
    """Only satisfy the runner's fixed planning schema; never generate this shape."""
    return p.LinearRecipe(rows=16, context_rows=8, features=1, signal_features=1, active_features=1)


def source_controls(construction: GraphConstruction, limits: p.CausalLimits):
    raw = json.loads(construction.controls_json)
    if set(raw) != {"topology", "version", "task", "request"} or (
        raw["topology"] != "tabicl-source" or raw["version"] != _VERSION
    ):
        raise ValueError("dynamic TabICL construction requires complete known controls")
    request = tabicl_source_request_from_dict(raw["request"], limits=limits)
    if request.addressing.seed != construction.seed or json.dumps(
        raw["task"], sort_keys=True
    ) != json.dumps(asdict(source_planning_task()), sort_keys=True):
        raise ValueError("dynamic TabICL construction seed/planning task disagree")
    return request


def construct_tabicl_source(
    construction: GraphConstruction, limits: p.CausalLimits, *, seed: int, task_id: int
):
    request = source_controls(construction, limits)
    return p.sample_tabicl_addressed_source(request, task_id=task_id, episode_seed=seed)


def source_record_matches(record: dict[str, Any], request: Any, task_id: int) -> bool:
    limits = request.causal_limits or p.CausalLimits()
    expected = source_controls(request.construction, limits)
    try:
        recipe = tabicl_addressed_source_from_dict(record["recipe"], limits=limits)
        return (
            type(record["seed"]) is int
            and record["seed"] == request.seed
            and type(record["task_id"]) is int
            and record["task_id"] == task_id
            and recipe.request == expected
            and recipe.task_id == task_id
            and recipe.episode_seed == request.seed
        )
    except (ValueError, KeyError, TypeError, AttributeError):
        return False
