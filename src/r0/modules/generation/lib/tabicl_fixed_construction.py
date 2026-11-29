"""Fresh addressed MLP requests in the guarded CLI/archive runner."""

import json
from dataclasses import asdict
from typing import Any

from r0.modules import priors as p
from r0.modules.generation.lib.construction import GraphConstruction
from r0.modules.priors.lib.tabicl_fixed_output import (
    tabicl_addressed_mlp_from_dict,
    tabicl_fixed_request_from_dict,
)

_VERSION = "tabicl-fixed-mlp-construction-r0-v1"


def fixed_mlp_controls(construction: GraphConstruction, limits: p.CausalLimits):
    raw = json.loads(construction.controls_json)
    if set(raw) != {"topology", "version", "task", "request"} or (
        raw["topology"] != "tabicl-fixed-mlp" or raw["version"] != _VERSION
    ):
        raise ValueError("fixed MLP construction requires complete known controls")
    request = tabicl_fixed_request_from_dict(raw["request"], limits=limits)
    if request.addressing.seed != construction.seed or json.dumps(
        raw["task"], sort_keys=True
    ) != json.dumps(asdict(request.task), sort_keys=True):
        raise ValueError("fixed MLP construction seed/task controls disagree")
    return request


def construct_fixed_mlp(
    construction: GraphConstruction, limits: p.CausalLimits, *, seed: int, task_id: int
):
    request = fixed_mlp_controls(construction, limits)
    return p.sample_tabicl_addressed_mlp(request, task_id=task_id, episode_seed=seed)


def fixed_mlp_record_matches(record: dict[str, Any], request: Any, task_id: int) -> bool:
    limits = request.causal_limits or p.CausalLimits()
    expected = fixed_mlp_controls(request.construction, limits)
    try:
        recipe = tabicl_addressed_mlp_from_dict(record["recipe"], limits=limits)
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
