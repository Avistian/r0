"""Fresh retried source campaigns and saved-request matching without refitting."""

import json
from dataclasses import asdict
from typing import Any

from r0.modules import priors as p
from r0.modules.generation.lib.construction import GraphConstruction
from r0.modules.generation.lib.tabicl_source_construction import source_planning_task
from r0.modules.priors.lib.tabicl_retry_decoding import (
    tabicl_retried_source_from_dict,
    tabicl_retry_request_from_dict,
)


def retry_controls(construction: GraphConstruction, limits: p.CausalLimits):
    raw = json.loads(construction.controls_json)
    if set(raw) != {"topology", "version", "task", "request"} or (
        raw["topology"] != "tabicl-retried-source"
        or raw["version"] != "tabicl-retry-construction-r0-v1"
    ):
        raise ValueError("retried TabICL construction requires complete known controls")
    request = tabicl_retry_request_from_dict(raw["request"], limits=limits)
    if request.source.addressing.seed != construction.seed or json.dumps(
        raw["task"], sort_keys=True
    ) != json.dumps(asdict(source_planning_task()), sort_keys=True):
        raise ValueError("retried TabICL construction seed/planning task disagree")
    return request


def construct_tabicl_retry(
    construction: GraphConstruction, limits: p.CausalLimits, *, seed: int, task_id: int
):
    request = retry_controls(construction, limits)
    return p.sample_tabicl_retried_source(request, task_id=task_id, episode_seed=seed)


def retry_record_matches(record: dict[str, Any], request: Any, task_id: int) -> bool:
    limits = request.causal_limits or p.CausalLimits()
    expected = retry_controls(request.construction, limits)
    try:
        recipe = tabicl_retried_source_from_dict(record["recipe"], limits=limits)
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
