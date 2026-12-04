"""Resolve categorical failed-source identity without drawing another mechanism."""

import json
from typing import Any

from r0.modules.generation.lib.requests import RunRequest


def failure_source(request: RunRequest, task_id: int) -> tuple[RunRequest, dict[str, Any] | None]:
    from r0.modules.generation.lib.categorical_source import select_categorical_request

    if request.construction is not None and (
        json.loads(request.construction.controls_json).get("topology") == "categorical-source"
    ):
        return select_categorical_request(request, task_id)
    return request, None


def reserves_i2_evidence(request: RunRequest) -> bool:
    from r0.modules.generation.lib.categorical_source import categorical_controls, component_request

    if request.construction is None:
        return False
    topology = json.loads(request.construction.controls_json).get("topology")
    if topology == "tabicl-i2-geometry":
        return True
    if topology != "categorical-source":
        return False
    controls, _ = categorical_controls(request.construction)
    return any(
        entry["weight"] > 0
        and reserves_i2_evidence(
            component_request(request, entry["request"], task_id=request.start)
        )
        for entry in controls["components"]
    )
