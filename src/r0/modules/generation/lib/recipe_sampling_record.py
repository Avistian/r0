"""Canonical sampled-recipe provenance shared by generation and archive matching."""

import json
from dataclasses import asdict
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from r0.modules.generation.lib.requests import RunRequest


def sampling_record(request: "RunRequest") -> dict[str, Any] | None:
    if request.sampling is None:
        return None
    return json.loads(json.dumps({**asdict(request.sampling), "task": asdict(request.recipe)}))
