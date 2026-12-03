"""Read-only request-bound source rejection diagnostics."""

import json
from typing import Any

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.explorer.lib.identities import identity_numbers


def inspect_rejection_view(task: p.TrainingTask, data: dict[str, Any]) -> dict[str, Any]:
    if "quality_retry" not in json.loads(task.recipe_json):
        return {
            "status": "unavailable",
            "episode_id": task.episode_id,
            "reason": (
                "No source-quality retry receipt was retained. TabICL retry records and "
                "failed-run sidecars are separate diagnostics, not decoded by this "
                "panel."
            ),
        }
    document = data.get("request_json", "")
    if type(document) is not str or not document.strip():
        raise ValueError(
            "provide the original effective training request JSON to validate diagnostics"
        )
    if len(document.encode()) > 2 * 1024**2:
        raise ValueError("diagnostic request JSON exceeds 2 MiB bound")
    request = g.request_from_dict(json.loads(document))
    report = g.explain_requested_task(request, task, [0], column_start=data.get("column", 0))
    return identity_numbers({"status": "available", **report}, for_browser=True)
