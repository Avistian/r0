"""Read-only dual-target inspection and paired export transport."""

import base64
from typing import Any

from r0.modules.explorer.lib.construction import caller_limits
from r0.modules.explorer.lib.dual_target_view import (
    export_dual_target_pair,
    inspect_dual_target_view,
)
from r0.modules.priors import TrainingTask


def dual_target_action(
    task: TrainingTask, action: str, data: dict[str, Any]
) -> dict[str, Any] | None:
    if action not in ("dual_target_view", "dual_target_export"):
        return None
    if data.get("expected_episode_id", task.episode_id) != task.episode_id:
        raise ValueError("active dataset changed; refresh the displayed dataset")
    controls: dict[str, Any] = {"boundaries": data.get("boundaries"), "limits": caller_limits(data)}
    if action == "dual_target_view":
        return {action: inspect_dual_target_view(task, data.get("indices", [0]), **controls)}
    bundle = export_dual_target_pair(
        task, max_bytes=data.get("max_bytes", 32 * 1024**2), **controls
    )
    return {
        "filename": "dual-target-pair.zip",
        "mime": "application/zip",
        "data": base64.b64encode(bundle).decode("ascii"),
    }
