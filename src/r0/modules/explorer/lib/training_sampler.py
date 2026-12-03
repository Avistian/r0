"""Preview the same addressed generation request used by the online training stream."""

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from r0.modules.explorer.lib.identities import identity_numbers
from r0.modules.explorer.lib.saved import run_saved_document

if TYPE_CHECKING:
    from r0.modules.explorer.lib.session import ExplorerSession


def training_action(
    session: "ExplorerSession", action: str, data: dict[str, Any]
) -> dict[str, Any] | None:
    if action == "training_defaults":
        return {
            "request": json.loads(
                (Path(__file__).parent / "web/training_request.json").read_text()
            ),
            "source": "configs/generation/tabicl-source-mix-cpu.json",
        }
    if action != "generate_training":
        return None
    document = json.loads(data["request_json"])
    if not isinstance(document, dict):
        raise ValueError("training request must be a JSON object")
    document = cast(dict[str, Any], document)
    controls = identity_numbers(data, for_browser=False)
    # Keep the source law intact; only select a single global task address and
    # apply the explorer's explicit execution limits. No retry/filter is added.
    document.update(
        seed=controls["seed"],
        start=controls["task_id"],
        count=1,
        group_size=1,
        device=data.get("device", "cpu"),
        max_seconds=data.get("max_seconds", 60),
        max_bytes=data.get("max_bytes", 256 * 1024**2),
    )
    session.task, session.archive, session.run = run_saved_document(session.output_dir, document)
    session.pair, session.edit, session.intervention = None, None, None
    return {
        **session.request("view", {}),
        "training_request_json": json.dumps(document, sort_keys=True),
    }
