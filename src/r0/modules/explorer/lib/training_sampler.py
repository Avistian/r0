"""Preview the same addressed generation request used by the online training stream."""

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from r0.modules.explorer.lib.identities import identity_numbers
from r0.modules.explorer.lib.saved import run_saved_document

if TYPE_CHECKING:
    from r0.modules.explorer.lib.session import ExplorerSession


def _browser_receipt(value: Any) -> Any:
    if type(value) is int and abs(value) > 2**53 - 1:
        return str(value)
    if isinstance(value, dict):
        return {key: _browser_receipt(item) for key, item in cast(dict[str, Any], value).items()}
    if isinstance(value, list):
        return [_browser_receipt(item) for item in cast(list[Any], value)]
    return value


def training_action(
    session: "ExplorerSession", action: str, data: dict[str, Any]
) -> dict[str, Any] | None:
    if action == "family_catalog":
        from r0.modules.generation import dataset_family_components

        return {"components": dataset_family_components()}
    if action == "family_request":
        from dataclasses import asdict

        from r0.modules import generation as g
        from r0.modules import priors as p
        from r0.modules.explorer.lib.construction import caller_limits

        task_type = data["task_type"]
        classes = (
            0 if task_type == "regression" else 2 if task_type == "binary" else data["classes"]
        )
        shape = p.TabICLShapeOptions(**data["shape"])
        family = g.dataset_family_request(
            task=p.LinearRecipe(
                task_type=task_type,
                classes=classes,
                noise_ratio=data.get("difficulty", 0) if task_type == "regression" else 0,
                separation=data.get("difficulty", 1) if task_type != "regression" else 1,
            ),
            shape=shape,
            mechanism=data["mechanism"],
            seed=0,
            count=1,
            causal_limits=caller_limits(data),
        )
        return {"request_json": json.dumps(asdict(family), sort_keys=True)}
    if action == "request_presets":
        from r0.modules.explorer.lib.request_presets import request_presets

        return {"presets": request_presets()}
    if action == "training_defaults":
        return {
            "request": json.loads(
                (Path(__file__).parent / "web/training_request.json").read_text()
            ),
            "source": "configs/generation/tabicl-source-mix-cpu.json",
            "request_json": (Path(__file__).parent / "web/training_request.json").read_text(),
        }
    if action != "generate_training":
        return None
    document = json.loads(data["request_json"])
    if not isinstance(document, dict):
        raise ValueError("training request must be a JSON object")
    document = cast(dict[str, Any], document)
    controls = identity_numbers(data, for_browser=False)
    coverage = None
    if document.get("version") == "coverage-plan-v1":
        from r0.modules.explorer.lib.coverage_preview import preview_coverage_request

        document, coverage = preview_coverage_request(
            document,
            position=controls["task_id"],
            seed=controls["seed"],
            device=data.get("device", "cpu"),
            max_seconds=data.get("max_seconds", 60),
            max_bytes=data.get("max_bytes", 256 * 1024**2),
        )
    else:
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
    previous = (
        session.task,
        session.archive,
        session.run,
        session.pair,
        session.edit,
        session.intervention,
    )
    session.task, session.archive, session.run = run_saved_document(session.output_dir, document)
    session.pair, session.edit, session.intervention = None, None, None
    try:
        view = session.request("view", {})
    except Exception:
        (
            session.task,
            session.archive,
            session.run,
            session.pair,
            session.edit,
            session.intervention,
        ) = previous
        raise
    return {
        **view,
        "training_request_json": json.dumps(document, sort_keys=True),
        "coverage_preview": _browser_receipt(coverage),
        "sampling_receipt_json": json.dumps(
            {"source_request_json": data["request_json"], "selection": coverage}, sort_keys=True
        ),
    }
