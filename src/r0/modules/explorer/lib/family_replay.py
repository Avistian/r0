"""Replay a saved family's authenticated request under the caller's run limits."""

from dataclasses import asdict, replace
from typing import TYPE_CHECKING, Any

from r0.modules.explorer.lib.construction import caller_limits
from r0.modules.explorer.lib.saved import run_saved_document
from r0.modules.generation import dataset_family_from_record

if TYPE_CHECKING:
    from r0.modules.explorer.lib.session import ExplorerSession


def replay_family(session: "ExplorerSession", record: dict[str, Any], data: dict[str, Any]) -> None:
    family = dataset_family_from_record(record, limits=caller_limits(data))
    family = replace(
        family,
        max_seconds=data.get("max_seconds", 60),
        max_bytes=data.get("max_bytes", 256 * 1024**2),
    )
    session.task, session.archive, session.run = run_saved_document(
        session.output_dir, asdict(family)
    )
    session.pair, session.edit, session.intervention = None, None, None
