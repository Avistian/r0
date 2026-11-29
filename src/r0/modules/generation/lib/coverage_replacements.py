"""Terminal snapshot sealing and explicit same-stratum replacement proposals."""

import fcntl
import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path
from typing import Any

from r0.modules.generation.lib.coverage import CoveragePlan
from r0.modules.generation.lib.coverage_report import inspect_coverage
from r0.modules.generation.lib.groups import write_record
from r0.modules.generation.lib.manifest_identity import same_manifest_document

_SEAL = "coverage-seal.json"
_PARENT = "replacement-parent"


def _walk_error(error: OSError) -> None:
    raise error


def _content_digest(out: Path) -> str:
    """Stream a canonical tree digest without materializing per-task manifests."""
    if out.is_symlink():
        raise ValueError("coverage seal cannot follow symbolic links")
    digest = hashlib.sha256()
    for root, directories, files in os.walk(out, onerror=_walk_error):
        directories.sort()
        for name in (*directories, *files):
            if (Path(root) / name).is_symlink():
                raise ValueError("coverage seal cannot follow symbolic links")
        for name in sorted(files):
            path = Path(root) / name
            if name in (".coverage.lock", ".writer.lock") or path == out / _SEAL:
                continue
            if not path.is_file():
                raise ValueError("coverage seal requires regular files")
            relative = path.relative_to(out).as_posix().encode()
            digest.update(len(relative).to_bytes(8, "big"))
            digest.update(relative)
            file_digest = hashlib.sha256()
            with path.open("rb") as source:
                while chunk := source.read(1024 * 1024):
                    file_digest.update(chunk)
            digest.update(file_digest.digest())
    return digest.hexdigest()


def _snapshot(plan: CoveragePlan, out: Path) -> dict[str, Any]:
    if not (out / "coverage-plan.json").is_file():
        raise ValueError("coverage sealing requires a persisted plan")
    report = inspect_coverage(plan, out)
    totals = report["totals"]
    if any(totals[key] for key in ("pending", "admitted_without_outcome", "incomplete_archives")):
        raise ValueError(
            "coverage sealing requires all proposals to have durable terminal outcomes"
        )
    return {
        "version": "coverage-terminal-seal-v1",
        "plan_id": plan.identity,
        "tree_sha256": _content_digest(out),
        "report": report,
    }


def seal_coverage(plan: CoveragePlan, out: Path) -> dict[str, Any]:
    """Seal a terminal campaign against further runner writes, retaining failures.

    This is a local-filesystem coordinator, not an object-store lock. All writers
    must use run_coverage_shard. The seal is terminal; replacements use a new
    directory. Integrity/request binding is checked, not scientific task quality.
    """
    if type(plan) is not CoveragePlan or not out.is_dir() or out.is_symlink():
        raise ValueError("coverage sealing requires a plan and existing real output directory")
    with (out / ".coverage.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("cannot seal coverage while a campaign writer is active") from error
        payload = _snapshot(plan, out)
        path = out / _SEAL
        if path.exists():
            if path.stat().st_size > 16 * 1024**2 or not same_manifest_document(
                path.read_text(), json.dumps(payload)
            ):
                raise ValueError("sealed coverage contents changed")
        else:
            write_record(path, payload)
        return payload


def replacement_coverage(
    plan: CoveragePlan,
    out: Path,
    *,
    max_proposals: int,
    shard_size: int | None = None,
) -> CoveragePlan | None:
    """Plan one fresh proposal per missing committed task in a sealed campaign.

    Never executes, retries a rejected ID, transfers quota or changes a source.
    Repeated calls are deterministic. Keep every round and its parent plan; a
    replacement round may itself need replacements. max_proposals is a hard
    planning gate, not a permit for unbounded rejection sampling.
    """
    if type(max_proposals) is not int or not 1 <= max_proposals <= 100_000_000:
        raise ValueError("replacement max_proposals must be an integer in 1..100M")
    if type(plan) is not CoveragePlan or not plan.require_fresh:
        raise ValueError("replacements require an independent-source coverage plan")
    if not (out / _SEAL).is_file():
        raise ValueError("replacement planning requires a sealed coverage output")
    snapshot = seal_coverage(plan, out)
    buckets = snapshot["report"]["strata"]
    deficits = {key: bucket["requested"] - bucket["committed"] for key, bucket in buckets.items()}
    total = sum(deficits.values())
    if total > max_proposals:
        raise ValueError("replacement deficit exceeds explicit proposal budget")
    if total == 0:
        return None
    strata = tuple(
        replace(
            stratum,
            weight=0,
            minimum=deficits[stratum.key],
            tags=tuple((key, value) for key, value in stratum.tags if key != _PARENT)
            + ((_PARENT, plan.identity),),
        )
        for stratum in plan.strata
    )
    return replace(
        plan,
        strata=strata,
        total=total,
        start=plan.start + plan.total,
        shard_size=plan.shard_size if shard_size is None else shard_size,
        shard_sizes=plan.shard_sizes if shard_size is None else (),
    )
