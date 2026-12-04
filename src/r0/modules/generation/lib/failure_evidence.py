"""Bounded atomic failed-source sidecars and request-bound integrity verification."""

import hashlib
import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

from r0.modules.generation.lib.groups import GroupLimitError
from r0.modules.generation.lib.i2_geometry_construction import decode_i2_candidate
from r0.modules.generation.lib.requests import RunRequest
from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.i2_batch_geometry import SampledI2BatchGeometry
from r0.modules.priors.lib.i2_converted_geometry import SampledI2ConvertedGeometry
from r0.modules.priors.lib.i2_exhaustion import I2ProposalExhaustedError
from r0.modules.priors.lib.i2_geometry import SampledI2Geometry
from r0.modules.priors.lib.i2_typed_batch_geometry import SampledI2TypedBatch


def i2_evidence_request(request: RunRequest) -> bool:
    from r0.modules.generation.lib.nested_failure_request import reserves_i2_evidence
    from r0.modules.generation.lib.quality_failure import quality_request

    return quality_request(request) or reserves_i2_evidence(request)


def _bound(record: dict[str, Any], request: RunRequest, task_id: int) -> None:
    from r0.modules.generation.lib.i2_geometry_construction import i2_record_matches
    from r0.modules.generation.lib.nested_failure_request import failure_source

    effective, selection = failure_source(request, task_id)
    if (
        not i2_evidence_request(effective)
        or not request.start <= task_id < request.start + request.count
        or json.dumps(record.get("outer_selection"), sort_keys=True, allow_nan=False)
        != json.dumps(selection, sort_keys=True, allow_nan=False)
        or not i2_record_matches(record, effective, task_id)
    ):
        raise ValueError("failed I2 envelope differs from requested source identity")


def write_failure_evidence(
    error: Exception, failure_log: Path, request: RunRequest, *, task_id: int, max_bytes: int
) -> dict[str, Any] | None:
    """Stream at most the caller's reserved bytes; no fixed unresolvable file cap.

    Existing envelope metadata admission precedes asdict/JSON copies. The byte
    reserve is an encoded-storage limit, not a strict process RSS guarantee.
    """
    from r0.modules.generation.lib.quality_failure import QualityRetryAborted, write_quality_failure

    if isinstance(error, QualityRetryAborted):
        return write_quality_failure(
            error, failure_log, request, task_id=task_id, max_bytes=max_bytes
        )
    if not isinstance(error, I2ProposalExhaustedError):
        from r0.modules.generation.lib.observation_failure_evidence import (
            has_source,
            write_observation_failure_source,
        )

        return (
            write_observation_failure_source(
                error, failure_log, request, task_id=task_id, max_bytes=max_bytes
            )
            if has_source(error)
            else None
        )
    if type(max_bytes) is not int or max_bytes <= 0:
        raise GroupLimitError("no reserved storage remains for exhausted I2 evidence")
    if error.task_id != task_id or error.seed != request.seed:
        raise ValueError("failed I2 exception carries another task identity")
    error.recipe.validate_custody()
    source = {"recipe": asdict(error.recipe), "seed": error.seed, "task_id": task_id}
    from r0.modules.generation.lib.nested_failure_request import failure_source

    _, selection = failure_source(request, task_id)
    if selection is not None:
        source["outer_selection"] = selection
    _bound(source, request, task_id)
    version = (
        "categorical-i2-exhausted-candidate-evidence-v1"
        if selection is not None
        else "i2-exhausted-candidate-evidence-v1"
    )
    payload = {"version": version, **source}
    path = failure_log.with_name(f"{failure_log.stem}-task-{task_id}-i2.json")
    if path.exists() or path.is_symlink():
        raise ValueError("refusing to overwrite exhausted I2 evidence")
    digest = hashlib.sha256()
    size = 0
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=path.name + ".", suffix=".pending", delete=False
        ) as handle:
            temporary = Path(handle.name)
            encoder = json.JSONEncoder(sort_keys=True, separators=(",", ":"), allow_nan=False)
            for part in encoder.iterencode(payload):
                chunk = part.encode()
                if size + len(chunk) > max_bytes:
                    raise GroupLimitError("exhausted I2 evidence exceeds reserved storage")
                handle.write(chunk)
                digest.update(chunk)
                size += len(chunk)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
        # Persist directory entry before appending its reference to the failure log.
        descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    except GroupLimitError:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        raise
    return {
        "version": "failed-candidate-sidecar-v1",
        "path": path.name,
        "sha256": digest.hexdigest(),
        "size_bytes": size,
    }


def verify_failure_evidence(
    event: dict[str, Any], failure_log: Path, request: RunRequest
) -> (
    SampledI2Geometry
    | SampledI2BatchGeometry
    | SampledI2ConvertedGeometry
    | SampledI2TypedBatch
    | None
):
    """Verify a failure's sidecar before treating its task ID as terminal.

    Legacy failures without evidence retain their existing behavior. Local runner
    custody is checked; this does not authenticate an externally fabricated run.
    """
    from r0.modules.generation.lib.failures import failure_bucket
    from r0.modules.generation.lib.observation_failure_evidence import (
        VERSION,
        load_observation_failure_source,
    )

    reference = event.get("evidence")
    if "source_evidence_version" in event or (
        type(reference) is dict and cast(dict[str, Any], reference).get("version") == VERSION
    ):
        load_observation_failure_source(event, failure_log, request)
        return None
    reference = event.get("evidence")
    if reference is None:
        if event.get("exception_type") == "QualityRetryAborted":
            raise ValueError("quality abort is missing its retained evidence")
        if event.get("failure_version") == "generation-failure-v4":
            raise ValueError("I2 exhaustion failure is missing its retained evidence")
        return None
    failure_bucket(event)
    if type(reference) is not dict:
        raise ValueError("failed-candidate evidence reference must be an object")
    reference = cast(dict[str, Any], reference)
    if reference.get("version") == "quality-aborted-sidecar-v1":
        from r0.modules.generation.lib.quality_failure import verify_quality_failure

        verify_quality_failure(event, failure_log, request)
        return None
    task_id = event.get("task_id")
    if (
        type(task_id) is not int
        or not request.start <= task_id < request.start + request.count
        or event.get("failure_version") != "generation-failure-v4"
        or event.get("reason") != "proposal-exhausted"
        or event.get("exception_type") != "I2ProposalExhaustedError"
        or set(reference) != {"version", "path", "sha256", "size_bytes"}
        or reference["version"] != "failed-candidate-sidecar-v1"
        or reference["path"] != f"{failure_log.stem}-task-{task_id}-i2.json"
    ):
        raise ValueError("invalid request-bound exhausted I2 evidence reference")
    size, token = reference["size_bytes"], reference["sha256"]
    if (
        type(size) is not int
        or not 0 < size <= request.max_bytes
        or type(token) is not str
        or len(token) != 64
        or any(c not in "0123456789abcdef" for c in token)
    ):
        raise ValueError("failed-candidate evidence has invalid bounded size/hash")
    path = failure_log.with_name(reference["path"])
    if path.is_symlink() or not path.is_file() or path.stat().st_size != size:
        raise ValueError("failed-candidate evidence is absent or changed")
    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != token:
            raise ValueError("failed-candidate evidence checksum differs")
    payload = json.loads(path.read_bytes())
    if type(payload) is not dict:
        raise ValueError("failed-candidate evidence must be an object")
    payload = cast(dict[str, Any], payload)
    from r0.modules.generation.lib.nested_failure_request import failure_source

    _, selection = failure_source(request, task_id)
    fields = {"version", "recipe", "seed", "task_id"}
    version = "i2-exhausted-candidate-evidence-v1"
    if selection is not None:
        fields.add("outer_selection")
        version = "categorical-i2-exhausted-candidate-evidence-v1"
    if set(payload) != fields or payload["version"] != version:
        raise ValueError("failed-candidate evidence schema differs")
    _bound(payload, request, task_id)
    recipe = decode_i2_candidate(payload["recipe"], request.causal_limits or CausalLimits())
    if not recipe.exhausted or recipe.graph is not None:
        raise ValueError("failed-candidate evidence contains an accepted mechanism")
    return recipe


def verify_failure_summary(summary_path: Path, request: RunRequest) -> None:
    """An exhausted attempt summary cannot replace its missing durable event."""
    from r0.modules.generation.lib.quality_failure import verify_quality_summary

    verify_quality_summary(summary_path, request)
    summary = json.loads(summary_path.read_text())
    required = {
        int(task_id)
        for task_id, message in summary["failed"].items()
        if type(message) is str and message.startswith("I2ProposalExhaustedError:")
    }
    observation_required: Any = summary.get("observation_source_evidence", {})
    if type(observation_required) is not dict:
        raise ValueError("invalid observation source evidence summary")
    observation_required = cast(dict[str, str], observation_required)
    if any(
        type(i) is not str
        or i not in summary["failed"]
        or type(token) is not str
        or len(token) != 64
        for i, token in observation_required.items()
    ):
        raise ValueError("invalid observation source evidence summary")
    required.update(int(i) for i in observation_required)
    if not required:
        return
    attempt = summary_path.stem.removeprefix("attempt-")
    log = summary_path.with_name(f"failures-{attempt}.jsonl")
    if not log.is_file() or log.is_symlink():
        raise ValueError("exhausted I2 summary has no retained failure event")
    observed: set[int] = set()
    with log.open() as handle:
        for line in handle:
            event = json.loads(line)
            if event.get("task_id") in required:
                if str(event["task_id"]) in observation_required:
                    from r0.modules.generation.lib.observation_failure_evidence import (
                        load_observation_failure_source,
                    )

                    if event.get("source_sha256") != observation_required[str(event["task_id"])]:
                        raise ValueError("observation failure source differs from attempt receipt")
                    load_observation_failure_source(event, log, request)
                elif verify_failure_evidence(event, log, request) is None:
                    raise ValueError("exhausted I2 summary has no retained evidence")
                observed.add(event["task_id"])
    if observed != required:
        raise ValueError("exhausted I2 summary differs from retained failure events")
