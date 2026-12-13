"""Bounded durable custody for quality runs aborted before acceptance/exhaustion."""

import hashlib
import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from r0.modules.generation.lib.requests import RunRequest


class QualityRetryAborted(ValueError):
    def __reduce__(self) -> tuple[object, ...]:
        """Reconstruct evidence with its original constructor across process workers."""
        return type(self), (str(self), self.evidence), self.__dict__

    def __init__(self, message: str, evidence: dict[str, Any]):
        super().__init__(message)
        self.evidence = evidence
        self.__dict__["_r0_generation_stage"] = "source-generation"


def quality_request(request: "RunRequest") -> bool:
    from r0.modules.generation.lib.categorical_source import (
        categorical_controls,
        component_request,
    )

    if request.construction is None:
        return False
    topology = json.loads(request.construction.controls_json).get("topology")
    if topology == "source-quality-retry":
        return True
    if topology != "categorical-source":
        return False
    controls, _ = categorical_controls(request.construction)
    return any(
        entry["weight"] > 0
        and quality_request(component_request(request, entry["request"], task_id=request.start))
        for entry in controls["components"]
    )


def bound_abort(payload: dict[str, Any], request: "RunRequest", task_id: int) -> None:
    from r0.modules.generation.lib.categorical_quality_failure import bind_categorical_abort
    from r0.modules.generation.lib.categorical_source import is_categorical_request

    if is_categorical_request(request):
        bind_categorical_abort(payload, request, task_id)
        return
    from r0.modules.generation.lib.quality_retry import (
        attempt_identity,
        canonical,
        quality_controls,
        quality_record_matches,
    )

    _, policy = quality_controls(request)
    required = {
        "version",
        "request_sha256",
        "seed",
        "task_id",
        "attempt",
        "attempt_seed",
        "exception_type",
        "message",
        "prefix",
    }
    projection = payload.get("version") == "quality-aborted-projection-v2"
    if projection:
        required.add("projection_candidate")
    if set(payload) != required or payload["version"] not in (
        "quality-aborted-attempts-v1",
        "quality-aborted-projection-v2",
    ):
        raise ValueError("invalid quality abort evidence")
    index = payload["attempt"]
    if type(index) is not int or not 0 <= index < policy.max_attempts:
        raise ValueError("invalid quality abort attempt")
    expected = hashlib.sha256(canonical(asdict(request)).encode()).hexdigest()
    if canonical(
        (payload["request_sha256"], payload["seed"], payload["task_id"], payload["attempt_seed"])
    ) != canonical((expected, request.seed, task_id, attempt_identity(request, task_id, index)[0])):
        raise ValueError("quality abort request identity differs")
    if not request.start <= task_id < request.start + request.count:
        raise ValueError("quality abort is outside requested IDs")
    if type(payload["exception_type"]) is not str or type(payload["message"]) is not str:
        raise ValueError("invalid quality abort error")
    prefix = payload["prefix"]
    if index == 0:
        if prefix is not None:
            raise ValueError("first-attempt abort cannot retain earlier candidates")
    elif (
        type(prefix) is not dict
        or len(cast(dict[str, Any], prefix).get("quality_retry", {}).get("attempts", ())) != index
        or not quality_record_matches(
            cast(dict[str, Any], prefix), request, task_id, allow_prefix=True
        )
    ):
        raise ValueError("quality abort prefix differs from frozen rejected candidates")

    if projection:
        from r0.modules.generation.lib.quality_retry import effective_source
        from r0.modules.generation.lib.quality_sources import replay_quality_source

        candidate = payload["projection_candidate"]
        if type(candidate) is not dict:
            raise ValueError("projection refusal requires retained current candidate")
        candidate = cast(dict[str, Any], candidate)
        receipt = candidate.get("quality_retry", {})
        if (
            len(receipt.get("attempts", ())) != index + 1
            or receipt.get("accepted") is not True
            or not quality_record_matches(candidate, request, task_id, allow_unprojected=True)
        ):
            raise ValueError("projection refusal candidate differs")
        last = receipt["attempts"][-1]
        source, _ = effective_source(request, task_id, index)
        task = replay_quality_source(last["source"], source, task_id)
        if task.observation_truth is None or (
            len(last["columns"]) == task.inputs.shape[1]
            and receipt["version"] != "source-quality-retry-r0-v3"
        ):
            raise ValueError("projection refusal does not require physical or posterior projection")


def write_quality_failure(
    error: QualityRetryAborted,
    failure_log: Path,
    request: "RunRequest",
    *,
    task_id: int,
    max_bytes: int,
) -> dict[str, Any]:
    from r0.modules.generation.lib.categorical_quality_failure import categorical_abort
    from r0.modules.generation.lib.groups import GroupLimitError
    from r0.modules.generation.lib.quality_retry import canonical

    payload = categorical_abort(error.evidence, request, task_id)
    bound_abort(payload, request, task_id)
    data = canonical(payload).encode()
    if len(data) > max_bytes:
        raise GroupLimitError("quality abort evidence exceeds reserved storage")
    path = failure_log.with_name(f"{failure_log.stem}-task-{task_id}-quality.json")
    if path.exists() or path.is_symlink():
        raise ValueError("refusing to overwrite quality abort evidence")
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=path.name, suffix=".pending", delete=False
    ) as handle:
        temporary = Path(handle.name)
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    return {
        "version": "quality-aborted-sidecar-v1",
        "path": path.name,
        "sha256": hashlib.sha256(data).hexdigest(),
        "size_bytes": len(data),
    }


def verify_quality_failure(event: dict[str, Any], failure_log: Path, request: "RunRequest") -> None:
    reference = event["evidence"]
    task_id = event.get("task_id")
    if (
        type(task_id) is not int
        or event.get("exception_type") != "QualityRetryAborted"
        or set(reference) != {"version", "path", "sha256", "size_bytes"}
        or reference["version"] != "quality-aborted-sidecar-v1"
        or reference["path"] != f"{failure_log.stem}-task-{task_id}-quality.json"
        or type(reference["size_bytes"]) is not int
        or not 0 < reference["size_bytes"] <= request.max_bytes
    ):
        raise ValueError("invalid quality abort sidecar reference")
    path = failure_log.with_name(reference["path"])
    if path.is_symlink() or not path.is_file() or path.stat().st_size != reference["size_bytes"]:
        raise ValueError("quality abort sidecar is missing or changed")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != reference["sha256"]:
        raise ValueError("quality abort checksum differs")
    bound_abort(json.loads(data), request, task_id)


def verify_quality_summary(summary_path: Path, request: "RunRequest") -> None:
    summary = json.loads(summary_path.read_text())
    required = {
        int(i)
        for i, message in summary["failed"].items()
        if type(message) is str and message.startswith("QualityRetryAborted:")
    }
    if not required:
        return
    log = summary_path.with_name(
        "failures-" + summary_path.stem.removeprefix("attempt-") + ".jsonl"
    )
    if log.is_symlink() or not log.is_file():
        raise ValueError("quality abort summary has no retained failure event")
    seen: set[int] = set()
    for line in log.read_text().splitlines():
        event = json.loads(line)
        if event.get("task_id") in required:
            if "evidence" not in event:
                raise ValueError("quality abort summary has no retained evidence")
            verify_quality_failure(event, log, request)
            seen.add(event["task_id"])
    if seen != required:
        raise ValueError("quality abort summary differs from retained failure events")
