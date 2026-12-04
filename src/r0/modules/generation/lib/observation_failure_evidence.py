"""Bounded retained source identity when an observation fails after generation."""

import hashlib
import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

from r0.modules.generation.lib.groups import GroupLimitError
from r0.modules.generation.lib.requests import RunRequest

VERSION = "observation-source-sidecar-v1"
_ATTRIBUTE = "_r0_observation_source_json"


def capture_source(error: Exception, recipe_json: str) -> None:
    # The already serialized immutable string is detached from the tensor task.
    error.__dict__[_ATTRIBUTE] = recipe_json
    error.__dict__[_ATTRIBUTE + "_sha256"] = hashlib.sha256(recipe_json.encode()).hexdigest()


def captured_source_digest(error: Exception) -> str:
    return error.__dict__[_ATTRIBUTE + "_sha256"]


def event_source_fields(error: Exception, evidence: dict[str, Any] | None) -> dict[str, str]:
    if evidence is None or evidence["version"] != VERSION:
        return {}
    return {"source_evidence_version": VERSION, "source_sha256": captured_source_digest(error)}


def has_source(error: Exception) -> bool:
    return type(error.__dict__.get(_ATTRIBUTE)) is str


def reserves_observation_evidence(request: RunRequest) -> bool:
    from r0.modules.generation.lib.categorical_source import categorical_controls, component_request
    from r0.modules.generation.lib.requests import is_categorical_request

    if not is_categorical_request(request):
        return request.observation is not None
    assert request.construction is not None
    controls, _ = categorical_controls(request.construction)
    return any(
        entry["weight"] > 0
        and reserves_observation_evidence(
            component_request(request, entry["request"], task_id=request.start)
        )
        for entry in controls["components"]
    )


def _request_digest(request: RunRequest) -> str:
    return hashlib.sha256(
        json.dumps(asdict(request), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _bound(
    payload: dict[str, Any], request: RunRequest, task_id: int, source_sha256: object
) -> dict[str, Any]:
    from r0.modules.generation.lib.nested_failure_request import failure_source
    from r0.modules.priors import CausalLimits, recipe_from_dict

    effective, receipt = failure_source(request, task_id)
    source_json = payload.get("source_json")
    if (
        set(payload) != {"version", "request_sha256", "source_json", "outer_selection"}
        or payload["version"] != VERSION
        or payload["request_sha256"] != _request_digest(request)
        or effective.observation is None
        or type(task_id) is not int
        or not request.start <= task_id < request.start + request.count
        or json.dumps(payload["outer_selection"], sort_keys=True, allow_nan=False)
        != json.dumps(receipt, sort_keys=True, allow_nan=False)
        or type(source_json) is not str
        or type(source_sha256) is not str
        or hashlib.sha256(source_json.encode()).hexdigest() != source_sha256
    ):
        raise ValueError("observation failure source differs from requested identity")
    source = json.loads(source_json)
    if type(source) is not dict:
        raise ValueError("observation failure source must be a record")
    source = cast(dict[str, Any], source)
    if any(
        type(source.get(key)) is not int or source[key] != value
        for key, value in (("seed", request.seed), ("task_id", task_id))
    ):
        raise ValueError("observation failure source differs from requested mechanism")
    # Decode only the frozen mechanism, never generate rows or fit a backend.
    recipe_from_dict(source["recipe"], limits=effective.causal_limits or CausalLimits())
    return source


def write_observation_failure_source(
    error: Exception, log: Path, request: RunRequest, *, task_id: int, max_bytes: int
) -> dict[str, Any]:
    from r0.modules.generation.lib.nested_failure_request import failure_source

    if type(max_bytes) is not int or max_bytes <= 0:
        raise GroupLimitError("no reserved storage remains for observation failure source")
    source_json = error.__dict__[_ATTRIBUTE]
    # Admission before JSON decoding/copying. UTF-8 bytes are the storage bound.
    if len(source_json.encode()) > max_bytes:
        raise GroupLimitError("observation failure source exceeds reserved storage")
    _, receipt = failure_source(request, task_id)
    payload = {
        "version": VERSION,
        "request_sha256": _request_digest(request),
        "source_json": source_json,
        "outer_selection": receipt,
    }
    _bound(payload, request, task_id, captured_source_digest(error))
    path = log.with_name(f"{log.stem}-task-{task_id}-observation.json")
    if path.exists() or path.is_symlink():
        raise ValueError("refusing to overwrite observation failure source")
    digest = hashlib.sha256()
    size = 0
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=path.name + ".", suffix=".pending", delete=False
        ) as handle:
            temporary = Path(handle.name)
            for part in json.JSONEncoder(
                sort_keys=True, separators=(",", ":"), allow_nan=False
            ).iterencode(payload):
                chunk = part.encode()
                if size + len(chunk) > max_bytes:
                    raise GroupLimitError("observation failure source exceeds reserved storage")
                handle.write(chunk)
                digest.update(chunk)
                size += len(chunk)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
        descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return {"version": VERSION, "path": path.name, "sha256": digest.hexdigest(), "size_bytes": size}


def load_observation_failure_source(
    event: dict[str, Any], log: Path, request: RunRequest
) -> dict[str, Any]:
    """Inspect a request-bound frozen source without fitting or evaluating it."""
    from r0.modules.generation.lib.failures import failure_bucket

    failure_bucket(event)
    ref, task_id = event.get("evidence"), event.get("task_id")
    if (
        type(ref) is not dict
        or type(task_id) is not int
        or event.get("stage") != "observation"
        or event.get("source_evidence_version") != VERSION
    ):
        raise ValueError("observation failure is missing its retained source evidence")
    ref = cast(dict[str, Any], ref)
    if (
        set(ref) != {"version", "path", "sha256", "size_bytes"}
        or ref["version"] != VERSION
        or ref["path"] != f"{log.stem}-task-{task_id}-observation.json"
        or type(ref["size_bytes"]) is not int
        or not 0 < ref["size_bytes"] <= request.max_bytes
        or type(ref["sha256"]) is not str
        or len(ref["sha256"]) != 64
    ):
        raise ValueError("invalid observation failure source reference")
    path = log.with_name(ref["path"])
    if path.is_symlink() or not path.is_file() or path.stat().st_size != ref["size_bytes"]:
        raise ValueError("observation failure source is absent or changed")
    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != ref["sha256"]:
            raise ValueError("observation failure source checksum differs")
    payload = json.loads(path.read_bytes())
    if type(payload) is not dict:
        raise ValueError("observation failure source must be an object")
    return _bound(cast(dict[str, Any], payload), request, task_id, event.get("source_sha256"))
