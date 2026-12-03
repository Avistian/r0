"""Bind a selected quality abort to both its categorical selector and effective request."""

import hashlib
from dataclasses import asdict
from typing import TYPE_CHECKING, Any, cast

from r0.modules.generation.lib.categorical_source import (
    is_categorical_request,
    select_categorical_request,
)

if TYPE_CHECKING:
    from r0.modules.generation.lib.requests import RunRequest

_VERSION = "categorical-quality-aborted-v1"


def categorical_abort(
    failure: dict[str, Any], request: "RunRequest", task_id: int
) -> dict[str, Any]:
    from r0.modules.generation.lib.quality_retry import canonical

    if not is_categorical_request(request) or failure.get("version") == _VERSION:
        return failure
    _, selection = select_categorical_request(request, task_id)
    return {
        "version": _VERSION,
        "request_sha256": hashlib.sha256(canonical(asdict(request)).encode()).hexdigest(),
        "seed": request.seed,
        "task_id": task_id,
        "outer_selection": selection,
        "failure": failure,
    }


def bind_categorical_abort(payload: dict[str, Any], request: "RunRequest", task_id: int) -> None:
    from r0.modules.generation.lib.quality_failure import bound_abort, quality_request
    from r0.modules.generation.lib.quality_retry import canonical

    effective, selection = select_categorical_request(request, task_id)
    if (
        set(payload)
        != {"version", "request_sha256", "seed", "task_id", "outer_selection", "failure"}
        or payload["version"] != _VERSION
        or type(payload["failure"]) is not dict
        or not quality_request(effective)
        or not request.start <= task_id < request.start + request.count
        or canonical(
            (
                payload["request_sha256"],
                payload["seed"],
                payload["task_id"],
                payload["outer_selection"],
            )
        )
        != canonical(
            (
                hashlib.sha256(canonical(asdict(request)).encode()).hexdigest(),
                request.seed,
                task_id,
                selection,
            )
        )
    ):
        raise ValueError("categorical quality abort differs from outer request or selected source")
    bound_abort(cast(dict[str, Any], payload["failure"]), effective, task_id)
