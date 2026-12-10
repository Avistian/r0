"""Immutable task schedule, independent of delivery mode and worker count."""

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any

from r0.modules.generation import RunRequest, request_from_dict


def digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class TaskSpec:
    stratum: str
    request: RunRequest

    def __post_init__(self) -> None:
        if not self.stratum or self.request.count != 1 or self.request.device != "cpu":
            raise ValueError("each manifest entry needs one identified CPU task and a stratum")

    @property
    def identity(self) -> str:
        return digest(asdict(self))


@dataclass(frozen=True)
class Manifest:
    tasks: tuple[TaskSpec, ...]

    def __post_init__(self) -> None:
        if not self.tasks or len({t.identity for t in self.tasks}) != len(self.tasks):
            raise ValueError("manifest needs unique task requests")

    @property
    def identity(self) -> str:
        return digest(self.document())

    def document(self) -> dict[str, Any]:
        return json.loads(json.dumps(asdict(self)))

    @classmethod
    def from_document(cls, document: dict[str, Any]) -> "Manifest":
        return cls(
            tuple(
                TaskSpec(t["stratum"], request_from_dict(t["request"])) for t in document["tasks"]
            )
        )
