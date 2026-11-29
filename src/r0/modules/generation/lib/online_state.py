"""Small consumed-prefix checkpoints for deterministic online dataset streams."""

import hashlib
import json
from dataclasses import asdict, dataclass, fields
from typing import Any

from r0.modules.generation.lib.requests import RunRequest


def online_request_id(request: RunRequest) -> str:
    document = json.dumps(asdict(request), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(document.encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class OnlineStreamState:
    request_id: str
    rank: int = 0
    world_size: int = 1
    acknowledged: int = 0
    trained: int = 0
    accepted_by_source: int = 0
    exhausted_by_source: int = 0
    source_acceptance_unassessed: int = 0
    version: str = "online-stream-state-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "online-stream-state-v1"
            or type(self.request_id) is not str
            or len(self.request_id) != 64
            or any(c not in "0123456789abcdef" for c in self.request_id)
            or type(self.rank) is not int
            or type(self.world_size) is not int
            or not 0 <= self.rank < self.world_size <= 2**31
            or any(
                type(value) is not int or not 0 <= value <= 100_000_000
                for value in (
                    self.acknowledged,
                    self.trained,
                    self.accepted_by_source,
                    self.exhausted_by_source,
                    self.source_acceptance_unassessed,
                )
            )
            or self.acknowledged
            != (
                self.accepted_by_source
                + self.exhausted_by_source
                + self.source_acceptance_unassessed
            )
            or self.trained > self.acknowledged - self.exhausted_by_source
        ):
            raise ValueError("invalid online stream state")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "OnlineStreamState":
        if type(data) is not dict or set(data) != {field.name for field in fields(cls)}:
            raise ValueError("online state requires complete known fields")
        return cls(**data)
