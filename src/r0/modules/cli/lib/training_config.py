"""Strict training documents and injected adapters for shared generator requests."""

import hashlib
import json
import tomllib
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any, cast

from r0.modules.episodes import Episode
from r0.modules.generation import (
    OnlineDatasetStream,
    OnlineStreamState,
    RunRequest,
    request_from_dict,
)
from r0.modules.model import LearnerConfig
from r0.modules.training import TrainingConfig, VerificationProfile, verification_config

VERIFICATION_PROFILES: dict[str, VerificationProfile] = {
    "cpu-smoke": "cpu",
    "colab-verification": "colab",
    "cpu-smoke-v2": "cpu-v2",
    "colab-verification-v2": "colab-v2",
}


def load_training_document(path: Path) -> tuple[dict[str, Any], TrainingConfig]:
    data = (
        json.loads(path.read_text()) if path.suffix == ".json" else tomllib.loads(path.read_text())
    )
    if type(data) is not dict or set(cast(dict[str, Any], data)) - {
        "version",
        "mode",
        "training",
        "model",
        "sources",
    }:
        raise ValueError("unknown training document fields")
    data = cast(dict[str, Any], data)
    if data.get("version") != 1 or data.get("mode") not in {"train", *VERIFICATION_PROFILES}:
        raise ValueError("training requires version 1 and an explicit mode")
    values = dict(data.get("training", {}))
    allowed = {field.name for field in fields(TrainingConfig)} - {"model"}
    if set(values) - (allowed | {"max_wall_minutes"}):
        raise ValueError("unknown training settings")
    if "max_wall_minutes" in values:
        if "max_wall_seconds" in values:
            raise ValueError("declare only one wall-time unit")
        values["max_wall_seconds"] = values.pop("max_wall_minutes") * 60
    config = TrainingConfig(**values, model=LearnerConfig(**data.get("model", {})))
    if data["mode"] != "train":
        expected = verification_config(
            VERIFICATION_PROFILES[data["mode"]],
            tracking=config.tracking,
            project=config.project,
            entity=config.entity,
        )
        if config != expected or data.get("sources"):
            raise ValueError("verification settings are frozen; use train mode for experiments")
    return data, config


class GeneratedSource:
    """One outstanding item per stream; all acknowledgements follow the optimizer."""

    def __init__(self, documents: list[dict[str, Any]], config: TrainingConfig) -> None:
        if not 1 <= len(documents) <= 3:
            raise ValueError("supply one to three generator requests")
        self.requests: list[RunRequest] = [request_from_dict(document) for document in documents]
        for request in self.requests:
            recipe = getattr(request.recipe, "task", request.recipe)
            for name, maximum in (
                ("context_rows", config.model.max_context),
                ("query_rows", config.model.max_queries),
                ("features", config.model.max_features),
            ):
                value = (
                    getattr(recipe, "rows", 0) - getattr(recipe, "context_rows", 0)
                    if name == "query_rows"
                    else getattr(recipe, name, None)
                )
                if value is not None and value > maximum:
                    raise ValueError(f"generator {name} exceeds learner cap; edit explicitly")
        self.streams = [OnlineDatasetStream(request) for request in self.requests]
        self.pending: list[int] = []
        self.document = [asdict(request) for request in self.requests]

    @property
    def identity(self) -> str:
        return hashlib.sha256(
            json.dumps(self.document, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()

    def next_batch(self) -> tuple[Episode, ...]:
        if self.pending:
            raise ValueError("acknowledge pending generated batch")
        episodes: list[Episode] = []
        for stream in self.streams:
            item = next(stream)
            if not item.training_eligible:
                raise ValueError(
                    f"task {item.task_id} is not training eligible; retained at source"
                )
            self.pending.append(item.task_id)
            episodes.append(item.task.episode())
        return tuple(episodes)

    def acknowledge(self) -> None:
        for stream, identity in zip(self.streams, self.pending, strict=True):
            stream.acknowledge(identity, used_for_training=True)
        self.pending.clear()

    def state_dict(self) -> dict[str, object]:
        return {
            "identity": self.identity,
            "requests": self.document,
            "streams": [stream.state_dict() for stream in self.streams],
        }

    def restore(self, state: dict[str, object]) -> None:
        if state.get("identity") != self.identity or state.get("requests") != self.document:
            raise ValueError("generated source request identity mismatch")
        states = cast(list[dict[str, Any]], state["streams"])
        self.close()
        self.streams = [
            OnlineDatasetStream(request, state=OnlineStreamState.from_dict(saved))
            for request, saved in zip(self.requests, states, strict=True)
        ]
        self.pending.clear()

    def close(self) -> None:
        for stream in self.streams:
            stream.close()
