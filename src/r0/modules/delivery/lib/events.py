"""Append-only measured events and content identities, including diagnostic truth."""

import hashlib
import json
import threading
import time
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any, cast

import torch


def content_digest(value: Any) -> str:
    """Hash task/episode content, including tensor dtype, shape and provenance."""
    result = hashlib.sha256()

    def add(item: Any) -> None:
        if isinstance(item, torch.Tensor):
            result.update(str((item.dtype, tuple(item.shape))).encode())
            result.update(item.detach().cpu().contiguous().numpy().tobytes())
        elif is_dataclass(item) and not isinstance(item, type):
            for field in fields(item):
                result.update(field.name.encode())
                value = getattr(item, field.name)
                add(json.loads(value) if field.name.endswith("_json") else value)
        elif isinstance(item, (list, tuple)):
            for entry in cast(list[Any] | tuple[Any, ...], item):
                add(entry)
        else:
            result.update(json.dumps(item, sort_keys=True, allow_nan=False).encode())
        result.update(b"\0")

    add(value)
    return result.hexdigest()


class Events:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()

    def emit(self, event: str, **values: Any) -> None:
        record = {"event": event, "monotonic": time.monotonic(), **values}
        with self.lock, self.path.open("a") as handle:
            handle.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
