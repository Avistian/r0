"""Explicit optional source configuration; importing it never imports TabICL."""

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

TABICL_COMMIT = "5cbfd7911897f727e858bafab0ebc4eca513a97c"


def canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def fingerprint(value: object) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def seed_receipt(seed: int, task_id: int) -> dict[str, Any]:
    identity = f"official-tabiclv2-v1:{seed}:{task_id}"
    numpy_digest = hashlib.sha256(f"{identity}:numpy".encode()).digest()
    return {
        "sha256": hashlib.sha256(identity.encode()).hexdigest(),
        "python": int.from_bytes(hashlib.sha256(f"{identity}:python".encode()).digest(), "little"),
        "numpy": [int.from_bytes(numpy_digest[i : i + 4], "little") for i in range(0, 32, 4)],
        "torch": int.from_bytes(
            hashlib.sha256(f"{identity}:torch".encode()).digest()[:8], "little"
        ),
    }


@dataclass(frozen=True)
class TabICLv2Config:
    checkout: Path
    rows: int = 1024
    features: int = 64
    context_rows: int = 512
    count: int = 1000
    seed: int = 173
    task: Literal["regression", "classification"] = "regression"
    max_classes: int = 10
    dependency_paths: tuple[Path, ...] = ()
    startup_seconds: float = 30.0
    task_seconds: float = 120.0
    rss_bytes: int = 4 * 1024**3
    max_transport_bytes: int = 512 * 1024**2

    def __post_init__(self) -> None:
        for name in (
            "rows",
            "features",
            "context_rows",
            "count",
            "rss_bytes",
            "max_transport_bytes",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not 0 < self.context_rows < self.rows:
            raise ValueError("context rows must leave nonempty context and query sets")
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ValueError("seed must fit a nonnegative signed 64-bit integer")
        if self.task not in ("regression", "classification"):
            raise ValueError("unsupported native task")
        if type(self.max_classes) is not int or self.max_classes < 2:
            raise ValueError("max_classes must be at least two")
        if self.task == "classification" and self.max_classes > min(
            self.context_rows, self.rows - self.context_rows
        ):
            raise ValueError("max_classes must fit both context and query coverage")
        for value in (self.startup_seconds, self.task_seconds):
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError("worker deadlines must be finite and positive")
        if not isinstance(self.checkout, Path) or type(self.dependency_paths) is not tuple:  # pyright: ignore[reportUnnecessaryIsInstance]
            raise ValueError("checkout and dependency paths must be explicit Path values")
        if any(not isinstance(path, Path) for path in self.dependency_paths):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise ValueError("dependency paths must be Path values")
        if self.rows * (4 * self.features + 8) + 4096 > self.max_transport_bytes:
            raise ValueError("requested shape exceeds transport storage budget")

    def document(self) -> dict[str, Any]:
        result = asdict(self)
        result["checkout"] = str(self.checkout.resolve())
        result["dependency_paths"] = [str(path.resolve()) for path in self.dependency_paths]
        return {"adapter": "official-tabiclv2-v1", "source_commit": TABICL_COMMIT, **result}
