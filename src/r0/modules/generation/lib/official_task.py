"""Validate external arrays and bind their provenance without inventing oracle truth."""

import hashlib
from typing import Any, Literal, cast

import numpy as np
import torch
from numpy.typing import NDArray

from r0.modules.generation.lib.official_config import (
    TabICLv2Config,
    canonical,
    fingerprint,
    seed_receipt,
)
from r0.modules.priors import TrainingFeature, TrainingTask


def array_digest(value: NDArray[Any]) -> str:
    digest = hashlib.sha256(canonical({"shape": value.shape, "dtype": value.dtype.str}).encode())
    digest.update(value.tobytes(order="C"))
    return digest.hexdigest()


def native_task(
    config: TabICLv2Config,
    task_id: int,
    provenance: dict[str, Any],
    response: dict[str, Any],
    x: NDArray[Any],
    y: NDArray[Any],
) -> TrainingTask:
    if x.shape != (config.rows, config.features) or y.shape != (config.rows,):
        raise ValueError("native array shape mismatch")
    if x.dtype != np.dtype(np.float32) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("native arrays require finite float32 inputs")
    active = response.get("active_features")
    if type(active) is not int or not 1 <= active <= config.features:
        raise ValueError("native active feature count is invalid")
    if (
        type(response.get("context_rows")) is not int
        or type(response.get("task_id")) is not int
        or response.get("context_rows") != config.context_rows
        or response.get("task_id") != task_id
    ):
        raise ValueError("native task identity or context boundary mismatch")
    seeds = seed_receipt(config.seed, task_id)
    if canonical(response.get("seed_receipt")) != canonical(seeds):
        raise ValueError("native seed receipt mismatch")
    native_x_hash, native_y_hash = array_digest(x), array_digest(y)
    inputs = x.astype(np.float64)
    classes: tuple[str, ...] = ()
    class_codes: list[int] = []
    kind: Literal["regression", "binary", "multiclass"] = "regression"
    if config.task == "classification":
        if y.dtype != np.dtype(np.int64):
            raise ValueError("native classification targets must be int64")
        class_codes = cast(list[int], np.unique(y).tolist())
        if not 2 <= len(class_codes) <= config.max_classes or class_codes[0] < 0:
            raise ValueError("native class vocabulary is outside requested bounds")
        if class_codes[-1] >= config.max_classes:
            raise ValueError("native class codes exceed requested maximum")
        for split in (y[: config.context_rows], y[config.context_rows :]):
            if np.unique(split).tolist() != class_codes:
                raise ValueError("native class vocabulary is absent from context or query")
        targets = np.searchsorted(np.asarray(class_codes), y).astype(np.int64)
        classes = tuple(str(code) for code in class_codes)
        kind = "binary" if len(classes) == 2 else "multiclass"
    else:
        if y.dtype != np.dtype(np.float32):
            raise ValueError("native regression targets must be float32")
        targets = y.astype(np.float64)
    record = {
        "adapter": "official-tabiclv2-v1",
        "task_id": task_id,
        "seed": config.seed,
        "seed_receipt": seeds,
        "configuration": config.document(),
        "source": provenance,
        "active_features": active,
        "native_class_codes": class_codes,
        "native_x_sha256": native_x_hash,
        "native_y_sha256": native_y_hash,
        "canonical_x_sha256": array_digest(inputs),
        "canonical_y_sha256": array_digest(targets),
        "native_input_dtype": str(x.dtype),
        "oracle": "UNAVAILABLE",
    }
    source_id = fingerprint(record)
    return TrainingTask(
        source_id,
        fingerprint({"source": source_id, "context_rows": config.context_rows}),
        kind,
        canonical(record),
        canonical(
            {
                "family": "official-tabiclv2",
                "oracle": "UNAVAILABLE",
                "scores": "zero-width unavailable",
                "quality": "NOT_MEASURED",
            }
        ),
        torch.from_numpy(inputs),  # pyright: ignore[reportUnknownMemberType]
        torch.from_numpy(targets),  # pyright: ignore[reportUnknownMemberType]
        torch.empty((config.rows, 0), dtype=torch.float64),
        None,
        torch.arange(config.context_rows),
        torch.arange(config.context_rows, config.rows),
        classes,
        (TrainingFeature(),) * config.features,
        "native-variable-v1",
    )
