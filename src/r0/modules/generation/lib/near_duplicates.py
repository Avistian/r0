"""Bounded offline comparison of observed tasks with explicit numeric tolerances."""

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from r0.modules.generation.lib.content_audit import task_content_signature
from r0.modules.priors import TrainingTask


@dataclass(frozen=True)
class _Observed:
    task: TrainingTask
    x: NDArray[np.float64]
    y: NDArray[Any]
    signature: str


def _close(a: NDArray[Any], b: NDArray[Any], atol: float, rtol: float) -> bool:
    # Ordinary subtraction preserves exact representable boundaries. Rescale only
    # overflow cases; opposite finite extremes must never become inf <= inf.
    with np.errstate(over="ignore"):
        distance = np.abs(a - b)
        magnitude = np.maximum(np.abs(a), np.abs(b))
        tolerance = atol + rtol * magnitude
    finite = np.isfinite(distance) & np.isfinite(tolerance)
    if not bool(np.all(distance[finite] <= tolerance[finite])):
        return False
    if bool(np.all(finite)):
        return True
    scale = np.maximum(magnitude[~finite], atol)
    return bool(
        np.all(
            np.abs(a[~finite] / scale - b[~finite] / scale)
            <= atol / scale + rtol * (magnitude[~finite] / scale)
        )
    )


def _compatible(a: TrainingTask, b: TrainingTask) -> bool:
    return (
        a.task_type == b.task_type
        and a.classes == b.classes
        and a.feature_schema == b.feature_schema
        and a.inputs.shape == b.inputs.shape
        and a.targets.shape == b.targets.shape
        and a.inputs.dtype == b.inputs.dtype
        and a.targets.dtype == b.targets.dtype
        and torch.equal(a.context_indices.cpu(), b.context_indices.cpu())
        and torch.equal(a.query_indices.cpu(), b.query_indices.cpu())
        and (
            (a.missing_mask is None and b.missing_mask is None)
            or (
                a.missing_mask is not None
                and b.missing_mask is not None
                and torch.equal(a.missing_mask.cpu(), b.missing_mask.cpu())
            )
        )
    )


def near_duplicate_report(
    tasks: Iterable[TrainingTask],
    *,
    atol: float = 1e-8,
    rtol: float = 1e-5,
    max_tasks: int = 256,
    max_bytes: int = 64 * 1024 * 1024,
) -> dict[str, Any]:
    """Compare a declared finite pilot; never sample, filter, cluster or truncate.

    Query labels are included, for offline auditing only. Continuous cells use
    abs(a-b) <= atol + rtol*max(abs(a),abs(b)); discrete cells match exactly.
    Row/column order, schemas, dtypes, masks and split indices must match.
    Caps bound retained numeric copies plus conservative comparison workspace,
    excluding caller-owned tasks and their provenance. Runtime is quadratic.
    """
    if (
        any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in (atol, rtol))
        or rtol >= 1
    ):
        raise ValueError("near-duplicate tolerances must be finite, atol >= 0 and 0 <= rtol < 1")
    if type(max_tasks) is not int or not 1 <= max_tasks <= 1024:
        raise ValueError("near-duplicate task limit must be in 1..1024")
    if type(max_bytes) is not int or max_bytes < 1:
        raise ValueError("near-duplicate byte limit must be a positive integer")
    held: list[_Observed] = []
    retained = largest = 0
    for task in tasks:
        if len(held) >= max_tasks:
            raise ValueError("near-duplicate task limit exceeded; no silent truncation")
        if (
            type(task) is not TrainingTask
            or task.inputs.ndim != 2
            or task.targets.ndim != 1
            or len(task.targets) != len(task.inputs)
        ):
            raise ValueError("near-duplicate audit requires ordinary aligned training tasks")
        size = 8 * (task.inputs.numel() + task.targets.numel())
        largest = max(largest, size)
        if retained + size + 8 * largest > max_bytes:
            raise ValueError("near-duplicate byte limit exceeded before numeric copies")
        retained += size
        if not bool(torch.isfinite(task.targets).all()) or not bool(
            torch.isfinite(task.inputs[~torch.isnan(task.inputs)]).all()
        ):
            raise ValueError(
                "near-duplicate observations must be finite except declared missing inputs"
            )
        if bool(torch.isnan(task.inputs).any()) and task.missing_mask is None:
            raise ValueError("near-duplicate NaNs require declared missing inputs")
        x = task.inputs.detach().cpu().numpy().astype(np.float64, copy=True)
        x[np.isnan(x)] = 0.0
        y = task.targets.detach().cpu().numpy().copy()
        held.append(_Observed(task, x, y, task_content_signature(task)))
    pairs: list[dict[str, Any]] = []
    compatible = exact = 0
    neighbors: set[int] = set()
    for right, b in enumerate(held):
        for left, a in enumerate(held[:right]):
            if not _compatible(a.task, b.task):
                continue
            compatible += 1
            if a.task.classes:
                targets_match = np.array_equal(a.y, b.y)
            else:
                targets_match = _close(a.y, b.y, atol, rtol)
            if not targets_match:
                continue
            matches = True
            for column in range(a.x.shape[1]):
                discrete = bool(
                    a.task.feature_schema and a.task.feature_schema[column].kind != "continuous"
                )
                if not (
                    np.array_equal(a.x[:, column], b.x[:, column])
                    if discrete
                    else _close(a.x[:, column], b.x[:, column], atol, rtol)
                ):
                    matches = False
                    break
            if matches:
                equal = a.signature == b.signature
                exact += int(equal)
                neighbors.update((left, right))
                pairs.append({"left": left, "right": right, "exact": equal})
    n = len(held)
    return {
        "version": "observed-near-duplicates-v1",
        "atol": atol,
        "rtol": rtol,
        "scope": "supplied ordered tasks only; includes query labels; no population extrapolation",
        "tasks": n,
        "compared_pairs": n * (n - 1) // 2,
        "compatible_pairs": compatible,
        "near_duplicate_pairs": len(pairs),
        "exact_duplicate_pairs": exact,
        "tasks_with_near_neighbor": len(neighbors),
        "pairs": pairs,
        "signatures": [item.signature for item in held],
        "estimated_numeric_working_bytes": retained + 8 * largest,
        "max_tasks": max_tasks,
        "max_bytes": max_bytes,
        "mechanism_equivalence": "NOT_MEASURED",
        "clustering": "NOT_PERFORMED: tolerance matching is not transitive",
    }
