"""Bounded offline target agreement; no selection feedback or mechanism-equivalence claim."""

from collections import Counter
from collections.abc import Iterable
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from r0.modules.generation.lib.near_duplicates import near_duplicate_report
from r0.modules.priors import TrainingTask


def _correlation(left: NDArray[np.float64], right: NDArray[np.float64]) -> float | None:
    centered: list[NDArray[np.float64]] = []
    for vector in (left, right):
        scale = float(np.max(np.abs(vector)))
        if scale == 0:
            return None
        scaled = vector / scale
        shifted = scaled - scaled.mean()
        norm = float(np.linalg.norm(shifted))
        if norm == 0:
            return None
        centered.append(shifted / norm)
    return max(-1.0, min(1.0, float(np.dot(centered[0], centered[1]))))


def _ineligible_reasons(a: TrainingTask, b: TrainingTask) -> list[str]:
    reasons: list[str] = []
    if not a.feature_schema or not b.feature_schema:
        reasons.append("undeclared-feature-schema")
    for equal, reason in (
        (a.task_type == b.task_type, "task-type"),
        (a.classes == b.classes, "class-vocabulary"),
        (a.feature_schema == b.feature_schema, "feature-schema"),
        (a.inputs.shape == b.inputs.shape, "input-shape"),
        (a.inputs.dtype == b.inputs.dtype, "input-dtype"),
        (a.targets.shape == b.targets.shape, "target-shape"),
        (a.targets.dtype == b.targets.dtype, "target-dtype"),
        (torch.equal(a.context_indices.cpu(), b.context_indices.cpu()), "context-row-alignment"),
        (torch.equal(a.query_indices.cpu(), b.query_indices.cpu()), "query-row-alignment"),
    ):
        if not equal:
            reasons.append(reason)
    if (a.missing_mask is None) != (b.missing_mask is None) or (
        a.missing_mask is not None
        and b.missing_mask is not None
        and not torch.equal(a.missing_mask.cpu(), b.missing_mask.cpu())
    ):
        reasons.append("missing-mask")
    if a.inputs.shape == b.inputs.shape and a.inputs.dtype == b.inputs.dtype:
        x, y = a.inputs.detach().cpu(), b.inputs.detach().cpu()
        if not bool(torch.all((x == y) | (torch.isnan(x) & torch.isnan(y)))):
            reasons.append("observed-inputs")
    return reasons


def task_agreement_report(
    tasks: Iterable[TrainingTask], *, max_tasks: int = 256, max_bytes: int = 64 * 1024**2
) -> dict[str, Any]:
    """Audit supplied tasks without fitting, generating, or consuming random draws.

    This is an offline query-label diagnostic, never a permitted adaptation signal.
    Caps bound retained numeric estimates and comparison workspace, not process RSS
    or caller-owned provenance. Supplied tasks must remain unchanged during the call.
    """
    near_duplicate_report((), max_tasks=max_tasks, max_bytes=max_bytes)
    held: list[TrainingTask] = []
    signatures: list[str] = []
    retained = largest = 0
    for task in tasks:
        if len(held) >= max_tasks:
            raise ValueError("agreement task limit exceeded; no silent truncation")
        if type(task) is not TrainingTask:
            raise ValueError("agreement requires aligned TrainingTask records")
        size = 8 * (
            task.inputs.numel()
            + task.targets.numel()
            + task.context_indices.numel()
            + task.query_indices.numel()
        )
        largest = max(largest, size)
        if retained + size + 8 * largest > max_bytes:
            raise ValueError("agreement byte limit exceeded before numeric copies")
        admitted = near_duplicate_report((task,), max_tasks=1, max_bytes=max_bytes)
        if task.task_type not in ("regression", "binary", "multiclass"):
            raise ValueError("unsupported agreement task type")
        if task.task_type == "regression":
            if task.classes:
                raise ValueError("regression must not declare classes")
        elif (
            len(task.classes) < 2
            or len(set(task.classes)) != len(task.classes)
            or (task.task_type == "binary" and len(task.classes) != 2)
            or not bool(
                torch.all(
                    (task.targets >= 0)
                    & (task.targets < len(task.classes))
                    & (task.targets == task.targets.floor())
                )
            )
        ):
            raise ValueError("classification requires declared vocabulary and bounded label codes")
        for indices in (task.context_indices, task.query_indices):
            if (
                indices.ndim != 1
                or indices.dtype != torch.int64
                or not bool(torch.all((indices >= 0) & (indices < len(task.inputs))))
                or len(np.unique(indices.detach().cpu().numpy())) != len(indices)
            ):
                raise ValueError("agreement indices must be unique bounded int64 row indices")
        signatures.extend(admitted["signatures"])
        retained += size
        held.append(task)
    pairs: list[dict[str, Any]] = []
    undefined: Counter[str] = Counter()
    ineligible: Counter[str] = Counter()
    eligible = regression_measured = classification_measured = 0
    for right, b in enumerate(held):
        for left, a in enumerate(held[:right]):
            reasons = _ineligible_reasons(a, b)
            if reasons:
                ineligible.update(reasons)
                pairs.append(
                    {
                        "left": left,
                        "right": right,
                        "status": "INELIGIBLE",
                        "reasons": reasons,
                        "correlation": None,
                        "query_rows": None,
                    }
                )
                continue
            eligible += 1
            x = a.targets[a.query_indices].detach().cpu().numpy().astype(np.float64)
            y = b.targets[b.query_indices].detach().cpu().numpy().astype(np.float64)
            correlation = None
            disagreement = None
            reason = None
            if len(x) < (2 if a.task_type == "regression" else 1):
                reason = "insufficient-query-rows"
            elif a.task_type == "regression":
                correlation = _correlation(x, y)
                if correlation is None:
                    reason = "constant-target"
                else:
                    regression_measured += 1
            else:
                disagreement = int(np.count_nonzero(x != y))
                classification_measured += 1
            if reason:
                undefined[reason] += 1
            pairs.append(
                {
                    "left": left,
                    "right": right,
                    "query_rows": len(x),
                    "correlation": correlation,
                    "disagreement_count": disagreement,
                    "disagreement_fraction": None
                    if disagreement is None
                    else disagreement / len(x),
                    "status": "UNDEFINED" if reason else "MEASURED",
                    "reason": reason,
                }
            )
    return {
        "version": "observed-task-agreement-v1",
        "scope": "supplied tasks only; offline query-label audit, not a population estimate",
        "tasks": len(held),
        "candidate_pairs": len(pairs),
        "eligible_pairs": eligible,
        "ineligible_pairs": len(pairs) - eligible,
        "ineligible_reasons": dict(ineligible),
        "measured_pairs": eligible - sum(undefined.values()),
        "regression_measured_pairs": regression_measured,
        "classification_measured_pairs": classification_measured,
        "undefined_reasons": dict(undefined),
        "pairs": pairs,
        "signatures": signatures,
        "estimated_numeric_working_bytes": retained + 8 * largest,
        "mechanism_equivalence": "NOT_MEASURED",
        "downstream_benefit": "NOT_MEASURED",
    }
