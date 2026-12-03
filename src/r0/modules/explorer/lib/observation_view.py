"""Bounded original-row observation views, separating predictor inputs from truth."""

import json
import math
from collections.abc import Sequence
from typing import Any

import torch

from r0.modules import priors as p


def _matrix(value: torch.Tensor, rows: list[int], columns: list[int]) -> list[list[float | None]]:
    selected = value.detach().cpu().reshape(len(value), -1)[rows][:, columns]
    if bool(torch.isinf(selected).any()):
        raise ValueError("observation view cannot expose infinite tensor values")
    return [[None if math.isnan(float(v)) else float(v) for v in row] for row in selected]


def _schema(task: p.TrainingTask, columns: list[int]) -> list[dict[str, Any]]:
    return [
        {
            "column": column,
            "declared": bool(task.feature_schema),
            "kind": task.feature_schema[column].kind if task.feature_schema else "continuous",
            "categories": list(task.feature_schema[column].vocabulary[:256])
            if task.feature_schema
            else [],
            "category_count": len(task.feature_schema[column].vocabulary)
            if task.feature_schema
            else 0,
            "categories_truncated": bool(
                task.feature_schema and len(task.feature_schema[column].vocabulary) > 256
            ),
        }
        for column in columns
    ]


def _metadata(value: Any) -> dict[str, Any]:
    size = len(json.dumps(value, allow_nan=False).encode())
    return (
        {"available": True, "value": value}
        if size <= 16_384
        else {
            "available": False,
            "reason": "Retained metadata exceeds the 16 KiB view limit; use the task archive.",
            "bytes": size,
            "fingerprint": p.record_fingerprint(value),
        }
    )


def inspect_observation_view(
    task: p.TrainingTask,
    indices: Sequence[int],
    *,
    column_start: int = 0,
    limits: p.CausalLimits | None = None,
) -> dict[str, Any]:
    """View up to 16 original rows and 32 columns; never invent unavailable stages.

    Source truth and intermediate stages are privileged diagnostics. Only final
    input buffers and context labels belong to the learner-visible section.
    Mask counts describe the complete final table, including after imputation;
    mask probabilities are not mislabeled as realized missingness rates.
    """
    if (
        not 1 <= len(indices) <= 16
        or any(type(i) is not int or not 0 <= i < len(task.inputs) for i in indices)
        or len(set(indices)) != len(indices)
        or type(column_start) is not int
        or not 0 <= column_start < task.inputs.shape[1]
        or (limits is not None and type(limits) is not p.CausalLimits)
    ):
        raise ValueError("observation view requires 1..16 unique original rows and a valid column")
    rows = list(indices)
    columns = list(range(column_start, min(column_start + 32, task.inputs.shape[1])))
    context = {int(i) for i in task.context_indices.detach().cpu()}
    values = _matrix(task.inputs, rows, columns)
    target_values = _matrix(task.targets, rows, [0])
    view: dict[str, Any] = {
        "version": "explorer-observation-view-v1",
        "source_task_id": task.source_task_id,
        "episode_id": task.episode_id,
        "task_type": task.task_type,
        "classes": list(task.classes),
        "rows": rows,
        "row_roles": ["context" if i in context else "query" for i in rows],
        "columns": columns,
        "total_rows": len(task.inputs),
        "total_columns": task.inputs.shape[1],
        "schema": _schema(task, columns),
        "learner_visible": {
            "available": True,
            "inputs": values,
            "context_targets": [
                value[0] if i in context else None
                for i, value in zip(rows, target_values, strict=True)
            ],
            "target_visibility": "Context labels only; query labels are privileged truth.",
        },
        "privileged": {
            "observed_targets": target_values,
            "source_scores": _matrix(task.scores, rows, list(range(min(32, task.scores.shape[1])))),
        },
        "clean_source": {"available": False, "reason": "No retained observation source."},
        "stages": [],
        "intermediate_tables": {"available": False, "reason": "No observation pipeline retained."},
        "mask": {"available": False, "reason": "No explicit observation mask retained."},
    }
    truth = task.observation_truth
    if truth is None:
        return view
    # Public restoration validates observation records, original-row buffers,
    # calibration/encoding custody and mask replay before exposing source values.
    source = p.restore_observation_source(task)
    record = json.loads(truth.record_json)
    view["provenance"] = {
        "observation_version": record["version"],
        "observation_seed": record["seed"],
        "record_fingerprint": p.record_fingerprint(record),
        "original_source_task_id": source.source_task_id,
        "original_episode_id": source.episode_id,
        "validation": "Retained observation replay validated; not a new source qualification.",
    }
    view["clean_source"] = {
        "available": True,
        "visibility": "privileged",
        "inputs": _matrix(source.inputs, rows, columns),
        "targets": _matrix(source.targets, rows, [0]),
        "schema": _schema(source, columns),
    }
    view["privileged"]["mask_probabilities"] = _matrix(truth.probabilities, rows, columns)
    view["privileged"]["driver"] = (
        {"available": False, "reason": "No target/latent mask driver was retained."}
        if truth.driver is None
        else {
            "available": True,
            "values": _matrix(truth.driver, rows, [0]),
            "provenance": record.get("driver_provenance", record.get("latent_provenance")),
        }
    )
    assert task.missing_mask is not None
    missing = task.missing_mask.detach().cpu()
    plans = (
        [
            stage["controls"]["plan"]
            for stage in record["sequence"]["stages"]
            if stage["kind"] == "mask"
        ]
        if record["version"] == "r0-observation-sequence-v1"
        else [record["plan"]]
    )
    view["mask"] = {
        "available": True,
        "plans": [_metadata(plan) for plan in plans],
        "selected_cells": [[bool(value) for value in row] for row in missing[rows][:, columns]],
        "final_missing_cells": int(missing.sum()),
        "total_cells": missing.numel(),
        "final_missing_fraction": float(missing.sum()) / missing.numel(),
        "counts_scope": "All final output cells, after any imputation; not initial mask draws.",
        "per_column": [
            {"column": c, "missing": int(missing[:, c].sum()), "rows": len(missing)}
            for c in columns
        ],
    }
    if record["version"] == "r0-observation-sequence-v1":
        view["stages"] = [
            {"index": i, "kind": stage["kind"], "retained_controls": _metadata(stage["controls"])}
            for i, stage in enumerate(record["sequence"]["stages"])
        ]
        try:
            graph = p.explain_generation(task, rows, column_start=column_start, limits=limits)
        except (ValueError, NotImplementedError) as error:
            view["intermediate_tables"] = {"available": False, "reason": str(error)}
        else:
            nodes = [node for node in graph["nodes"] if node["id"].startswith("observation-stage-")]
            view["intermediate_tables"] = {
                "available": True,
                "visibility": "privileged",
                "origin": "Validated original-row numeric observation trace.",
                "tables": [
                    {
                        "index": node["parameters"]["index"],
                        "kind": node["parameters"]["kind"],
                        "columns": node["column_indices"],
                        "inputs": node["values"],
                        "targets": node["parameters"]["targets"],
                        "schema_before": _metadata(node["parameters"]["schema_before"]),
                        "schema_after": _metadata(node["parameters"]["schema_after"]),
                    }
                    for node in nodes
                ],
            }
    else:
        view["stages"] = [
            {"kind": key, "retained_controls": _metadata(record[key])}
            for key in (
                "target_transform",
                "target_noise",
                "moments",
                "quantile",
                "measurement",
                "confounding",
                "query_shift",
                "encoding",
                "plan",
                "imputation",
            )
            if key in record
        ]
        view["intermediate_tables"] = {
            "available": False,
            "reason": "Clean/final buffers and receipts are retained; intermediate tables are not.",
        }
    return view
