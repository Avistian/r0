"""Read-only bounded observation alternatives on one validated retained source."""

import json
from collections.abc import Sequence
from dataclasses import asdict
from typing import Any

import torch

from r0.modules import priors as p


def observation_compare_draft(task: p.TrainingTask) -> dict[str, Any]:
    """Offer the retained ordered pipeline, or an explicitly mask-only alternative."""
    record: dict[str, Any] = (
        {} if task.observation_truth is None else json.loads(task.observation_truth.record_json)
    )
    ordered = record.get("version") == "r0-observation-sequence-v1"
    return {
        "document": record["sequence"]
        if ordered
        else record.get("plan", asdict(p.MissingnessPlan("mcar", (0,), probability=0.25))),
        "seed": str(record.get("seed", 0)),
        "notice": "Retained ordered pipeline; edit explicit controls."
        if ordered
        else (
            "Mask-only alternative on the clean source. "
            "Other original observation stages are not copied."
        ),
    }


def _matrix(value: torch.Tensor, rows: list[int], columns: list[int]) -> list[list[float | None]]:
    return [[None if torch.isnan(v) else float(v) for v in row] for row in value[rows][:, columns]]


def _projection(task: p.TrainingTask) -> bool:
    if task.observation_truth is None:
        return False
    record = json.loads(task.observation_truth.record_json)
    return any(
        s["kind"] == "column-projection" for s in record.get("sequence", {}).get("stages", [])
    )


def _table(
    task: p.TrainingTask, source: p.TrainingTask, rows: list[int], start: int
) -> dict[str, Any]:
    columns = list(range(start, min(start + 32, task.inputs.shape[1])))
    context = {int(i) for i in task.context_indices}
    aligned = (
        task.inputs.shape == source.inputs.shape
        and task.feature_schema == source.feature_schema
        and not _projection(task)
    )
    counts: list[dict[str, Any]] = []
    for c in range(task.inputs.shape[1]):
        values = task.inputs[:, c]
        finite = torch.isfinite(values)
        counts.append(
            {
                "column": c,
                "rows": len(values),
                "missing": int(torch.isnan(values).sum()),
                "finite_changed": int((finite & (values != source.inputs[:, c])).sum())
                if aligned
                else None,
                "finite_comparable": int(finite.sum()) if aligned else None,
            }
        )
    return {
        "episode_id": task.episode_id,
        "columns": columns,
        "total_columns": task.inputs.shape[1],
        "inputs": _matrix(task.inputs, rows, columns),
        "context_targets": [float(task.targets[i]) if i in context else None for i in rows],
        "schema": [asdict(feature) for feature in task.feature_schema],
        "counts": counts,
        "clean_comparison_available": aligned,
        "clean_comparison_notice": "Same source column positions and declared feature schema."
        if aligned
        else (
            "Changed-value comparison unavailable: projection, shape or feature schema differs. "
            "Tables are separate."
        ),
    }


def _validated_source(task: p.TrainingTask, limits: p.CausalLimits) -> p.TrainingTask:
    if task.observation_truth is not None:
        return p.restore_observation_source(task)
    record = json.loads(task.recipe_json)
    if "observation" in record or task.missing_mask is not None:
        raise ValueError("Observation comparison requires retained observation truth")
    recipe = p.recipe_from_dict(record["recipe"], limits=limits)
    expected = p.generate_task(recipe, seed=record["seed"], task_id=record["task_id"])
    for key in (
        "source_task_id",
        "episode_id",
        "task_type",
        "classes",
        "feature_schema",
        "target_origin",
        "mechanism_json",
    ):
        if getattr(task, key) != getattr(expected, key):
            raise ValueError(
                "Observation source identity/schema differs from complete frozen replay"
            )
    for key in (
        "inputs",
        "targets",
        "scores",
        "probabilities",
        "context_indices",
        "query_indices",
    ):
        actual, wanted = getattr(task, key), getattr(expected, key)
        if actual is None or wanted is None:
            if actual is not wanted:
                raise ValueError("Observation source output differs from complete frozen replay")
        elif actual.dtype != wanted.dtype or not torch.equal(actual.cpu(), wanted.cpu()):
            raise ValueError("Observation source tensors differ from complete frozen replay")
    return task


def compare_observation_view(
    task: p.TrainingTask,
    document: dict[str, Any],
    indices: Sequence[int],
    *,
    seed: int,
    column_start: int = 0,
    limits: p.CausalLimits | None = None,
) -> dict[str, Any]:
    """Compare a declared alternative; counts describe distortion, not information benefit.

    At most 2048 rows, 64 input features, 16 displayed original rows, 32 displayed
    columns and 16 stages. All source rows are retained; no sampling or filtering.
    This synchronous helper has no wall-clock timeout; geometry limits bound inputs.
    """
    if (
        task.inputs.device.type != "cpu"
        or len(task.inputs) > 2048
        or task.inputs.shape[1] > 64
        or not 1 <= len(indices) <= 16
        or len(set(indices)) != len(indices)
        or any(type(i) is not int or not 0 <= i < len(task.inputs) for i in indices)
        or type(column_start) is not int
        or not 0 <= column_start < task.inputs.shape[1]
        or type(seed) is not int
        or not 0 <= seed < 2**63
    ):
        raise ValueError(
            "Observation comparison requires CPU tables <=2048 rows/64 features, "
            "1..16 unique original rows, valid column and seed"
        )
    if limits is not None and type(limits) is not p.CausalLimits:
        raise ValueError("Observation comparison limits must be CausalLimits")
    limits = p.CausalLimits() if limits is None else limits
    if type(document) is not dict:
        raise ValueError("Observation comparison requires a JSON object of public controls")
    if len(json.dumps(document, allow_nan=False)) > 65536:
        raise ValueError("Observation comparison controls exceed 64 KiB")
    source = _validated_source(task, limits)
    if source.inputs.shape[1] > 64 or not bool(torch.isfinite(source.inputs).all()):
        raise ValueError("Comparison requires a finite complete source with at most 64 features")
    if "stages" in document:
        if len(document["stages"]) > 16:
            raise ValueError("Observation comparison permits at most 16 declared stages")
        sequence = p.observation_sequence_from_dict(document, limits=limits)
        needs_latent = any(
            isinstance(stage, p.MaskObservationStage) and stage.plan.mode == "mnar-latent"
            for stage in sequence.stages
        )
        plan = None
    else:
        plan = p.missingness_plan_from_dict(document)
        sequence = None
        needs_latent = plan.mode == "mnar-latent"
    latent = None
    provenance = None
    if needs_latent:
        truth = task.observation_truth
        if truth is not None:
            record = json.loads(truth.record_json)
            provenance = record.get("latent_provenance", record.get("driver_provenance"))
            plans = [
                s["controls"]["plan"]
                for s in record.get("sequence", {}).get("stages", [])
                if s["kind"] == "mask"
            ]
            if "plan" in record:
                plans.append(record["plan"])
            if any(value["mode"] == "mnar-latent" for value in plans):
                latent = truth.driver
        if latent is None or not provenance:
            raise ValueError(
                "MNAR-latent alternative requires a retained validated latent driver and provenance"
            )
    if sequence is not None:
        alternative = p.observe_sequence(
            source, sequence, seed=seed, latent=latent, latent_provenance=provenance
        )
    else:
        assert plan is not None
        alternative = p.observe_missingness(
            source, plan, seed=seed, latent=latent, latent_provenance=provenance, limits=limits
        )
    if (
        alternative.inputs.shape[1] > 64
        or len(alternative.inputs) != len(source.inputs)
        or not torch.equal(alternative.context_indices, source.context_indices)
        or not torch.equal(alternative.query_indices, source.query_indices)
    ):
        raise ValueError(
            "Alternative exceeds feature bound or changes original row/split identities"
        )
    rows = list(indices)
    clean_columns = list(range(column_start, min(column_start + 32, source.inputs.shape[1])))
    return {
        "version": "explorer-observation-compare-v1",
        "episode_id": task.episode_id,
        "source_episode_id": source.episode_id,
        "rows": rows,
        "row_roles": [
            "context" if i in {int(i) for i in source.context_indices} else "query" for i in rows
        ],
        "seed": str(seed),
        "document": document,
        "rng_notice": (
            "Same validated source and explicit observation seed. "
            "Different controls/stages can consume different auxiliary draws; "
            "common random numbers are not guaranteed."
        ),
        "counts_notice": (
            "All original rows per feature. Missing counts final NaNs; "
            "finite changed counts compare finite final cells to clean values "
            "only where schema/column identity agrees. Observable distortion, "
            "not mutual information or training usefulness."
        ),
        "before": _table(task, source, rows, column_start),
        "after": _table(alternative, source, rows, column_start),
        "privileged": {
            "visibility": "Diagnostic only, not training input",
            "clean_columns": clean_columns,
            "clean_inputs": _matrix(source.inputs, rows, clean_columns),
            "clean_targets": [float(source.targets[i]) for i in rows],
            "latent_driver_reused": needs_latent,
        },
        "active_task_changed": False,
    }
