"""Tensor output for training; immutable episode conversion for existing consumers."""

import json
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import torch

from r0.modules.episodes import Episode, Feature, Row, Target, TaskType
from r0.modules.priors.lib.missing_observation import ObservationTruth, validate_missing_observation
from r0.modules.priors.lib.training_features import TrainingFeature


@dataclass(frozen=True, slots=True)
class TrainingTask:
    source_task_id: str
    episode_id: str
    task_type: TaskType
    recipe_json: str
    mechanism_json: str
    inputs: torch.Tensor
    targets: torch.Tensor
    scores: torch.Tensor
    probabilities: torch.Tensor | None
    context_indices: torch.Tensor
    query_indices: torch.Tensor
    classes: tuple[str, ...]
    feature_schema: tuple[TrainingFeature, ...] = ()
    target_origin: str = "adapter-v1"
    missing_mask: torch.Tensor | None = None
    observation_truth: ObservationTruth | None = None

    def __post_init__(self) -> None:
        if (
            type(self.recipe_json) is str
            and '"outer_selection"' in self.recipe_json
            and "outer_selection" in json.loads(self.recipe_json)
        ):
            from r0.modules.priors.lib.outer_selection import unwrap_source_selection

            # The reconstructed task validates every tensor/schema and source invariant
            # after checking the selection envelope.
            unwrap_source_selection(self)
            return
        if self.target_origin not in ("adapter-v1", "native-variable-v1", "observed-target-v1"):
            raise ValueError("unsupported training target origin")
        if type(self.feature_schema) is not tuple or (
            self.feature_schema
            and (
                len(self.feature_schema) != self.inputs.shape[1]
                or any(type(f) is not TrainingFeature for f in self.feature_schema)
            )
        ):
            raise ValueError("typed training schema must match input columns")

        if self.target_origin == "native-variable-v1" and not self.feature_schema:
            raise ValueError("native task requires a declared feature schema")
        if self.missing_mask is not None and (
            self.missing_mask.dtype != torch.bool
            or self.missing_mask.shape != self.inputs.shape
            or self.missing_mask.device != self.inputs.device
            or not torch.equal(torch.isnan(self.inputs), self.missing_mask)
            or not bool(torch.all(torch.isfinite(self.inputs[~self.missing_mask])))
        ):
            raise ValueError("missing mask must exactly identify NaN input cells")
        for index, feature in enumerate(self.feature_schema):
            if feature.kind != "continuous":
                values = self.inputs[:, index]
                if self.missing_mask is not None:
                    values = values[~self.missing_mask[:, index]]
                valid = torch.isfinite(values) & (values == values.floor()) & (values >= 0)
                if feature.kind != "count":
                    valid &= values < len(feature.vocabulary)
                if not bool(torch.all(valid)):
                    raise ValueError(
                        "native feature codes disagree with declared vocabulary or count schema"
                    )
        if (
            self.target_origin in ("native-variable-v1", "observed-target-v1")
            and self.classes
            and (
                self.targets.dtype != torch.int64
                or not bool(torch.all((self.targets >= 0) & (self.targets < len(self.classes))))
            )
        ):
            raise ValueError("native targets require bounded int64 category codes")

        declared_observation = (
            json.loads(self.recipe_json).get("observation")
            if '"observation"' in self.recipe_json
            else None
        )
        if self.target_origin == "observed-target-v1" and (
            not isinstance(declared_observation, dict)
            or cast(dict[str, Any], declared_observation).get("version")
            not in (
                "r0-missing-observation-v5",
                "r0-missing-observation-v6",
                "r0-missing-observation-v7",
                "r0-missing-observation-v8",
                "r0-missing-observation-v9",
                "r0-missing-observation-v10",
                "r0-missing-observation-v11",
                "r0-observation-sequence-v1",
            )
        ):
            raise ValueError("observed target origin requires an observation record")
        if self.observation_truth is not None or (
            isinstance(declared_observation, dict)
            and cast(dict[str, Any], declared_observation).get("version")
            in (
                "r0-missing-observation-v1",
                "r0-missing-observation-v2",
                "r0-missing-observation-v3",
                "r0-missing-observation-v4",
                "r0-missing-observation-v5",
                "r0-missing-observation-v6",
                "r0-missing-observation-v7",
                "r0-missing-observation-v8",
                "r0-missing-observation-v9",
                "r0-missing-observation-v10",
                "r0-missing-observation-v11",
                "r0-observation-sequence-v1",
            )
        ):
            validate_missing_observation(self)

        if (
            self.observation_truth is None
            and '"probability-forest-request-r0-v1"' in self.recipe_json
        ):
            from r0.modules.priors.lib.probability_forest_output import (
                validate_probability_forest_task,
            )

            validate_probability_forest_task(self)

    def episode(self) -> Episode:
        """Materialize the existing immutable contract only when requested."""
        inputs = np.asarray(self.inputs.detach().cpu().numpy(), dtype=np.float64)
        schema = self.feature_schema or (TrainingFeature(),) * self.inputs.shape[1]
        missing = (
            np.asarray(self.missing_mask.detach().cpu().numpy(), dtype=np.bool_)
            if self.missing_mask is not None
            else np.zeros(inputs.shape, dtype=np.bool_)
        )
        if all(feature.kind == "continuous" for feature in schema):
            # Keep validation, but convert numeric buffers in C instead of
            # decoding a numpy scalar through Python for every cell.
            observed = inputs if self.missing_mask is None else inputs[~missing]
            if not bool(np.isfinite(observed).all()):
                raise ValueError("observed numeric feature must be finite")
            numeric_rows = inputs.tolist()
            if self.missing_mask is None:
                rows = tuple(Row(f"row-{i}", tuple(row)) for i, row in enumerate(numeric_rows))
            else:
                rows = tuple(
                    Row(
                        f"row-{i}",
                        tuple(
                            None if absent else value
                            for value, absent in zip(row, mask, strict=True)
                        ),
                    )
                    for i, (row, mask) in enumerate(
                        zip(numeric_rows, missing.tolist(), strict=True)
                    )
                )
        else:
            rows = tuple(
                Row(
                    f"row-{i}",
                    tuple(
                        None if missing[i, j] else f.decode(float(v))
                        for j, (f, v) in enumerate(zip(schema, row, strict=True))
                    ),
                )
                for i, row in enumerate(inputs)
            )
        values = np.asarray(self.targets.detach().cpu().numpy(), dtype=np.float64)
        targets: tuple[Target, ...] = (
            tuple(self.classes[int(v)] for v in values)
            if self.classes
            else tuple(float(v) for v in values)
        )
        context = [int(i) for i in np.asarray(self.context_indices.cpu().numpy(), dtype=np.int64)]
        queries = [int(i) for i in np.asarray(self.query_indices.cpu().numpy(), dtype=np.int64)]
        return Episode(
            self.source_task_id,
            self.episode_id,
            self.task_type,
            tuple(
                Feature(
                    f"x{i}",
                    feature.kind,
                    order=feature.vocabulary if feature.kind == "ordinal" else (),
                )
                for i, feature in enumerate(schema)
            ),
            tuple(rows[i] for i in context),
            tuple(targets[i] for i in context),
            tuple(rows[i] for i in queries),
            tuple(targets[i] for i in queries),
            self.classes,
            (
                "declared native variable vocabulary"
                if self.target_origin == "native-variable-v1"
                else "declared generation recipe"
            )
            if self.classes
            else None,
        )
