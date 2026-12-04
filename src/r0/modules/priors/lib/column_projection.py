"""Explicit terminal projection with retained original observation buffers."""

import json
from dataclasses import dataclass

from r0.modules.priors.lib.training_task import TrainingTask


@dataclass(frozen=True, slots=True)
class ColumnProjectionPlan:
    columns: tuple[int, ...]
    version: str = "r0-column-projection-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "r0-column-projection-v1"
            or type(self.columns) is not tuple
            or not 1 <= len(self.columns) <= 256
            or any(type(c) is not int or not 0 <= c < 256 for c in self.columns)
            or len(set(self.columns)) != len(self.columns)
        ):
            raise ValueError("column projection requires bounded unique explicit indices")


def project_observation_columns(task: TrainingTask, columns: tuple[int, ...]) -> TrainingTask:
    """Append a terminal stage, replaying observation algebra without rebuilding its source."""
    from r0.modules.priors.lib.observation_sequence import (
        ColumnProjectionObservationStage,
        MaskObservationStage,
        ObservationSequence,
    )
    from r0.modules.priors.lib.observation_sequence_decoding import observation_sequence_from_dict
    from r0.modules.priors.lib.observation_sequence_output import (
        observe_sequence,
        restore_sequence_buffers,
        validate_observation_sequence,
    )

    if "quality_retry" in json.loads(task.recipe_json):
        raise ValueError("project the source before attaching quality custody")
    validate_observation_sequence(task)
    assert task.observation_truth is not None
    truth = task.observation_truth
    record = json.loads(truth.record_json)
    from r0.modules.priors.lib.causal_limits import CausalLimits
    from r0.modules.priors.lib.gp_column_decoding import gp_fields

    cap = CausalLimits(**gp_fields(record["sequence"]["limits"], CausalLimits))
    sequence = observation_sequence_from_dict(record["sequence"], limits=cap)
    source = restore_sequence_buffers(task)
    mask = next((s for s in sequence.stages if isinstance(s, MaskObservationStage)), None)
    latent = truth.driver if mask is not None and mask.plan.mode == "mnar-latent" else None
    return observe_sequence(
        source,
        ObservationSequence(
            (
                *sequence.stages,
                ColumnProjectionObservationStage(ColumnProjectionPlan(columns)),
            ),
            sequence.limits,
        ),
        seed=record["seed"],
        latent=latent,
        latent_provenance=record["latent_provenance"],
    )
