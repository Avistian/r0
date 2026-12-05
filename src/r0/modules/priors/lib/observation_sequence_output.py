"""Ordered observation transport, exact replay and original-buffer restoration."""

import hashlib
import json
from dataclasses import asdict, replace
from typing import Any, cast

import torch

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.gp_column_decoding import gp_fields
from r0.modules.priors.lib.missing_observation import ObservationTruth
from r0.modules.priors.lib.observation_envelope_admission import observation_metadata_cost
from r0.modules.priors.lib.observation_sequence import (
    ConfoundingObservationStage,
    KumoRelabelObservationStage,
    MaskObservationStage,
    ObservationSequence,
    SubgroupObservationStage,
    TargetNoiseObservationStage,
    TargetTransformObservationStage,
)
from r0.modules.priors.lib.observation_sequence_decoding import (
    observation_sequence_from_dict,
    observation_sequence_record,
)
from r0.modules.priors.lib.observation_sequence_evaluation import evaluate_observation_sequence
from r0.modules.priors.lib.representatives import encode, record_fingerprint
from r0.modules.priors.lib.training_features import TrainingFeature
from r0.modules.priors.lib.training_task import TrainingTask

_VERSION = "r0-observation-sequence-v1"
_FIELDS = {
    "version",
    "sequence",
    "seed",
    "source_task_id",
    "episode_id",
    "source_schema",
    "source_target_origin",
    "source_binding",
    "latent_provenance",
    "stages",
}


def source_binding(task: TrainingTask) -> str:
    digest = hashlib.sha256(
        encode(
            (
                task.source_task_id,
                task.episode_id,
                task.task_type,
                task.classes,
                task.target_origin,
                [asdict(s) for s in task.feature_schema],
                json.loads(task.recipe_json),
                json.loads(task.mechanism_json),
            )
        ).encode()
    )
    for value in (
        task.inputs,
        task.targets,
        task.probabilities,
        task.scores,
        task.context_indices,
        task.query_indices,
    ):
        if value is None:
            digest.update(b"none")
        else:
            digest.update(str((value.dtype, tuple(value.shape))).encode())
            digest.update(value.detach().contiguous().numpy().tobytes())
    return digest.hexdigest()


def sequence_identities(record: dict[str, Any]) -> tuple[str, str]:
    identity = record_fingerprint(record)
    return "observed-sequence-" + identity, "observed-sequence-" + record_fingerprint(
        (identity, record["episode_id"])
    )


def restore_sequence_buffers(task: TrainingTask) -> TrainingTask:
    truth = task.observation_truth
    if type(truth) is not ObservationTruth or truth.source_targets is None:
        raise ValueError("ordered observation requires original targets and inputs")
    record = json.loads(truth.record_json)
    if (
        type(record) is not dict
        or set(cast(dict[str, Any], record)) != _FIELDS
        or record["version"] != _VERSION
    ):
        raise ValueError("ordered observation envelope fields differ")
    record = cast(dict[str, Any], record)
    raw_schema = record["source_schema"]
    if type(raw_schema) is not list or len(cast(list[Any], raw_schema)) > 256:
        raise ValueError("ordered observation source schema exceeds limit")
    schema: list[TrainingFeature] = []
    for raw in cast(list[Any], raw_schema):
        values = gp_fields(raw, TrainingFeature)
        if type(values["vocabulary"]) not in (list, tuple):
            raise ValueError("source vocabulary must be an array")
        values["vocabulary"] = tuple(values["vocabulary"])
        schema.append(TrainingFeature(**values))
    source = json.loads(task.recipe_json)
    source.pop("observation", None)
    source.pop("quality_retry", None)  # Bound separately by the generation request.
    # Family sampling is an outer transport receipt attached after observation.
    # Generation authenticates it against the complete effective source request;
    # it is not part of the source buffers/metadata bound by this observation.
    source.pop("family_sampling", None)
    return replace(
        task,
        inputs=truth.raw_inputs.clone(),
        targets=truth.source_targets.clone(),
        probabilities=None
        if truth.source_probabilities is None
        else truth.source_probabilities.clone(),
        feature_schema=tuple(schema),
        target_origin=record["source_target_origin"],
        source_task_id=record["source_task_id"],
        episode_id=record["episode_id"],
        missing_mask=None,
        observation_truth=None,
        recipe_json=encode(source),
    )


def _record(
    source: TrainingTask,
    sequence: ObservationSequence,
    seed: int,
    latent_provenance: str | None,
    receipts: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "version": _VERSION,
        "sequence": observation_sequence_record(sequence),
        "seed": seed,
        "source_task_id": source.source_task_id,
        "episode_id": source.episode_id,
        "source_schema": [asdict(s) for s in source.feature_schema],
        "source_target_origin": source.target_origin,
        "source_binding": source_binding(source),
        "latent_provenance": latent_provenance,
        "stages": receipts,
    }


def _mask_driver(
    source: TrainingTask,
    receipts: list[dict[str, Any]],
    mask: MaskObservationStage | None,
    latent: torch.Tensor | None,
):
    if mask is None or mask.plan.mode != "mnar-target":
        return latent
    for receipt in receipts:
        if receipt["kind"] == "mask" and "target_driver_values" in receipt["fit"]:
            return torch.tensor(receipt["fit"]["target_driver_values"], dtype=torch.float64)
    return source.targets.to(torch.float64)


def observe_sequence(
    task: TrainingTask,
    sequence: ObservationSequence,
    *,
    seed: int,
    latent: torch.Tensor | None = None,
    latent_provenance: str | None = None,
) -> TrainingTask:
    if type(sequence) is not ObservationSequence:
        raise ValueError("ordered observation requires exact frozen sequence")
    source = json.loads(task.recipe_json)
    if (
        "observation" in source
        or task.observation_truth is not None
        or task.missing_mask is not None
    ):
        raise ValueError("nested observation is unsupported; author one ordered sequence")
    state, receipts = evaluate_observation_sequence(
        task,
        sequence,
        seed=seed,
        source_seed=source["seed"],
        task_id=source["task_id"],
        latent=latent,
        latent_provenance=latent_provenance,
    )
    record = _record(task, sequence, seed, latent_provenance, receipts)
    observation_metadata_cost(record, sequence.limits)
    mask = next((s for s in sequence.stages if isinstance(s, MaskObservationStage)), None)
    driver = _mask_driver(task, receipts, mask, latent)
    truth = ObservationTruth(
        task.inputs.clone(),
        state.mask_probabilities,
        None if driver is None else driver.clone(),
        encode(record),
        task.targets.clone(),
        None if task.probabilities is None else task.probabilities.clone(),
    )
    changed = any(
        isinstance(
            s,
            (
                ConfoundingObservationStage,
                SubgroupObservationStage,
                KumoRelabelObservationStage,
                TargetNoiseObservationStage,
                TargetTransformObservationStage,
            ),
        )
        for s in sequence.stages
    )
    source_id, episode_id = sequence_identities(record)
    return replace(
        task,
        inputs=state.inputs,
        targets=state.targets,
        probabilities=state.probabilities,
        feature_schema=state.schema,
        missing_mask=state.mask,
        observation_truth=truth,
        target_origin="observed-target-v1" if changed else task.target_origin,
        source_task_id=source_id,
        episode_id=episode_id,
        recipe_json=encode({**source, "observation": record}),
    )


def _equal(actual: torch.Tensor | None, expected: torch.Tensor | None) -> bool:
    if actual is None or expected is None:
        return actual is expected
    return (
        type(actual) is torch.Tensor
        and actual.dtype == expected.dtype
        and actual.device == expected.device
        and actual.layout == expected.layout
        and actual.shape == expected.shape
        and bool(torch.all((actual == expected) | (torch.isnan(actual) & torch.isnan(expected))))
    )


def validate_observation_sequence(
    task: TrainingTask, *, limits: CausalLimits | None = None
) -> None:
    truth = task.observation_truth
    if type(truth) is not ObservationTruth or task.missing_mask is None:
        raise ValueError("ordered observation requires privileged truth and mask")
    record = json.loads(truth.record_json)
    if (
        type(record) is not dict
        or set(cast(dict[str, Any], record)) != _FIELDS
        or record["version"] != _VERSION
    ):
        raise ValueError("ordered observation record fields differ")
    record = cast(dict[str, Any], record)
    cap = CausalLimits(**gp_fields(record["sequence"]["limits"], CausalLimits))
    observation_metadata_cost(record, limits or cap)
    sequence = observation_sequence_from_dict(record["sequence"], limits=limits or cap)
    rows, width = task.inputs.shape
    if not 2 <= rows <= 20000 or not 1 <= width <= 256:
        raise ValueError("ordered observation source dimensions exceed limits")
    if (
        truth.raw_inputs.ndim != 2
        or truth.raw_inputs.shape[0] != rows
        or not width <= truth.raw_inputs.shape[1] <= 256
        or truth.raw_inputs.dtype != torch.float64
        or truth.raw_inputs.device.type != "cpu"
        or truth.raw_inputs.layout != torch.strided
        or truth.source_targets is None
        or truth.source_targets.shape != (rows,)
        or truth.source_targets.device.type != "cpu"
        or truth.source_targets.layout != torch.strided
        or (
            truth.source_probabilities is not None
            and (
                truth.source_probabilities.shape != (rows, len(task.classes))
                or truth.source_probabilities.dtype != torch.float64
                or truth.source_probabilities.device.type != "cpu"
            )
        )
        or 512 * truth.raw_inputs.numel() * len(sequence.stages) + 131072
        > sequence.limits.working_bytes
    ):
        raise ValueError("ordered observation source buffers or workspace differ")
    source = restore_sequence_buffers(task)
    source_record = json.loads(source.recipe_json)
    if source_binding(source) != record["source_binding"]:
        raise ValueError("ordered observation source buffers or metadata differ")
    mask = next((s for s in sequence.stages if isinstance(s, MaskObservationStage)), None)
    latent = truth.driver if mask is not None and mask.plan.mode == "mnar-latent" else None
    state, receipts = evaluate_observation_sequence(
        source,
        sequence,
        seed=record["seed"],
        source_seed=source_record["seed"],
        task_id=source_record["task_id"],
        latent=latent,
        latent_provenance=record["latent_provenance"],
    )
    if not _equal(truth.driver, _mask_driver(source, receipts, mask, latent)):
        raise ValueError("ordered observation mask driver differs")
    expected = _record(source, sequence, record["seed"], record["latent_provenance"], receipts)
    if (
        encode(expected) != encode(record)
        or encode(json.loads(task.recipe_json).get("observation")) != encode(record)
        or sequence_identities(record) != (task.source_task_id, task.episode_id)
    ):
        raise ValueError("ordered observation receipts, order or identity differ")
    changed = any(
        isinstance(
            s,
            (
                ConfoundingObservationStage,
                SubgroupObservationStage,
                KumoRelabelObservationStage,
                TargetNoiseObservationStage,
                TargetTransformObservationStage,
            ),
        )
        for s in sequence.stages
    )
    if (
        task.feature_schema != state.schema
        or task.target_origin != ("observed-target-v1" if changed else source.target_origin)
        or not all(
            (
                _equal(task.inputs, state.inputs),
                _equal(task.targets, state.targets),
                _equal(task.probabilities, state.probabilities),
                _equal(task.missing_mask, state.mask),
                _equal(truth.probabilities, state.mask_probabilities),
            )
        )
    ):
        raise ValueError("ordered observation output tensors or schema differ")
