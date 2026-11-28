"""Missingness observation tasks with privileged raw-value and draw custody."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.measurement_observation import (
    measure_observation,
    measurement_stages_from_dict,
)
from r0.modules.priors.lib.measurement_pipeline import MeasurementStage
from r0.modules.priors.lib.missingness import (
    MissingnessPlan,
    draw_missingness,
    missingness_plan_from_dict,
    missingness_plan_record,
)
from r0.modules.priors.lib.observation_encoding import (
    ColumnEncoding,
    column_encodings_from_dict,
    encode_observation_columns,
)
from r0.modules.priors.lib.quantile_observation import (
    QuantileColumnSpec,
    quantile_observation,
    quantile_specs_from_dict,
)
from r0.modules.priors.lib.representatives import encode, record_fingerprint
from r0.modules.priors.lib.target_noise import TargetNoisePlan
from r0.modules.priors.lib.target_noise_observation import (
    observe_targets,
    validate_target_observation,
)
from r0.modules.priors.lib.target_transform import TargetTransformPlan
from r0.modules.priors.lib.target_transform_observation import transform_observed_targets
from r0.modules.priors.lib.training_features import TrainingFeature

if TYPE_CHECKING:
    from r0.modules.priors.lib.training_task import TrainingTask

_DEFAULT = CausalLimits()


@dataclass(frozen=True, slots=True)
class ObservationTruth:
    raw_inputs: torch.Tensor
    probabilities: torch.Tensor
    driver: torch.Tensor | None
    record_json: str
    source_targets: torch.Tensor | None = None
    source_probabilities: torch.Tensor | None = None


def _rng(seed: int, source: dict[str, Any]) -> np.random.Generator:
    keys = (seed, source["seed"], source["task_id"])
    if any(type(v) is not int or not 0 <= v < 2**63 for v in keys):
        raise ValueError("observation identities require exact nonnegative integers")
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([0x4F425356, *keys])))


def _identities(record: dict[str, Any]) -> tuple[str, str]:
    if "target_transform" in record:
        base_source, base_episode = _identities(
            {k: v for k, v in record.items() if k != "target_transform"}
        )
        source = record_fingerprint((base_source, record["target_transform"]))
        return "observed-" + source, "observed-" + record_fingerprint((base_episode, source))
    if "target_noise" in record:
        base_source, base_episode = _identities(
            {k: v for k, v in record.items() if k != "target_noise"}
        )
        source = record_fingerprint((base_source, record["target_noise"]))
        return "observed-" + source, "observed-" + record_fingerprint((base_episode, source))
    if "encoding" in record:
        source = record_fingerprint(
            (
                record["source_task_id"],
                record["plan"],
                record["seed"],
                record.get("measurement"),
                record["encoding"],
            )
        )
        episode = record_fingerprint((record["episode_id"], source, record["binding"]))
        return "observed-" + source, "observed-" + episode
    if "measurement" in record:
        source = record_fingerprint(
            (
                record["source_task_id"],
                record["plan"],
                record["seed"],
                record["measurement"]["stages"],
            )
        )
        episode = record_fingerprint(
            (record["episode_id"], source, record["binding"], record["measurement"]["binding"])
        )
        return "observed-" + source, "observed-" + episode
    source = record_fingerprint((record["source_task_id"], record["plan"], record["seed"]))
    episode = record_fingerprint((record["episode_id"], source, record["binding"]))
    return "observed-" + source, "observed-" + episode


def observe_missingness(
    task: TrainingTask,
    plan: MissingnessPlan,
    *,
    seed: int,
    measurements: tuple[MeasurementStage, ...] = (),
    encodings: tuple[ColumnEncoding, ...] = (),
    quantiles: tuple[QuantileColumnSpec, ...] = (),
    target_noise: TargetNoisePlan | None = None,
    target_transform: TargetTransformPlan | None = None,
    latent: torch.Tensor | None = None,
    latent_provenance: str | None = None,
    limits: CausalLimits = _DEFAULT,
) -> TrainingTask:
    """Apply one declared mask stage; retain all source values outside predictor arrays.

    Target-driven masks use the original numeric target encoding. A latent driver
    requires explicit provenance; already-observed tasks reject.
    """
    if task.missing_mask is not None or task.observation_truth is not None:
        raise ValueError("missingness observation requires a complete unmasked source task")
    if task.inputs.device.type != "cpu" or task.inputs.dtype != torch.float64:
        raise ValueError("missingness observation currently requires CPU float64 inputs")
    if plan.mode == "mnar-latent":
        if (
            latent is None
            or latent.device.type != "cpu"
            or latent.dtype != torch.float64
            or type(latent_provenance) is not str
            or not latent_provenance.strip()
        ):
            raise ValueError("latent mask requires a CPU float64 driver and explicit provenance")
    elif latent is not None or latent_provenance is not None:
        raise ValueError("unused latent mask driver or provenance")
    source = json.loads(task.recipe_json)
    if "observation" in source:
        raise ValueError("source already carries observation metadata")
    driver = task.targets.to(torch.float64).clone() if plan.mode == "mnar-target" else latent
    if type(measurements) is not tuple:
        raise ValueError("observation measurements must be an immutable tuple")
    measured = task.inputs
    quantile_record = None
    if type(quantiles) is not tuple:
        raise ValueError("quantile specifications must be immutable")
    if quantiles:
        measured, quantile_record = quantile_observation(
            quantiles, measured, task.context_indices, task.feature_schema, limits
        )
    measurement_record = None
    if measurements:
        measured, measurement_record = measure_observation(
            measurements, measured, task.feature_schema, seed=seed, source=source, limits=limits
        )
    if type(encodings) is not tuple:
        raise ValueError("observation encodings must be an immutable tuple")
    output_schema = task.feature_schema
    encoding_record = None
    if encodings:
        encoded = encode_observation_columns(
            encodings,
            np.asarray(measured.detach().numpy(), dtype=np.float64),
            schema=task.feature_schema,
            limits=limits,
        )
        measured = torch.tensor(encoded.values)
        output_schema = encoded.schema
        encoding_record = {
            "encodings": [asdict(e) for e in encodings],
            "binding": encoded.binding,
            "source_schema": [asdict(f) for f in task.feature_schema],
        }
    if plan.censoring is not None:
        plan.censoring.validate_schema(
            output_schema or (TrainingFeature(),) * task.inputs.shape[1], plan.columns
        )
    raw = np.asarray(measured.detach().numpy(), dtype=np.float64)
    values = None if driver is None else np.asarray(driver.detach().numpy(), dtype=np.float64)
    sampled = draw_missingness(
        plan,
        raw,
        rng=_rng(seed, source),
        limits=limits,
        target=values if plan.mode == "mnar-target" else None,
        latent=values if plan.mode == "mnar-latent" else None,
    )
    record = {
        "version": "r0-missing-observation-v1",
        "plan": missingness_plan_record(plan),
        "seed": seed,
        "binding": sampled.binding,
        "initial": asdict(sampled.initial),
        "final": asdict(sampled.final),
        "limits": asdict(limits),
        "source_task_id": task.source_task_id,
        "episode_id": task.episode_id,
        "driver_provenance": "original numeric target encoding"
        if plan.mode == "mnar-target"
        else latent_provenance,
    }
    if measurement_record is not None:
        record["version"] = "r0-missing-observation-v2"
        record["measurement"] = measurement_record
    if encoding_record is not None:
        record["version"] = "r0-missing-observation-v3"
        record["encoding"] = encoding_record
    if quantile_record is not None:
        record["version"] = "r0-missing-observation-v4"
        record["quantile"] = quantile_record
    targets, probabilities = task.targets, task.probabilities
    target_changed = target_noise is not None or target_transform is not None
    if target_transform is not None:
        targets, record["target_transform"] = transform_observed_targets(
            target_transform,
            targets,
            task_type=task.task_type,
            limits=limits,
            source_origin=task.target_origin,
            feature_width=task.inputs.shape[1],
        )
    if target_noise is not None:
        targets, probabilities, target_record = observe_targets(
            target_noise,
            targets,
            probabilities,
            classes=len(task.classes),
            seed=seed,
            source=source,
            limits=limits,
            source_origin=task.target_origin,
            feature_width=task.inputs.shape[1],
        )
        record["version"] = "r0-missing-observation-v5"
        record["target_noise"] = target_record
    if target_transform is not None:
        record["version"] = "r0-missing-observation-v6"
    truth = ObservationTruth(
        task.inputs.clone(),
        torch.tensor(sampled.probabilities),
        None if driver is None else driver.clone(),
        encode(record),
        task.targets.clone() if target_changed else None,
        task.probabilities.clone() if target_changed and task.probabilities is not None else None,
    )
    mask = torch.tensor(sampled.mask)
    inputs = measured.clone()
    inputs[mask] = float("nan")
    source_id, episode_id = _identities(record)
    return replace(
        task,
        inputs=inputs,
        targets=targets,
        probabilities=probabilities,
        target_origin="observed-target-v1" if target_changed else task.target_origin,
        feature_schema=output_schema,
        missing_mask=mask,
        observation_truth=truth,
        source_task_id=source_id,
        episode_id=episode_id,
        recipe_json=encode({**source, "observation": record}),
    )


def validate_missing_observation(task: TrainingTask) -> None:
    """Check stored inputs, probabilities, drivers, identities and draw replay.

    This verifies the observation layer against retained source values. Re-running
    the underlying generator is a separate source-replay check.
    """
    truth = task.observation_truth
    if type(truth) is not ObservationTruth or task.missing_mask is None:
        raise ValueError("observation task requires privileged truth and explicit mask")
    raw = truth.raw_inputs
    if (
        raw.device.type != "cpu"
        or raw.dtype != torch.float64
        or raw.shape != task.inputs.shape
        or task.inputs.device.type != "cpu"
        or truth.probabilities.dtype != torch.float64
        or truth.probabilities.shape != raw.shape
        or truth.probabilities.device.type != "cpu"
    ):
        raise ValueError("observation truth geometry or device differs")
    record = json.loads(truth.record_json)
    expected_fields = {
        "version",
        "plan",
        "seed",
        "binding",
        "initial",
        "final",
        "limits",
        "source_task_id",
        "episode_id",
        "driver_provenance",
    }
    if record.get("version") == "r0-missing-observation-v2" or (
        record.get("version")
        in (
            "r0-missing-observation-v3",
            "r0-missing-observation-v4",
            "r0-missing-observation-v5",
            "r0-missing-observation-v6",
        )
        and "measurement" in record
    ):
        expected_fields.add("measurement")
    if record.get("version") == "r0-missing-observation-v3" or (
        record.get("version")
        in ("r0-missing-observation-v4", "r0-missing-observation-v5", "r0-missing-observation-v6")
        and "encoding" in record
    ):
        expected_fields.add("encoding")
    if record.get("version") == "r0-missing-observation-v4" or (
        record.get("version") in ("r0-missing-observation-v5", "r0-missing-observation-v6")
        and "quantile" in record
    ):
        expected_fields.add("quantile")
    if record.get("version") == "r0-missing-observation-v5" or (
        record.get("version") == "r0-missing-observation-v6" and "target_noise" in record
    ):
        expected_fields.add("target_noise")
    if record.get("version") == "r0-missing-observation-v6":
        expected_fields.add("target_transform")
    source = json.loads(task.recipe_json)
    if (
        set(record) != expected_fields
        or record["version"]
        not in (
            "r0-missing-observation-v1",
            "r0-missing-observation-v2",
            "r0-missing-observation-v3",
            "r0-missing-observation-v4",
            "r0-missing-observation-v5",
            "r0-missing-observation-v6",
        )
        or encode(source.get("observation")) != encode(record)
        or _identities(record) != (task.source_task_id, task.episode_id)
    ):
        raise ValueError("observation metadata or identity differs")
    validate_target_observation(task, record, source)
    source_schema = task.feature_schema
    if "encoding" in record:
        source_schema = _source_schema(record)
    measured = raw
    if "quantile" in record:
        measured, expected_quantile = quantile_observation(
            quantile_specs_from_dict(record["quantile"]["specs"]),
            raw,
            task.context_indices,
            source_schema,
            CausalLimits(**record["limits"]),
        )
        if encode(expected_quantile) != encode(record["quantile"]):
            raise ValueError("quantile receipt differs from retained context replay")
    if "measurement" in record:
        measured, expected_measurement = measure_observation(
            measurement_stages_from_dict(record["measurement"]["stages"]),
            measured,
            source_schema,
            seed=record["seed"],
            source=source,
            limits=CausalLimits(**record["limits"]),
        )
        if encode(expected_measurement) != encode(record["measurement"]):
            raise ValueError("measurement receipt differs from retained replay")
    if "encoding" in record:
        encoded = encode_observation_columns(
            column_encodings_from_dict(record["encoding"]["encodings"]),
            np.asarray(measured.detach().numpy(), dtype=np.float64),
            schema=source_schema,
            limits=CausalLimits(**record["limits"]),
        )
        expected_encoding = {
            "encodings": [asdict(e) for e in encoded.encodings],
            "binding": encoded.binding,
            "source_schema": [asdict(f) for f in source_schema],
        }
        if (
            encode(expected_encoding) != encode(record["encoding"])
            or encoded.schema != task.feature_schema
        ):
            raise ValueError("encoding receipt or output schema differs from retained replay")
        measured = torch.tensor(encoded.values)
    plan = missingness_plan_from_dict(record["plan"])
    if plan.censoring is not None:
        plan.censoring.validate_schema(
            task.feature_schema or (TrainingFeature(),) * task.inputs.shape[1], plan.columns
        )
    driver = truth.driver
    if plan.mode == "mnar-target":
        if (
            driver is None
            or not torch.equal(
                driver,
                (truth.source_targets if truth.source_targets is not None else task.targets).to(
                    torch.float64
                ),
            )
            or record["driver_provenance"] != "original numeric target encoding"
        ):
            raise ValueError("target mask driver differs from retained targets")
    elif plan.mode == "mnar-latent":
        if type(record["driver_provenance"]) is not str or not record["driver_provenance"].strip():
            raise ValueError("latent mask driver needs provenance")
    elif driver is not None or record["driver_provenance"] is not None:
        raise ValueError("unexpected privileged observation driver")
    if driver is not None and (driver.device.type != "cpu" or driver.dtype != torch.float64):
        raise ValueError("observation driver must be CPU float64")
    values = None if driver is None else np.asarray(driver.detach().numpy(), dtype=np.float64)
    sampled = draw_missingness(
        plan,
        np.asarray(measured.detach().numpy(), dtype=np.float64),
        rng=_rng(record["seed"], source),
        limits=CausalLimits(**record["limits"]),
        target=values if plan.mode == "mnar-target" else None,
        latent=values if plan.mode == "mnar-latent" else None,
    )
    if (
        sampled.binding != record["binding"]
        or encode(asdict(sampled.initial)) != encode(record["initial"])
        or encode(asdict(sampled.final)) != encode(record["final"])
        or not torch.equal(torch.tensor(sampled.mask), task.missing_mask)
        or not torch.equal(torch.tensor(sampled.probabilities), truth.probabilities)
        or not torch.equal(task.inputs[~task.missing_mask], measured[~task.missing_mask])
    ):
        raise ValueError("observation values or mask differ from retained replay")


def restore_observation_source(task: TrainingTask) -> TrainingTask:
    """Restore retained source buffers for separate structural replay/inspection."""
    validate_missing_observation(task)
    truth = task.observation_truth
    assert truth is not None
    record = json.loads(truth.record_json)
    source = json.loads(task.recipe_json)
    source.pop("observation")
    return replace(
        task,
        inputs=truth.raw_inputs.clone(),
        targets=truth.source_targets.clone() if truth.source_targets is not None else task.targets,
        probabilities=truth.source_probabilities
        if "target_noise" in record or "target_transform" in record
        else task.probabilities,
        target_origin=record.get("target_transform", record.get("target_noise", {}))[
            "source_target_origin"
        ]
        if "target_noise" in record or "target_transform" in record
        else task.target_origin,
        feature_schema=_source_schema(record) if "encoding" in record else task.feature_schema,
        missing_mask=None,
        observation_truth=None,
        source_task_id=record["source_task_id"],
        episode_id=record["episode_id"],
        recipe_json=encode(source),
    )


def _source_schema(record: dict[str, Any]) -> tuple[TrainingFeature, ...]:
    raw = record["encoding"]["source_schema"]
    if type(raw) is not list or len(cast(list[Any], raw)) > 256:
        raise ValueError("encoding source schema must be a bounded array")
    features: list[TrainingFeature] = []
    for item in cast(list[Any], raw):
        if type(item) is not dict:
            raise ValueError("encoding source feature must be an object")
        fields = cast(dict[str, Any], item)
        if set(fields) != {"kind", "vocabulary"} or type(fields["vocabulary"]) is not list:
            raise ValueError("encoding source feature fields differ")
        features.append(
            TrainingFeature(fields["kind"], tuple(cast(list[Any], fields["vocabulary"])))
        )
    return tuple(features)
