"""Sampled observation custody checked independently of the generation runner."""

import json
from dataclasses import asdict, replace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch

from r0.modules.priors.lib.generator_snapshot import snapshot_generator
from r0.modules.priors.lib.imputation import imputation_specs_from_dict
from r0.modules.priors.lib.latent_confounding import latent_confounding_from_dict
from r0.modules.priors.lib.measurement_observation import measurement_stages_from_dict
from r0.modules.priors.lib.missingness import missingness_plan_from_dict, missingness_plan_record
from r0.modules.priors.lib.observation_encoding import column_encodings_from_dict
from r0.modules.priors.lib.observation_hyperprior import (
    SampledObservationRegime,
    sampled_observation_from_json,
)
from r0.modules.priors.lib.observation_record_schema import observation_fields
from r0.modules.priors.lib.quantile_observation import quantile_specs_from_dict
from r0.modules.priors.lib.query_shift import query_shift_specs_from_dict
from r0.modules.priors.lib.representatives import encode
from r0.modules.priors.lib.support_moments import support_moment_specs_from_dict
from r0.modules.priors.lib.target_noise import target_noise_from_dict
from r0.modules.priors.lib.target_transform import target_transform_from_dict

if TYPE_CHECKING:
    from r0.modules.priors.lib.training_task import TrainingTask


def observation_selection_rng(selection_seed: int, source: dict[str, Any]) -> np.random.Generator:
    keys = (selection_seed, source.get("seed"), source.get("task_id"))
    if any(type(k) is not int or not 0 <= k < 2**63 for k in keys):
        raise ValueError("observation selection requires exact bounded source identities")
    return np.random.default_rng(np.random.SeedSequence([0x4F425350, *cast(tuple[int, ...], keys)]))


def unsampled_observation_record(record: dict[str, Any]) -> dict[str, Any]:
    sampling = record.get("sampling")
    if type(sampling) is not dict:
        raise ValueError("sampled observation custody must be an object")
    sampling = cast(dict[str, Any], sampling)
    if set(sampling) != {"base_version", "selection_seed", "receipt"}:
        raise ValueError("sampled observation custody fields differ")
    base = {k: v for k, v in record.items() if k != "sampling"}
    base["version"] = sampling["base_version"]
    if base["version"] == "r0-missing-observation-v11" or set(base) != observation_fields(base):
        raise ValueError("sampled observation base fields differ")
    return base


def _controls(request: dict[str, Any]) -> dict[str, Any]:
    plan = missingness_plan_from_dict(request["plan"])
    latent = request.get("latent", ())
    provenance = request.get("latent_provenance")
    if plan.mode == "mnar-latent":
        if not latent or type(provenance) is not str or not provenance.strip():
            raise ValueError("latent observation requires a declared row driver and provenance")
    elif latent or provenance is not None:
        raise ValueError("unused latent observation controls")
    expected: dict[str, Any] = {
        "plan": missingness_plan_record(plan),
        "seed": request.get("seed", 30),
        "driver_provenance": "original numeric target encoding"
        if plan.mode == "mnar-target"
        else request.get("latent_provenance"),
    }
    vectors = (
        ("measurements", "measurement", "stages", measurement_stages_from_dict),
        ("encodings", "encoding", "encodings", column_encodings_from_dict),
        ("quantiles", "quantile", "specs", quantile_specs_from_dict),
        ("moments", "moments", "specs", support_moment_specs_from_dict),
        ("imputations", "imputation", "specs", imputation_specs_from_dict),
        ("query_shifts", "query_shift", "specs", query_shift_specs_from_dict),
    )
    for key, output, member, decoder in vectors:
        raw = request.get(key, [])
        expected[output] = {member: [asdict(s) for s in decoder(raw)]} if raw else None
    for key, decoder in (
        ("target_noise", target_noise_from_dict),
        ("target_transform", target_transform_from_dict),
        ("confounding", latent_confounding_from_dict),
    ):
        raw = request.get(key)
        expected[key] = {"plan": asdict(decoder(raw))} if raw is not None else None
    return expected


def validate_observation_sampling(
    task: "TrainingTask", record: dict[str, Any], source: dict[str, Any]
) -> None:
    if "sampling" not in record:
        return
    base = unsampled_observation_record(record)
    sampling = record["sampling"]
    receipt = sampled_observation_from_json(encode(sampling["receipt"]))
    if receipt.initial != snapshot_generator(
        observation_selection_rng(sampling["selection_seed"], source)
    ):
        raise ValueError("observation draw does not belong to this source identity")
    request: dict[str, Any] = json.loads(receipt.realized_json)
    if "simulator_driver" in request:
        from r0.modules.priors.lib.causal_limits import CausalLimits
        from r0.modules.priors.lib.observation_restore import restore_observation_buffers
        from r0.modules.priors.lib.simulator_driver import SimulatorDriver, extract_simulator_driver

        if request.get("latent") or request.get("latent_provenance") is not None:
            raise ValueError("sampled simulator template must not supply a driver")
        try:
            driver = SimulatorDriver(**request.pop("simulator_driver"))
        except TypeError as error:
            raise ValueError("invalid sampled simulator driver") from error
        values, provenance = extract_simulator_driver(
            restore_observation_buffers(task), driver, limits=CausalLimits(**record["limits"])
        )
        request = {**request, "latent": cast(Any, values).tolist(), "latent_provenance": provenance}
    for key, expected in _controls(request).items():
        actual = base.get(key)
        if key in ("plan", "seed", "driver_provenance") or expected is None:
            if encode(actual) != encode(expected):
                raise ValueError("sampled observation controls differ from applied pipeline")
        elif type(actual) is not dict or any(
            encode(cast(dict[str, Any], actual).get(k)) != encode(v) for k, v in expected.items()
        ):
            raise ValueError("sampled observation stage differs from applied pipeline")
    if request["plan"]["mode"] == "mnar-latent":
        truth = task.observation_truth
        if (
            truth is None
            or truth.driver is None
            or not torch.equal(
                truth.driver, torch.tensor(request.get("latent", ()), dtype=torch.float64)
            )
        ):
            raise ValueError("sampled observation latent driver differs")


def attach_observation_sampling(
    task: "TrainingTask", receipt: SampledObservationRegime, selection_seed: int
) -> "TrainingTask":
    from r0.modules.priors.lib.observation_identities import observation_identities

    truth = task.observation_truth
    if truth is None:
        raise ValueError("observation sampling custody requires an observed task")
    record = json.loads(truth.record_json)
    if "sampling" in record:
        raise ValueError("observation task already has sampling custody")
    record["sampling"] = {
        "base_version": record["version"],
        "selection_seed": selection_seed,
        "receipt": json.loads(receipt.to_json()),
    }
    record["version"] = "r0-missing-observation-v11"
    source = json.loads(task.recipe_json)
    source["observation"] = record
    source_id, episode_id = observation_identities(record)
    return replace(
        task,
        source_task_id=source_id,
        episode_id=episode_id,
        recipe_json=encode(source),
        observation_truth=replace(truth, record_json=encode(record)),
    )
