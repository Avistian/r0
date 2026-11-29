"""Compile sampled observation controls through the existing strict request schema."""

import json
from dataclasses import dataclass
from typing import Any, cast

import numpy as np

from r0.modules.generation.lib.missingness_request import (
    ObservationRequest,
    observation_request_from_dict,
)
from r0.modules.generation.lib.simulator_observation import SimulatorObservationRequest
from r0.modules.priors import CausalLimits, TrainingTask, restore_observation_source
from r0.modules.priors.lib.observation_hyperprior import (
    ObservationHyperprior,
    SampledObservationRegime,
    observation_hyperprior_from_dict,
    sample_observation_regime,
    sampled_observation_from_json,
)
from r0.modules.priors.lib.observation_sampling_custody import (
    attach_observation_sampling,
    observation_selection_rng,
    unsampled_observation_record,
)
from r0.modules.priors.lib.raw_draw_capture import raw_transactions
from r0.modules.priors.lib.simulator_driver import SimulatorDriver


def sample_observation_policy(
    prior: ObservationHyperprior, *, rng: np.random.Generator
) -> tuple[ObservationRequest | SimulatorObservationRequest, SampledObservationRegime]:
    """Validate all authored templates, draw once, then validate the realized one.

    Invalid combinations reject without retry or committing the caller's RNG.
    The returned request can be applied directly with a separate receipt. Use
    SampledObservationRequest to bind that receipt into generated archives.
    """
    if type(prior) is not ObservationHyperprior:
        raise ValueError("observation request sampling requires a frozen hyperprior")
    for regime in prior.regimes:
        _compile_observation_policy(json.loads(regime.template_json))
    with raw_transactions({"observation": rng}, None) as (streams, _):
        sampled = sample_observation_regime(prior, rng=streams["observation"])
        request = _compile_observation_policy(json.loads(sampled.realized_json))
    return request, sampled


def _compile_observation_policy(
    data: dict[str, Any],
) -> ObservationRequest | SimulatorObservationRequest:
    if "simulator_driver" not in data:
        return observation_request_from_dict(data)
    fields = dict(data)
    try:
        driver = SimulatorDriver(**fields.pop("simulator_driver"))
    except TypeError as error:
        raise ValueError("invalid sampled simulator driver") from error
    return SimulatorObservationRequest(
        driver, json.dumps(fields, sort_keys=True, separators=(",", ":"))
    )


def sample_observation_request(
    prior: ObservationHyperprior, *, rng: np.random.Generator
) -> tuple[ObservationRequest, SampledObservationRegime]:
    """Compile a frozen request; source-dependent templates require the policy API."""
    if type(prior) is not ObservationHyperprior:
        raise ValueError("observation request sampling requires a frozen hyperprior")
    for regime in prior.regimes:
        if isinstance(
            _compile_observation_policy(json.loads(regime.template_json)),
            SimulatorObservationRequest,
        ):
            raise ValueError("source-dependent observation requires sample_observation_policy")
    request, receipt = sample_observation_policy(prior, rng=rng)
    assert isinstance(request, ObservationRequest)
    return request, receipt


def observation_policy_from_sample(
    sampled: SampledObservationRegime,
) -> ObservationRequest | SimulatorObservationRequest:
    """Replay the complete receipt and compile its source-independent policy."""
    sampled = sampled_observation_from_json(sampled.to_json())
    return _compile_observation_policy(json.loads(sampled.realized_json))


def observation_request_from_sample(sampled: SampledObservationRegime) -> ObservationRequest:
    """Replay the draw receipt and compile its exact realized observation request."""
    policy = observation_policy_from_sample(sampled)
    if not isinstance(policy, ObservationRequest):
        raise ValueError("source-dependent observation requires observation_policy_from_sample")
    return policy


@dataclass(frozen=True, slots=True)
class SampledObservationRequest:
    prior: ObservationHyperprior
    selection_seed: int = 30
    version: str = "sampled-observation-request-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "sampled-observation-request-v1"
            or type(self.prior) is not ObservationHyperprior
            or type(self.selection_seed) is not int
            or not 0 <= self.selection_seed < 2**63
        ):
            raise ValueError("invalid sampled observation request")
        for regime in self.prior.regimes:
            _compile_observation_policy(json.loads(regime.template_json))

    def apply(self, task: TrainingTask, limits: CausalLimits) -> TrainingTask:
        source = json.loads(task.recipe_json)
        request, receipt = sample_observation_policy(
            self.prior, rng=observation_selection_rng(self.selection_seed, source)
        )
        observed = request.apply(task, limits)
        return attach_observation_sampling(observed, receipt, self.selection_seed)

    def matches(self, record: dict[str, Any], limits: CausalLimits) -> bool:
        actual = record.get("observation")
        if type(actual) is not dict:
            return False
        actual = cast(dict[str, Any], actual)
        if actual.get("version") != "r0-missing-observation-v11":
            return False
        try:
            base = unsampled_observation_record(actual)
            sampling = actual["sampling"]
            if (
                type(sampling["selection_seed"]) is not int
                or sampling["selection_seed"] != self.selection_seed
            ):
                return False
            request, receipt = sample_observation_policy(
                self.prior, rng=observation_selection_rng(self.selection_seed, record)
            )
            if receipt.to_json() != json.dumps(
                sampling["receipt"], sort_keys=True, separators=(",", ":"), allow_nan=False
            ):
                return False
            return request.matches({**record, "observation": base}, limits)
        except (ValueError, KeyError, TypeError):
            return False

    def validate(self, task: TrainingTask, limits: CausalLimits) -> TrainingTask:
        if not self.matches(json.loads(task.recipe_json), limits):
            raise ValueError("observation task differs from sampled request")
        return restore_observation_source(task)


def sampled_observation_request_from_dict(data: dict[str, Any]) -> SampledObservationRequest:
    fields = dict(data)
    try:
        fields["prior"] = observation_hyperprior_from_dict(fields["prior"])
        return SampledObservationRequest(**fields)
    except (TypeError, KeyError) as error:
        raise ValueError("invalid sampled observation request fields") from error
