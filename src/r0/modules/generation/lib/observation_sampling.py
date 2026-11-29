"""Compile sampled observation controls through the existing strict request schema."""

import json

import numpy as np

from r0.modules.generation.lib.missingness_request import (
    ObservationRequest,
    observation_request_from_dict,
)
from r0.modules.priors.lib.observation_hyperprior import (
    ObservationHyperprior,
    SampledObservationRegime,
    sample_observation_regime,
    sampled_observation_from_json,
)
from r0.modules.priors.lib.raw_draw_capture import raw_transactions


def sample_observation_request(
    prior: ObservationHyperprior, *, rng: np.random.Generator
) -> tuple[ObservationRequest, SampledObservationRegime]:
    """Validate all authored templates, draw once, then validate the realized one.

    Invalid combinations reject without retry or committing the caller's RNG.
    The returned request can be applied to a task; the companion receipt must be
    retained separately until automatic run/archive integration is provided.
    """
    if type(prior) is not ObservationHyperprior:
        raise ValueError("observation request sampling requires a frozen hyperprior")
    for regime in prior.regimes:
        observation_request_from_dict(json.loads(regime.template_json))
    with raw_transactions({"observation": rng}, None) as (streams, _):
        sampled = sample_observation_regime(prior, rng=streams["observation"])
        request = observation_request_from_dict(json.loads(sampled.realized_json))
    return request, sampled


def observation_request_from_sample(sampled: SampledObservationRegime) -> ObservationRequest:
    """Replay the draw receipt and compile its exact realized observation request."""
    sampled = sampled_observation_from_json(sampled.to_json())
    return observation_request_from_dict(json.loads(sampled.realized_json))
