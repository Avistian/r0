"""Realize one selected activation on its actual layer-input calibration sample.

The caller owns type selection and the surrounding random transaction. Keeping
this operation separate allows a sequential constructor to propagate a layer
before fitting the next layer, without resampling the shared activation type.
"""

import numpy as np
import torch
from numpy.typing import NDArray

from r0.modules.priors.lib.calibrated_activations import (
    CalibratedStandardization,
    calibrate_standardization,
)
from r0.modules.priors.lib.causal_activations import CausalActivation
from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.node_pipeline import CausalNodePipeline


def realize_tabicl_layer(
    sample: NDArray[np.float64],
    *,
    identifier: str,
    standard: CalibratedStandardization,
    kind: str,
    rng: np.random.Generator,
    scale: bool,
    individual: bool,
    profile: str,
    limits: CausalLimits,
) -> CausalNodePipeline:
    """Freeze one layer; admission and atomic rollback belong to the caller."""
    from r0.modules.priors.lib.tabicl_fourier import sample_tabicl_fourier_activation
    from r0.modules.priors.lib.tabicl_random_scale import sample_tabicl_random_scale

    stages: list[CausalActivation] = []
    value = torch.tensor(sample, dtype=torch.float64)
    if scale:
        scaling = sample_tabicl_random_scale(
            sample.shape[1], individual=individual, rng=rng, limits=limits
        )
        stages.extend((standard, scaling))
        value = scaling.apply(standard.apply(value))
    if kind == "fourier":
        # Epsilon makes the second standardization significant even after the
        # outer standardization and random scale.
        inner = (
            calibrate_standardization(
                value.numpy(),
                calibration_id=identifier,
                profile="tabicl-first-population"
                if standard.calibration_version == "tabicl-first-population-standardization-v1"
                else "tabicl",
                limits=limits,
            )
            if scale
            else standard
        )
        stages.extend(
            (inner, sample_tabicl_fourier_activation(rng=rng, profile=profile, limits=limits))
        )
    else:
        stages.append(CausalActivation(kind))
    return CausalNodePipeline(sample.shape[1], tuple(stages))
