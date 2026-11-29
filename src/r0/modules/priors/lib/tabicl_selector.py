"""Source-weighted activation types with independently frozen per-layer parameters."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.tabicl_activation_choice import (
    TabICLActivationChoice,
    choose_tabicl_layer_types,
)

if TYPE_CHECKING:
    from r0.modules.priors.lib.node_pipeline import CausalNodePipeline

_DEFAULT = CausalLimits()
TABICL_SIMPLE_TYPES = (
    "tanh",
    "leaky_relu",
    "elu",
    "identity",
    "selu",
    "silu",
    "relu",
    "softplus",
    "relu6",
    "hardtanh",
    "sign_positive",
    "gaussian_bump",
    "exp",
    "sqrt_abs",
    "interval_abs_le_1",
    "sin",
    "square",
    "abs",
)


def sample_tabicl_activation_pipelines(
    calibrations: tuple[NDArray[np.float64], ...],
    *,
    calibration_ids: tuple[str, ...],
    rng: np.random.Generator,
    random_functions: bool = True,
    scale: bool = True,
    diverse: bool = True,
    individual: bool = False,
    profile: str = "pinned-code",
    limits: CausalLimits = _DEFAULT,
    choice: TabICLActivationChoice | None = None,
) -> tuple[CausalNodePipeline, ...]:
    """Build one pipeline per independent layer sample; return frozen realizations.

    With diversity enabled, half the probability selects a shared activation type
    and half selects each layer independently. Random function parameters are
    always fresh per layer, including when their type is shared.
    """
    from r0.modules.priors.lib.calibrated_activations import calibrate_standardization
    from r0.modules.priors.lib.raw_draw_capture import raw_transactions
    from r0.modules.priors.lib.tabicl_selector_layer import realize_tabicl_layer

    if (
        any(type(v) is not bool for v in (random_functions, scale, diverse, individual))
        or profile not in ("pinned-code", "paper")
        or type(limits) is not CausalLimits
        or type(calibrations) is not tuple
        or not calibrations
        or type(calibration_ids) is not tuple
        or len(calibration_ids) != len(calibrations)
    ):
        raise ValueError("invalid TabICL selector options or calibration samples")
    if choice is not None and (
        type(choice) is not TabICLActivationChoice
        or choice.random_functions != random_functions
        or choice.diverse != diverse
    ):
        raise ValueError("TabICL activation choice differs from selector catalog")
    if any(type(a) is not np.ndarray or a.ndim != 2 or a.dtype != np.float64 for a in calibrations):
        raise ValueError("selector calibrations must be float64 matrices")
    widths = tuple(a.shape[1] for a in calibrations)
    # Bound every possible realization before fitting statistics or sampling types.
    parameters = sum(
        (4 * w + 2 if scale and random_functions else 2 * w + 1)
        + (2 * (w if individual else 1) + 2 if scale else 0)
        + (770 if random_functions else 0)
        for w in widths
    )
    working = 65536 + 512 * parameters + 128 * max(a.size for a in calibrations)
    if (
        len(widths) > limits.nodes
        or sum(widths) > limits.total_channels
        or any(not 1 <= w <= limits.node_channels for w in widths)
        or parameters > limits.parameters
        or working > limits.working_bytes
    ):
        raise ValueError("TabICL selector aggregate construction limit exceeded")
    standards = tuple(
        calibrate_standardization(a, calibration_id=identifier, profile="tabicl", limits=limits)
        for a, identifier in zip(calibrations, calibration_ids, strict=True)
    )
    with raw_transactions({"parameters": rng}, None) as (streams, _):
        active = streams["parameters"]
        types = (
            select_tabicl_layer_types(
                len(widths), rng=active, random_functions=random_functions, diverse=diverse
            )
            if choice is None
            else choose_tabicl_layer_types(choice, len(widths), rng=active)
        )
        pipelines: list[CausalNodePipeline] = []
        for sample, identifier, standard, kind in zip(
            calibrations, calibration_ids, standards, types, strict=True
        ):
            pipelines.append(
                realize_tabicl_layer(
                    sample,
                    identifier=identifier,
                    standard=standard,
                    kind=kind,
                    rng=active,
                    scale=scale,
                    individual=individual,
                    profile=profile,
                    limits=limits,
                )
            )
        return tuple(pipelines)


def select_tabicl_layer_types(
    count: int, *, rng: np.random.Generator, random_functions: bool, diverse: bool
) -> tuple[str, ...]:
    """Select all types before realizing any per-layer numerical parameters.

    Caller owns admission and random rollback. Repeating this function once per
    layer would incorrectly replace the shared-versus-independent type law.
    """
    pool = TABICL_SIMPLE_TYPES + (("fourier",) * 10 if random_functions else ())
    selected = int(rng.integers(len(pool) * (2 if diverse else 1)))
    return (
        tuple(pool[int(rng.integers(len(pool)))] for _ in range(count))
        if selected >= len(pool)
        else (pool[selected],) * count
    )
