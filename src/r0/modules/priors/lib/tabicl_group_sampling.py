"""Pinned group hyperlaws and subgroup realizations, with explicit NumPy streams."""

from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from r0.modules.priors.lib.network_scalar_priors import (
    NetworkScalarPrior,
    realize_scalar,
    resolve_scalar_law,
)
from r0.modules.priors.lib.raw_draw_capture import RawDrawLedger
from r0.modules.priors.lib.tabicl_activation_choice import TabICLActivationChoice
from r0.modules.priors.lib.tabicl_population_network import TabICLActivationOptions

if TYPE_CHECKING:
    from r0.modules.priors.lib.tabicl_group_prior import TabICLGroupPrior

CHOICES: tuple[tuple[str, tuple[str | bool, ...]], ...] = (
    ("multiclass_type", ("value", "rank")),
    ("block_wise_dropout", (True, False)),
    ("y_is_effect", (True, False)),
    ("in_clique", (True, False)),
    ("sort_features", (True, False)),
    ("sampling", ("normal", "mixed", "uniform")),
    ("pre_sample_cause_stats", (True, False)),
    ("pre_sample_noise_std", (True, False)),
)
SCALARS = (
    ("num_causes", 1.0, 12.0, 1.0, True),
    ("num_layers", 1.0, 6.0, 2.0, True),
    ("hidden_dim", 5.0, 130.0, 4.0, True),
    ("init_std", 0.01, 10.0, 0.0, False),
    ("noise_std", 0.0001, 0.3, 0.0, False),
)


def draw(
    ledger: RawDrawLedger,
    rng: np.random.Generator,
    role: str,
    distribution: str,
    shape: tuple[int, ...] = (),
    parameters: tuple[tuple[str, Any], ...] = (),
):
    return ledger.draw(
        rng,
        owner=("tabicl-group",),
        role=role,
        distribution=distribution,
        shape=shape,
        parameters=parameters,
    )


def group_values(options: TabICLActivationOptions, rng: np.random.Generator, ledger: RawDrawLedger):
    switches: list[tuple[str, tuple[float, ...], int]] = []
    for role, choices in CHOICES:
        logits = (
            1.0,
            *map(
                float,
                draw(
                    ledger,
                    rng,
                    role + "-logits",
                    "uniform",
                    (len(choices) - 1,),
                    (("low", -3.0), ("high", 5.0)),
                ),
            ),
        )
        weights = torch.softmax(torch.tensor(logits, dtype=torch.float32), 0).double().numpy()
        probabilities = tuple(float(v) for v in weights / weights.sum())
        slot = int(
            draw(
                ledger,
                rng,
                role + "-slot",
                "choice",
                parameters=(("count", len(choices)), ("probabilities", probabilities)),
            )
        )
        switches.append((role, logits, slot))
    count = (28 if options.random_functions else 18) * (2 if options.diverse else 1)
    activation = TabICLActivationChoice(
        (
            1.0,
            *map(
                float,
                draw(
                    ledger,
                    rng,
                    "activation-logits",
                    "uniform",
                    (count - 1,),
                    (("low", -5.0), ("high", 6.0)),
                ),
            ),
        ),
        options.random_functions,
        options.diverse,
    )
    laws = tuple(
        (
            role,
            resolve_scalar_law(
                NetworkScalarPrior("tabicl-9530bd6-tnlu-v1", low, high, offset, rounded),
                rng,
                ledger,
                role,
            ),
        )
        for role, low, high, offset, rounded in SCALARS
    )
    shapes = tuple(
        map(
            float,
            draw(ledger, rng, "dropout-shapes", "uniform", (2,), (("low", 0.1), ("high", 5.0))),
        )
    )
    return tuple(switches), activation, laws, shapes


def subgroup_values(
    group: "TabICLGroupPrior",
    rng: np.random.Generator,
    ledger: RawDrawLedger,
    *,
    mechanism_policy: str = "mix",
):
    if mechanism_policy not in ("mix", "mlp", "tree"):
        raise ValueError("unknown TabICL subgroup mechanism policy")
    values = tuple(realize_scalar(law, rng, ledger, role) for role, law in group.scalar_laws)
    a, b = group.dropout_shapes
    ga = float(draw(ledger, rng, "dropout-gamma-a", "gamma", parameters=(("concentration", a),)))
    gb = float(draw(ledger, rng, "dropout-gamma-b", "gamma", parameters=(("concentration", b),)))
    if not np.isfinite(ga + gb) or ga + gb <= 0:
        raise ValueError("degenerate TabICL subgroup Beta draw; no retry")
    dropout = 0.9 * ga / (ga + gb)
    if mechanism_policy != "mix":
        return values, dropout, mechanism_policy
    slot = int(
        draw(
            ledger,
            rng,
            "subgroup-family",
            "choice",
            parameters=(("count", 2), ("probabilities", (0.7, 0.3))),
        )
    )
    return values, dropout, ("mlp", "tree")[slot]
