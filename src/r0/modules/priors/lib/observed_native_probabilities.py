"""Direct native logits are conditional laws only when all parents are observable."""

from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.frozen_function_primitives import FrozenLinearFunction
from r0.modules.priors.lib.native_causal import FrequencyVariableDomain
from r0.modules.priors.lib.native_decoding import native_recipe_from_dict


def native_observed_probabilities(
    record: dict[str, Any],
    values: NDArray[np.float64],
    originals: NDArray[np.float64],
    *,
    limits: CausalLimits,
) -> tuple[list[list[float]] | None, str | None]:
    recipe = native_recipe_from_dict(record, limits=limits)
    target = recipe.target[0]
    node = recipe.nodes[target]
    equation, domain = node.equation, node.domain
    if (
        domain.emission != "softmax"
        or type(equation.function) is not FrozenLinearFunction
        or not equation.parents
        or any(equation.noise_scale)
        or equation.pipeline is not None
    ):
        return None, "unsupported-native-target-law"
    descendants = {target}
    for index, other in enumerate(recipe.nodes):
        if any(parent in descendants for parent in other.equation.parents):
            descendants.add(index)
    if any(index in descendants for index, _ in recipe.observed):
        return None, "target-descendant-observed"
    columns: list[int] = []
    for parent in equation.parents:
        source = recipe.nodes[parent]
        if source.domain.kind != "continuous":
            return None, "unsupported-native-parent-domain"
        for channel in range(source.state_width):
            ref = (parent, channel)
            if ref not in recipe.observed:
                return None, "native-parent-unobserved"
            columns.append(recipe.observed.index(ref))
    inputs = values[:, columns]
    if not np.isfinite(inputs).all():
        return None, "native-parent-unobserved"
    # Original values are a refusal oracle only: bound amplified inverse error.
    matrix = np.asarray(equation.function.matrix, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        error = np.abs(inputs - originals[:, columns]) @ np.abs(matrix).T / domain.temperature
    if not np.isfinite(error).all() or np.any(error > 1e-12):
        return None, "affine-logit-error-bound"
    scores = torch.tensor(inputs) @ torch.tensor(equation.function.matrix, dtype=torch.float64).T
    logits = scores / domain.temperature
    if isinstance(domain, FrequencyVariableDomain):
        logits += torch.tensor(domain.frequencies, dtype=torch.float64).log()
    if not torch.isfinite(logits).all():
        return None, "nonfinite-reconstructed-logits"
    return [[float(v) for v in row] for row in torch.softmax(logits, dim=1)], None
