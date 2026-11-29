"""Computed nonfinite activations have a typed failure; invalid inputs stay distinct."""

import pytest
import torch

from r0.modules import priors as p


@pytest.mark.parametrize(
    ("kind", "parameters", "value"),
    [
        ("relu_power", (("exponent", 2.0),), 1e200),
        ("identity", (("input_scale", 1e200),), 1e200),
        ("identity", (("output_scale", 1e200),), 1e200),
    ],
)
def test_finite_inputs_with_nonfinite_arithmetic_are_typed(
    kind: str, parameters: tuple[tuple[str, float], ...], value: float
) -> None:
    with pytest.raises(p.NumericalGenerationError, match="nonfinite"):
        p.CausalActivation(kind, parameters).apply(torch.tensor([value], dtype=torch.float64))


@pytest.mark.parametrize("value", [float("inf"), float("nan")])
def test_nonfinite_supplied_input_is_not_misclassified_as_computed_overflow(value: float) -> None:
    with pytest.raises(ValueError, match="input") as caught:
        p.CausalActivation("identity").apply(torch.tensor([value], dtype=torch.float64))
    assert not isinstance(caught.value, p.NumericalGenerationError)
