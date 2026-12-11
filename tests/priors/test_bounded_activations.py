"""Explicit bounded-production laws preserve original primitive behavior."""

import json
from dataclasses import asdict, replace
from decimal import Decimal, localcontext

import numpy as np
import pytest
import torch

from r0.modules import priors as p


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("kind", ["exp", "square", "integer_power", "signed_power", "relu_power"])
def test_bounded_primitives_saturate_before_overflow(kind: str, dtype: torch.dtype) -> None:
    parameters = () if kind in ("exp", "square") else (("exponent", 3.0),)
    bounded = p.CausalActivation(f"bounded_{kind}_v1", (*parameters, ("bound", 1e6)))
    value = torch.tensor([-torch.finfo(dtype).max, -0.0, 0.0, torch.finfo(dtype).max], dtype=dtype)
    actual = bounded.apply(value)
    assert actual.dtype == dtype
    assert torch.isfinite(actual).all()
    assert (actual.abs() <= 1e6).all()
    assert actual[-1] == 1e6
    if kind in ("integer_power", "signed_power"):
        assert actual[0] == -1e6
    with pytest.raises(ValueError, match="nonfinite"):
        p.CausalActivation(kind, parameters).apply(value)


def test_bounded_formula_decimal_oracle_and_domains() -> None:
    with localcontext() as context:
        context.prec = 70
        values = [-4.0, -0.0, 1.0, 4.0, 20.0]
        expected = [float(min(Decimal(str(v)).exp(), Decimal(1000000))) for v in values]
    result = p.CausalActivation("bounded_exp_v1", (("bound", 1e6),)).apply(
        torch.tensor(values, dtype=torch.float64)
    )
    torch.testing.assert_close(
        result, torch.tensor(expected, dtype=torch.float64), rtol=1e-14, atol=0
    )
    fractional = p.CausalActivation("bounded_power_v1", (("exponent", 0.5), ("bound", 1e6)))
    with pytest.raises(ValueError, match="nonnegative"):
        fractional.apply(torch.tensor([-1.0]))
    for exponent in (0.0, -1.0):
        with pytest.raises(ValueError, match="positive"):
            p.CausalActivation("bounded_power_v1", (("exponent", exponent), ("bound", 1e6)))
    with pytest.raises(ValueError, match="explicit"):
        p.CausalActivation("bounded_exp_v1", (("bound", 1e5),))


def test_bounded_power_extreme_exponents_and_parity() -> None:
    for dtype in (torch.float32, torch.float64):
        values = torch.tensor([0.0, 0.5, 1.0, 2.0], dtype=dtype)
        for exponent in (1e-300, 1e300):
            descriptor = p.CausalActivation(
                "bounded_power_v1", (("exponent", exponent), ("bound", 1e6))
            )
            result = descriptor.apply(values)
            assert torch.isfinite(result).all()
            assert (result <= 1e6).all()
            assert result[0] == 0
            assert result[2] == 1
    odd = p.CausalActivation(
        "bounded_integer_power_v1", (("exponent", 9007199254740993), ("bound", 1e6))
    )
    assert odd.apply(torch.tensor([-2.0], dtype=torch.float64))[0] == -1e6


def test_bounded_plan_custody_and_roundtrip_retains_original_ledger() -> None:
    context = p.JointSamplingContext(np.random.default_rng(4), mode="global")
    original = p.sample_joint_activation(context, "matrix", selector="plain")
    assert original.activation.kind == "integer_power"
    bounded = replace(
        original,
        version="joint-activation-plan-bounded-v1",
        activation=p.CausalActivation(
            "bounded_integer_power_v1", (*original.activation.parameters, ("bound", 1e6))
        ),
    )
    record = context.freeze()
    bounded.validate(record)
    assert (
        p.joint_activation_plan_from_dict(json.loads(json.dumps(asdict(bounded))), decisions=record)
        == bounded
    )
    with pytest.raises(ValueError, match="primitive"):
        replace(bounded, version="joint-activation-plan-v1").validate(record)
    with pytest.raises(ValueError, match="primitive"):
        replace(
            bounded, activation=p.CausalActivation("bounded_square_v1", (("bound", 1e6),))
        ).validate(record)
    assert (
        p.joint_activation_plan_from_dict(
            json.loads(json.dumps(asdict(original))), decisions=record
        )
        == original
    )


def test_bounded_calibration_fits_new_primitive_before_freezing_statistics() -> None:
    primitive = p.CausalActivation("bounded_exp_v1", (("bound", 1e6),))
    sample = np.array([[-2.0], [0.0], [2.0]])
    fitted = p.calibrate_source_activation(
        primitive,
        sample,
        rng=np.random.default_rng(99),
        scale=10.0,
        calibration_id="bounded-independent-calibration",
    )
    value = torch.tensor(sample, dtype=torch.float64)
    argument = fitted.diagnostic_input(value)
    raw = torch.where(argument >= np.log(1e6), 1e6, argument.clamp_max(np.log(1e6)).exp())
    assert fitted.kind == "bounded_exp_v1"
    assert max(fitted.output_mean) <= 1e6
    expected = (raw - raw.mean(0)) / (raw.std(0, correction=0) + 1e-4)
    torch.testing.assert_close(fitted.apply(value), expected, rtol=1e-14, atol=1e-14)
    extreme = torch.tensor([[1e64]], dtype=torch.float64)
    assert torch.isfinite(fitted.apply(extreme)).all()
    odd = p.CausalActivation("bounded_integer_power_v1", (("exponent", 3.0), ("bound", 1e6)))
    assert torch.signbit(odd.apply(torch.tensor([-0.0], dtype=torch.float64))).all()


@pytest.mark.parametrize("exponent", [1.5, 3.5])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_bounded_fractional_power_retains_positive_zero(
    exponent: float, dtype: torch.dtype
) -> None:
    value = torch.tensor([-0.0], dtype=dtype)
    bounded = p.CausalActivation("bounded_power_v1", (("exponent", exponent), ("bound", 1e6)))
    original = p.CausalActivation("power", (("exponent", exponent),))
    assert not torch.signbit(bounded.apply(value)).any()
    assert torch.equal(torch.signbit(bounded.apply(value)), torch.signbit(original.apply(value)))
