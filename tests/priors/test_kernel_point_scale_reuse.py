import cProfile
from decimal import Decimal, localcontext

import pytest

from r0.modules.priors import KernelPointCloud, UniformWeightVector


def _cloud() -> KernelPointCloud:
    return KernelPointCloud(
        centers=((1.25, -2.0), (0.25, 4.0)),
        factors=(((1.5, 0.25), (-0.5, 2.0)), ((0.75, -1.0), (2.5, 0.125))),
        factor_weights=(UniformWeightVector((0.5, 0.25)), UniformWeightVector((0.75, 0.5))),
        component_weights=UniformWeightVector((0.5, 0.5)),
        assignments=(0, 1, 0, 1),
        innovations=((0.5, -0.75), (2.0, 0.125), (0.5, -0.75), (2.0, 0.125)),
        scale_mean=0.25,
        scale_coefficient=0.5,
        scale_draws=(-0.5, 1.0),
    )


def test_kernel_cloud_reuses_exact_scale_without_repeating_exponent_work() -> None:
    cloud = _cloud()
    profile = cProfile.Profile()
    profile.enable()
    result = cloud.materialize()
    profile.disable()
    expected: list[tuple[float, ...]] = []
    with localcontext() as context:
        context.prec = 3 * (309 + 1074) + 3
        context.Emin, context.Emax = -999999, 999999
        for component, innovation in zip(cloud.assignments, cloud.innovations, strict=True):
            log = Decimal.from_float(cloud.scale_mean) + Decimal.from_float(
                cloud.scale_coefficient
            ) * Decimal.from_float(cloud.scale_draws[component])
            with localcontext() as quick:
                quick.prec = 80
                multiplier = log.exp()
            row: list[float] = []
            for weights, center in zip(
                cloud.factors[component], cloud.centers[component], strict=True
            ):
                value = sum(
                    (
                        Decimal.from_float(a) * Decimal.from_float(w) * Decimal.from_float(z)
                        for a, w, z in zip(
                            weights,
                            cloud.factor_weights[component].values(),
                            innovation,
                            strict=True,
                        )
                    ),
                    Decimal(0),
                )
                row.append(float(value * multiplier + Decimal.from_float(center)))
            expected.append(tuple(row))
    assert result == tuple(expected)
    exponent_calls = sum(
        entry.callcount
        for entry in profile.getstats()
        if isinstance(entry.code, str) and "'exp'" in entry.code
    )
    assert exponent_calls <= len(cloud.centers)


@pytest.mark.parametrize("log_scale", [-10001.0, 10001.0])
def test_zero_kernel_core_preserves_center_before_scale_bounds(log_scale: float) -> None:
    cloud = KernelPointCloud(centers=((1.0,),), scale_mean=log_scale)
    assert cloud.materialize() == ((1.0,),)


def test_nonzero_kernel_core_keeps_overflow_rejection() -> None:
    cloud = KernelPointCloud(innovations=((1.0,),), scale_mean=10001.0)
    with pytest.raises(ValueError, match="nonfinite kernel point"):
        cloud.materialize()


def test_kernel_scale_cancellation_retains_tiny_high_precision_residual() -> None:
    cloud = KernelPointCloud(centers=((-1.0,),), innovations=((2.0,),), scale_mean=1e-100)
    with localcontext() as context:
        context.prec = 4154
        expected = float(Decimal.from_float(1e-100).exp() - Decimal(1))
    assert cloud.materialize() == ((expected,),)
