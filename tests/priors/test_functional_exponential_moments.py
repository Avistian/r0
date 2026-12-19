"""Population tail certificates distinguish Gaussian paths from lognormal tails."""

import math

from r0.modules import priors as p
from r0.modules.priors.lib.functional_analysis import (
    ChannelCertificate,
    function_certificates,
    functional_certificates,
    functional_node_certificates,
)


def activate(
    values: list[ChannelCertificate], activation: p.CausalActivation
) -> list[ChannelCertificate]:
    node = p.FunctionalCausalNode(
        (0,),
        p.FrozenLinearFunction(((1.0,),)),
        pipeline=p.CausalNodePipeline(1, stages=(activation,)),
    )
    return functional_node_certificates(node, 1, values)[0]


def product(left: ChannelCertificate, right: ChannelCertificate) -> ChannelCertificate:
    function = p.FrozenProductFunction(
        p.FrozenLinearFunction(((1.0, 0.0),)),
        p.FrozenLinearFunction(((0.0, 1.0),)),
    )
    return function_certificates(function, [left, right])[0]


def test_gaussian_affine_elu_exp_has_all_polynomial_moments() -> None:
    node = p.FunctionalCausalNode(
        (), p.FrozenLinearFunction(((2.0,),)), root=p.JointRootBase("gaussian", 1)
    )
    states, _ = functional_certificates((node,))
    values = activate(states[0], p.CausalActivation("elu", (("alpha", 2.0),)))
    values = function_certificates(
        p.FrozenLinearFunction(((1.0, 1.0),)), [values[0], states[0][0]]
    )[0]
    result = activate([values], p.CausalActivation("exp"))[0]
    assert result.order == math.inf
    assert not result.bounded
    # Lognormal-like output does not itself have all exponential moments.
    assert activate([result], p.CausalActivation("exp"))[0].order == 0


def test_polynomial_moments_alone_and_products_do_not_certify_exp() -> None:
    unknown = ChannelCertificate(frozenset(((0, 0),)), math.inf, False)
    assert activate([unknown], p.CausalActivation("exp"))[0].order == 0
    node = p.FunctionalCausalNode(
        (), p.FrozenLinearFunction(((1.0,),)), root=p.JointRootBase("gaussian", 1)
    )
    states, _ = functional_certificates((node,))
    gaussian = states[0][0]
    square = product(gaussian, gaussian)
    assert activate([square], p.CausalActivation("exp"))[0].order == 0
    bounded_multiple = product(gaussian, ChannelCertificate())
    assert activate([bounded_multiple], p.CausalActivation("exp"))[0].order == math.inf


def test_fourier_support_reuses_dense_ancestry_and_respects_both_zero_masks() -> None:
    channels = [ChannelCertificate(frozenset({(i, 0)}), 1.0, False) for i in range(3)]
    fourier = p.FrozenRFFFunction(
        frequencies=((1.0, 0.0, 0.0), (0.0, 2.0, 0.0), (3.0, 0.0, 0.0)),
        phases=(0.0,) * 3,
        coefficients=((1.0, 0.0, -1.0, 0.0), (2.0, 2.0, 2.0, 0.0), (3.0, 3.0, 3.0, 1.0)),
    )
    a, b, c, d = function_certificates(fourier, channels)
    assert a == c == ChannelCertificate(frozenset({(0, 0), (1, 0), (2, 0)}))
    assert b == ChannelCertificate(frozenset({(1, 0)}))
    assert d == ChannelCertificate()
    # Channels with the same nonzero mask share one immutable proof.
    assert a.sources is c.sources
