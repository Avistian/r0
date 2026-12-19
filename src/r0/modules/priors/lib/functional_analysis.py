"""Conservative channel ancestry and population-moment certificates for frozen DAGs."""

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import reduce
from typing import TYPE_CHECKING

from r0.modules.priors.lib.calibrated_activations import (
    CalibratedActivation,
    CalibratedStandardization,
)
from r0.modules.priors.lib.causal_activations import CausalActivation
from r0.modules.priors.lib.causal_moments import BOUNDED_ACTIVATIONS, activation_moment_orders
from r0.modules.priors.lib.fitted_tree_records import FrozenFittedTreeFunction
from r0.modules.priors.lib.frozen_function_composites import (
    FrozenDiscretizationFunction,
    FrozenEMFunction,
    FrozenMLPFunction,
    FrozenProductFunction,
)
from r0.modules.priors.lib.frozen_function_evaluation import FrozenFunction
from r0.modules.priors.lib.frozen_function_primitives import (
    FrozenLinearFunction,
    FrozenQuadraticFunction,
    FrozenRFFFunction,
    FrozenTreeFunction,
)
from r0.modules.priors.lib.frozen_kumo_product import FrozenKumoProductFunction
from r0.modules.priors.lib.frozen_parent_function import FrozenParentFunction
from r0.modules.priors.lib.generation_errors import MomentCertificationError
from r0.modules.priors.lib.network_block_function import FrozenNetworkBlockFunction
from r0.modules.priors.lib.recursive_forest_function import FrozenRecursiveForestFunction
from r0.modules.priors.lib.structural_network import FrozenNetworkFunction, NetworkAffine
from r0.modules.priors.lib.xgboost_vector import FrozenXGBoostVector

if TYPE_CHECKING:
    from r0.modules.priors.lib.functional_causal import FunctionalCausalNode


@dataclass(frozen=True, slots=True)
class ChannelCertificate:
    sources: frozenset[tuple[int, int]] = frozenset()
    order: float = math.inf
    bounded: bool = True
    # E exp(t |X|) is finite for every finite t > 0. Stronger than all
    # polynomial moments; Gaussian affine paths satisfy it, lognormal paths do not.
    exponential_moments: bool = False


def _sum(channels: list[ChannelCertificate]) -> ChannelCertificate:
    return ChannelCertificate(
        frozenset[tuple[int, int]]().union(*dict.fromkeys(c.sources for c in channels)),
        min((c.order for c in channels), default=math.inf),
        all(c.bounded for c in channels),
        all(c.bounded or c.exponential_moments for c in channels),
    )


def _linear_certificates(
    rows: Iterable[tuple[float, ...]], inputs: list[ChannelCertificate]
) -> list[ChannelCertificate]:
    # Only the support of a weight row affects this conservative bound.
    # Reuse equal supports locally, never across graphs or input sets.
    by_mask: dict[bytes, ChannelCertificate] = {}
    output: list[ChannelCertificate] = []
    for row in rows:
        mask = bytes(w != 0 for w in row)
        if mask not in by_mask:
            by_mask[mask] = _sum([x for x, active in zip(inputs, mask, strict=True) if active])
        output.append(by_mask[mask])
    return output


def _product(left: ChannelCertificate, right: ChannelCertificate) -> ChannelCertificate:
    # Children share their inputs. Holder's inequality needs no independence claim.
    order = (
        right.order
        if left.bounded
        else left.order
        if right.bounded
        else 0.0
        if min(left.order, right.order) == 0
        else math.inf
        if left.order == right.order == math.inf
        else 1 / (1 / left.order + 1 / right.order)
    )
    return ChannelCertificate(
        left.sources | right.sources,
        order,
        left.bounded and right.bounded,
        (left.bounded and (right.bounded or right.exponential_moments))
        or (right.bounded and left.exponential_moments),
    )


def _activation(
    channels: list[ChannelCertificate], activation: CausalActivation
) -> list[ChannelCertificate]:
    # Finite first-table statistics define a frozen affine map, not an estimate
    # asserting that the source distribution has a finite second moment. Keep
    # the incoming moment order below; this exception certifies no new moments.
    first_table = (
        isinstance(activation, CalibratedStandardization)
        and activation.calibration_version == "tabicl-first-population-standardization-v1"
    )
    normalized = (
        isinstance(activation, CalibratedActivation | CalibratedStandardization) and not first_table
    )
    if (normalized or activation.kind == "l2_normalize") and any(c.order <= 2 for c in channels):
        raise MomentCertificationError(
            "functional normalization requires certified finite input second moments"
        )
    result: list[ChannelCertificate]
    if not activation.uses_input(len(channels)):
        result = [ChannelCertificate() for _ in channels]
    else:
        inputs = [_sum(channels)] * len(channels) if activation.mixes_channels else channels
        orders = activation_moment_orders([c.order for c in inputs], activation)
        exponent = dict(activation.parameters).get("exponent", 2)
        singular = activation.kind == "log" or (
            activation.kind in ("power", "integer_power") and exponent < 0
        )
        result = []
        for channel, order in zip(inputs, orders, strict=True):
            bounded = (
                not channel.sources
                or activation.kind in BOUNDED_ACTIVATIONS
                or channel.bounded
                and not singular
            )
            exponential = channel.bounded or channel.exponential_moments
            # Every listed map has at most linear absolute growth. Frozen
            # calibration only adds finite affine transformations. Do not carry
            # this certificate through powers, products, or exp itself.
            linear_growth = activation.kind in {
                "identity",
                "standardize",
                "relu",
                "leaky_relu",
                "elu",
                "selu",
                "silu",
                "softplus",
                "smooth_relu",
                "abs",
                "sqrt_abs",
            }
            if activation.kind == "exp" and exponential:
                order = math.inf
            result.append(
                ChannelCertificate(
                    channel.sources,
                    math.inf if bounded else order,
                    bounded,
                    bounded or (exponential and linear_growth),
                )
            )
    if isinstance(activation, CalibratedActivation) and any(c.order <= 2 for c in result):
        raise MomentCertificationError(
            "functional normalization requires certified finite output second moments"
        )
    return result


def function_certificates(
    function: FrozenFunction, inputs: list[ChannelCertificate]
) -> list[ChannelCertificate]:
    from r0.modules.priors.lib.feature_conv_graph import convolution_certificates
    from r0.modules.priors.lib.feature_conv_records import FrozenFeatureConv1D
    from r0.modules.priors.lib.feature_conv_sampling_records import SampledFeatureConv1D

    if isinstance(function, SampledFeatureConv1D):
        return function_certificates(function.function, inputs)
    if isinstance(function, FrozenFeatureConv1D):
        return convolution_certificates(function, inputs, _sum, _activation)
    if isinstance(function, FrozenNetworkFunction | FrozenNetworkBlockFunction):

        def affine_cert(
            branch: NetworkAffine, values: list[ChannelCertificate]
        ) -> list[ChannelCertificate]:
            if branch.placement == "before":
                values = _activation(values, branch.activation)
            out = [
                _sum(
                    [
                        c
                        for j, c in enumerate(values)
                        if row[j] != 0
                        and branch.multiplier != 0
                        and (not branch.mask or branch.mask[i][j])
                    ]
                )
                for i, row in enumerate(branch.matrix)
            ]
            return _activation(out, branch.activation) if branch.placement == "after" else out

        states: list[list[ChannelCertificate]] = [inputs]
        blocks = (
            function.blocks if isinstance(function, FrozenNetworkFunction) else (function.block,)
        )
        if isinstance(function, FrozenNetworkBlockFunction):
            states = []
            offset = 0
            for width in function.incoming_widths:
                states.append(inputs[offset : offset + width])
                offset += width
        for block in blocks:
            argument = [c for parent in block.parents for c in states[parent]]
            experts = [affine_cert(e, argument) for e in block.experts]
            merged = [_sum(list(column)) for column in zip(*experts, strict=True)]
            if block.gate:
                gate_sources = _sum(affine_cert(block.gate, argument)).sources
                merged = [
                    ChannelCertificate(
                        c.sources | gate_sources, c.order, c.bounded, c.exponential_moments
                    )
                    for c in merged
                ]
            for skip in block.skips:
                merged = [
                    _sum([a, b])
                    for a, b in zip(
                        merged, affine_cert(skip.affine, states[skip.source]), strict=True
                    )
                ]
            states.append(merged)
        return states[-1]
    if type(function) is FrozenParentFunction:
        members = [function_certificates(function.joint, inputs)] if function.joint else []
        offset = 0
        for child in function.children:
            members.append(
                function_certificates(child, inputs[offset : offset + child.input_width])
            )
            offset += child.input_width
        if function.reducer:
            return function_certificates(
                function.reducer, [c for member in members for c in member]
            )
        if function.aggregation == "weighted":
            members = [m for m, w in zip(members, function.weights, strict=True) if w != 0]
        return [
            reduce(_product, column) if function.aggregation == "product" else _sum(list(column))
            for column in zip(*members, strict=True)
        ]
    if type(function) is FrozenXGBoostVector:
        sources = _sum([inputs[f] for t in function.trees for f in t.features if f >= 0]).sources
        return [ChannelCertificate(sources) for _ in range(function.output_width)]
    if type(function) is FrozenRecursiveForestFunction:
        sources = _sum(
            [inputs[n.feature] for t in function.forest.trees for n in t.nodes if n.left != -1]
        ).sources
        return [ChannelCertificate(sources) for _ in range(function.output_width)]
    if type(function) is FrozenFittedTreeFunction:
        sources = _sum(
            [inputs[f] for o in function.outputs for t in o.trees for f in t.features if f >= 0]
        ).sources
        return [ChannelCertificate(sources) for _ in function.outputs]
    if type(function) is FrozenLinearFunction:
        return _linear_certificates(function.matrix, inputs)
    if type(function) is FrozenQuadraticFunction:
        augmented = [inputs[i] for i in function.indices] + [ChannelCertificate()]
        # Reuse active ordered products within this form (at most 21 × 21).
        terms: dict[int, ChannelCertificate] = {}
        sums: dict[bytes, ChannelCertificate] = {}

        def term(k: int) -> ChannelCertificate:
            if k not in terms:
                i, j = divmod(k, len(augmented))
                terms[k] = _product(augmented[i], augmented[j])
            return terms[k]

        out: list[ChannelCertificate] = []
        for matrix in function.matrices:
            mask = bytes(w != 0 for row in matrix for w in row)
            if mask not in sums:
                sums[mask] = _sum([term(k) for k, active in enumerate(mask) if active])
            out.append(sums[mask])
        return out
    if isinstance(function, (FrozenProductFunction, FrozenKumoProductFunction)):
        return [
            _product(a, b)
            for a, b in zip(
                function_certificates(function.left, inputs),
                function_certificates(function.right, inputs),
                strict=True,
            )
        ]
    if type(function) is FrozenMLPFunction:
        values = inputs
        offset = 0
        if function.start_activation:
            values = _activation(values, function.activations[0])
            offset = 1
        for i, layer in enumerate(function.linears):
            values = function_certificates(layer, values)
            if i < len(function.linears) - 1 or function.end_activation:
                values = _activation(values, function.activations[offset])
                offset += 1
        return values
    if type(function) is FrozenTreeFunction:
        sources = _sum([inputs[i] for row in function.features for i in row]).sources
        return [
            ChannelCertificate(
                frozenset()
                if all(len({row[j] for row in table}) == 1 for table in function.leaves)
                else sources
            )
            for j in range(function.output_width)
        ]
    if type(function) is FrozenRFFFunction:
        # Propagate through the two support matrices, avoiding enumeration
        # of every input × frequency × output path. Cosines are bounded.
        basis = _linear_certificates(zip(*function.frequencies, strict=True), inputs)
        mixed = _linear_certificates(zip(*function.coefficients, strict=True), basis)
        return [ChannelCertificate(c.sources) for c in mixed]
    assert isinstance(function, FrozenDiscretizationFunction | FrozenEMFunction)
    sources = _sum(inputs).sources
    return [
        ChannelCertificate(sources if any(weight != 0 for weight in row) else frozenset())
        for row in function.linear.matrix
    ]


def functional_certificates(
    nodes: tuple["FunctionalCausalNode", ...],
    *,
    mechanism: Callable[[int, FrozenFunction, list[ChannelCertificate]], list[ChannelCertificate]]
    | None = None,
    roots: Callable[[int], list[ChannelCertificate] | None] | None = None,
) -> tuple[list[list[ChannelCertificate]], list[list[ChannelCertificate]]]:
    """Never infer population moments or delete dependencies from a finite sample."""
    states: list[list[ChannelCertificate]] = []
    readouts: list[list[ChannelCertificate]] = []
    for index, node in enumerate(nodes):
        state, readout = functional_node_certificates(
            node,
            index,
            [c for p in node.parents for c in states[p]],
            mechanism=mechanism,
            roots=roots,
        )
        states.append(state)
        readouts.append(readout)
    return states, readouts


def functional_node_certificates(
    node: "FunctionalCausalNode",
    index: int,
    incoming: list[ChannelCertificate],
    *,
    convert: Callable[[list[ChannelCertificate]], list[ChannelCertificate]] | None = None,
    mechanism: Callable[[int, FrozenFunction, list[ChannelCertificate]], list[ChannelCertificate]]
    | None = None,
    roots: Callable[[int], list[ChannelCertificate] | None] | None = None,
) -> tuple[list[ChannelCertificate], list[ChannelCertificate]]:
    """Analyze one equation with caller-supplied parent state certificates."""
    from r0.modules.priors.lib.prototype_root_base import PrototypeRootBase
    from r0.modules.priors.lib.source_root_base import SourceRootBase

    width = node.function.output_width
    if isinstance(node.root, PrototypeRootBase):
        incoming = [
            ChannelCertificate(
                frozenset() if constant else frozenset(((index, width),)), math.inf, True
            )
            for constant in node.root.frozen.constant_channels
        ]
    elif isinstance(node.root, SourceRootBase):
        incoming = []
        for j, coordinate in enumerate(node.root.law.coordinates):
            constant = coordinate.family == "gaussian" and coordinate.scale == 0
            if coordinate.family == "categorical":
                constant = sum(p > 0 for p in coordinate.probabilities) == 1
            bounded = (
                coordinate.family in ("unit_uniform", "symmetric_uniform", "categorical")
                or (coordinate.family == "zipf" and coordinate.clip is not None)
                or constant
            )
            incoming.append(
                ChannelCertificate(
                    frozenset() if constant else frozenset(((index, width + j),)),
                    coordinate.moment_order,
                    bounded,
                    bounded or coordinate.family == "gaussian",
                )
            )
    elif node.root is not None:
        base = node.root
        bounded = base.family in ("uniform", "ball") or base.covariance_base == "uniform"
        incoming = []
        for j in range(base.width):
            sources = (
                {k for k, weight in enumerate(base.factor[j]) if weight != 0}
                if base.factor is not None
                else set(range(base.width))
                if base.family == "ball"
                else {j}
            )
            incoming.append(
                ChannelCertificate(
                    frozenset((index, width + k) for k in sources),
                    math.inf,
                    bounded or not sources,
                    True,
                )
            )
    external = roots(index) if roots is not None and node.root is not None else None
    if external is not None:
        incoming = external
    output = (
        mechanism(index, node.function, incoming)
        if mechanism
        else function_certificates(node.function, incoming)
    )
    before = output
    captured: dict[int, ChannelCertificate] = {}
    if node.pipeline:
        pipeline = node.pipeline
        for stage in pipeline.stages:
            before = _activation(before, stage)
        if pipeline.channel_importance:
            before = [
                c if factor != 0 else ChannelCertificate()
                for c, factor in zip(before, pipeline.channel_importance, strict=True)
            ]
        if pipeline.l2:
            before = _activation(before, pipeline.l2)
        before = list(before)
        for converter in pipeline.converters:
            channel = converter.channel
            warped = _activation([before[channel]], converter.transform)[0]
            captured[channel] = before[channel] if converter.captures_raw else warped
            if converter.changes_state:
                before[channel] = warped
    if convert is not None:
        before = convert(before)
    noise: list[ChannelCertificate] = []
    response = node.noise_response
    for j, sources in enumerate(node.exogenous.channel_sources(width)):
        if (
            not node.noise_scale
            or node.noise_scale[j] == 0
            or not sources
            or (response.offset == response.strength == 0)
        ):
            noise.append(ChannelCertificate())
            continue
        law = node.exogenous.inputs
        bounded = (
            law.bound is not None
            or law.distribution == "uniform"
            or node.exogenous.geometry == "ball"
        )
        dependencies = frozenset((index, k) for k in sources)
        order = node.exogenous.moment_order
        if response.strength:
            dependencies |= output[j].sources
            order = min(order, output[j].order / response.power)
            bounded = bounded and output[j].bounded
        noise.append(ChannelCertificate(dependencies, order, bounded))
    state = [_sum([value, innovation]) for value, innovation in zip(before, noise, strict=True)]
    return state, [captured.get(j, c) for j, c in enumerate(state)]
