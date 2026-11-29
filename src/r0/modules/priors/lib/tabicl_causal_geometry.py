"""Pinned causal MLP geometry, noise and hidden-state readout laws."""

from dataclasses import dataclass

import numpy as np

from r0.modules.priors.lib.causal_activations import CausalActivation
from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.frozen_function_primitives import FrozenLinearFunction
from r0.modules.priors.lib.functional_causal import FunctionalCausalRecipe
from r0.modules.priors.lib.functional_causal_node import FunctionalCausalNode
from r0.modules.priors.lib.linear import LinearRecipe
from r0.modules.priors.lib.network_innovation_plan import (
    NetworkInnovationPlan,
    NetworkInnovationStage,
)
from r0.modules.priors.lib.network_sampling_records import NetworkSamplingRequest
from r0.modules.priors.lib.raw_draw_capture import RawDrawLedger
from r0.modules.priors.lib.raw_draw_records import RawDrawLimits
from r0.modules.priors.lib.tabicl_group_prior import TabICLSubgroup


def causal_network_request(
    subgroup: TabICLSubgroup, task: LinearRecipe, limits: CausalLimits, raw: RawDrawLimits
) -> NetworkSamplingRequest:
    if type(subgroup) is not TabICLSubgroup:
        raise ValueError("causal MLP requires retained subgroup controls")
    subgroup.validate_replay()
    if not subgroup.group.is_causal or subgroup.mechanism != "mlp":
        raise ValueError("causal MLP requires a causal MLP subgroup")
    if type(task) is not LinearRecipe or task.task_type != "regression" or task.noise_ratio:
        raise ValueError("causal MLP requires a scalar regression carrier without adapter noise")
    width = max(int(subgroup.value("hidden_dim")), 1 + 2 * task.features)
    block = subgroup.group.switch("block_wise_dropout")
    return NetworkSamplingRequest(
        int(subgroup.value("num_causes")),
        (width,) * int(subgroup.value("num_layers")),
        families=("block-sparse",) if block else ("individual-sparse",),
        activations=(CausalActivation(),),
        placement="before",
        weight_scale=subgroup.value("init_std"),
        fan_in=False,
        dropout=subgroup.dropout,
        mask_profile="tabicl-block" if block else "tabicl-individual",
        limits=limits,
        raw_limits=raw,
    )


def causal_noise_plan(
    subgroup: TabICLSubgroup,
    widths: tuple[int, ...],
    rng: np.random.Generator,
    ledger: RawDrawLedger,
) -> NetworkInnovationPlan:
    scale = subgroup.value("noise_std")
    stages: list[NetworkInnovationStage | None] = [None]
    for index, width in enumerate(widths[1:], 1):
        scales = (scale,) * width
        if subgroup.group.switch("pre_sample_noise_std"):
            values = ledger.draw(
                rng,
                owner=("tabicl-causal-noise", str(index)),
                role="channel-scale",
                distribution="normal",
                shape=(width,),
            )
            scales = tuple(float(abs(v) * scale) for v in values)
        stages.append(NetworkInnovationStage((0.0,) * width, scales))
    return NetworkInnovationPlan(tuple(stages), profile="tabicl-9530bd6-placement")


@dataclass(frozen=True, slots=True)
class TabICLCausalReadout:
    pool_width: int
    features: tuple[int, ...]
    target: int
    clique_start: int | None
    version: str = "tabicl-causal-readout-v1"

    @property
    def overlap(self) -> bool:
        return self.target in self.features


def causal_readout(
    pool_width: int,
    features: int,
    *,
    in_clique: bool,
    y_is_effect: bool,
    sort_features: bool,
    rng: np.random.Generator,
    ledger: RawDrawLedger,
) -> TabICLCausalReadout:
    if (
        type(pool_width) is not int
        or type(features) is not int
        or features < 1
        or pool_width < features + 1
        or any(type(v) is not bool for v in (in_clique, y_is_effect, sort_features))
    ):
        raise ValueError("invalid causal readout geometry")
    start = None
    count = features + 1 if in_clique else pool_width - 1
    if in_clique:
        start = int(
            ledger.draw(
                rng,
                owner=("tabicl-causal-readout",),
                role="clique-start",
                distribution="integers",
                shape=(),
                parameters=(("high", pool_width - features),),
            )
        )
    permutation = ledger.draw(
        rng,
        owner=("tabicl-causal-readout",),
        role="channel-permutation",
        distribution="permutation",
        shape=(count,),
        parameters=(("count", count),),
    )
    values = tuple(int(v) + (start or 0) for v in permutation)
    selected = values[1 : features + 1]
    if len(selected) != features:
        raise ValueError("source readout pool has insufficient feature channels")
    return TabICLCausalReadout(
        pool_width,
        tuple(sorted(selected)) if sort_features else selected,
        pool_width - 1 if y_is_effect else values[0],
        start,
    )


def causal_graph(
    task: LinearRecipe,
    nodes: tuple[FunctionalCausalNode, ...],
    outputs: tuple[int, ...],
    readout: TabICLCausalReadout,
    limits: CausalLimits,
) -> FunctionalCausalRecipe:
    # outputs[0] is the causes; outputs[1] is the excluded first affine layer.
    pool = tuple(
        (node, channel)
        for node in outputs[2:]
        for channel in range(nodes[node].function.output_width)
    )
    if len(pool) != readout.pool_width:
        raise ValueError("causal readout pool differs from compiled hidden states")
    observed = tuple(pool[i] for i in readout.features)
    target = pool[readout.target]
    if target in observed:
        # Preserve the source's clique/effect overlap as a visible deterministic
        # equation, instead of changing the source draw or weakening graph rules.
        node, channel = target
        width = nodes[node].function.output_width
        projection = FrozenLinearFunction((tuple(float(i == channel) for i in range(width)),))
        nodes = (*nodes, FunctionalCausalNode((node,), projection))
        target = (len(nodes) - 1, 0)
    return FunctionalCausalRecipe(task, nodes, observed, (target,), limits)
