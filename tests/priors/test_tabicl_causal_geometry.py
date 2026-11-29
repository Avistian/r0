"""Independent pinned causal geometry/readout oracles and compiler atomicity.

Source: soda-inria/tabicl@9530bd65a7b806f6ad4f9f4335af745577e9d3cc,
prior/_mlp_scm.py:154-191,220-283. NumPy stream fixtures are r0 adaptations.
"""

from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

import numpy as np
import pytest

from r0.modules.priors.lib.causal_activations import CausalActivation
from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.frozen_function_primitives import FrozenLinearFunction
from r0.modules.priors.lib.functional_causal_evaluation import functional_values
from r0.modules.priors.lib.functional_causal_node import FunctionalCausalNode
from r0.modules.priors.lib.generator_snapshot import snapshot_generator
from r0.modules.priors.lib.joint_root_base import JointRootBase
from r0.modules.priors.lib.linear import LinearRecipe
from r0.modules.priors.lib.network_innovation_plan import (
    NetworkInnovationPlan,
    NetworkInnovationStage,
)
from r0.modules.priors.lib.network_recipe import NetworkRecipe
from r0.modules.priors.lib.raw_draw_capture import RawDrawLedger
from r0.modules.priors.lib.raw_draw_records import RawDrawLimits
from r0.modules.priors.lib.structural_network import (
    FrozenNetworkFunction,
    NetworkAffine,
    NetworkBlock,
)
from r0.modules.priors.lib.tabicl_causal_geometry import (
    TabICLCausalReadout,
    causal_graph,
    causal_network_request,
    causal_noise_plan,
    causal_readout,
)
from r0.modules.priors.lib.tabicl_group_prior import (
    sample_tabicl_group_prior,
    sample_tabicl_subgroup,
)
from r0.modules.priors.lib.tabicl_population_network import population_context
from r0.modules.priors.lib.tabicl_sequential import compile_tabicl_calibrated_network


@pytest.mark.parametrize("disable_outer", [False, True])
def test_compiler_final_carrier_rejection_rolls_back_activation_rng(
    monkeypatch: pytest.MonkeyPatch, disable_outer: bool
):
    import r0.modules.priors.lib.tabicl_sequential as module

    task = LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2)
    function = FrozenNetworkFunction(
        2,
        (
            NetworkBlock(
                (0,),
                (
                    NetworkAffine(
                        ((1.0, 0.0), (0.0, 1.0), (1.0, 1.0)), (0.0, 0.0, 0.0), placement="before"
                    ),
                ),
            ),
            NetworkBlock((1,), (NetworkAffine(((1.0, 1.0, 1.0),), (0.0,), placement="before"),)),
        ),
    )
    source = NetworkRecipe(task, function)
    plan = NetworkInnovationPlan(
        (None, NetworkInnovationStage((0.0,), (0.1,))), profile="tabicl-9530bd6-placement"
    )

    def reject(*args: Any, **kwargs: Any):
        raise ValueError("final carrier rejected")

    monkeypatch.setattr(module, "FunctionalCausalRecipe", reject)
    if disable_outer:
        original_transaction = module.raw_transactions
        calls = 0

        @contextmanager
        def without_outer(*args: Any, **kwargs: Any) -> Generator[Any]:
            nonlocal calls
            calls += 1
            if calls == 1:
                yield args[0], None
            else:
                with original_transaction(*args, **kwargs) as owned:
                    yield owned

        monkeypatch.setattr(module, "raw_transactions", without_outer)
    rng = np.random.default_rng(18)
    before = snapshot_generator(rng)
    with pytest.raises(ValueError, match="final carrier rejected"):
        compile_tabicl_calibrated_network(
            source,
            plan,
            calibration_seed=33,
            calibration_task_id=0,
            calibration_rows=16,
            rng=rng,
            random_functions=False,
            scale=False,
            diverse=False,
        )
    assert (snapshot_generator(rng) == before) is (not disable_outer)


@pytest.mark.parametrize(("seed", "features"), [(0, 2), (0, 15), (1, 13), (3, 2)])
def test_causal_width_floor_causes_and_mask_controls(seed: int, features: int):
    subgroup = causal_subgroup(seed)
    task = LinearRecipe(
        rows=16,
        context_rows=8,
        features=features,
        signal_features=features,
        active_features=features,
    )
    request = causal_network_request(subgroup, task, CausalLimits(), RawDrawLimits())
    expected_width = max(int(subgroup.value("hidden_dim")), 2 * features + 1)
    assert request.widths == (expected_width,) * int(subgroup.value("num_layers"))
    assert request.input_width == int(subgroup.value("num_causes"))
    assert request.input_width != features
    assert request.widths[-1] != 1  # No noncausal scalar-output block is appended.
    block = subgroup.group.switch("block_wise_dropout")
    assert request.families == (("block-sparse",) if block else ("individual-sparse",))
    assert request.mask_profile == ("tabicl-block" if block else "tabicl-individual")
    assert request.placement == "before"
    assert request.activations == (CausalActivation(),)
    assert request.weight_scale == subgroup.value("init_std")
    assert request.dropout == subgroup.dropout
    assert not request.fan_in
    assert not request.output_activation


def causal_subgroup(seed: int):
    group = sample_tabicl_group_prior(0, rng=np.random.default_rng(seed), is_causal=True)
    return sample_tabicl_subgroup(group, 0, rng=np.random.default_rng(1), mechanism_policy="mlp")


@pytest.mark.parametrize("engine", ["PCG64", "PCG64DXSM", "Philox", "SFC64", "MT19937"])
@pytest.mark.parametrize("seed", [0, 2])
def test_noise_first_layer_exemption_and_per_channel_law(engine: str, seed: int):
    subgroup = causal_subgroup(seed)
    factory = getattr(np.random, engine)
    rng, oracle = np.random.Generator(factory(33)), np.random.Generator(factory(33))
    ledger = RawDrawLedger()
    with ledger.transactions({"noise": rng}) as (streams, capture):
        plan = causal_noise_plan(subgroup, (5, 5, 5), streams["noise"], capture)
    assert plan.stages[0] is None
    pre_sample = subgroup.group.switch("pre_sample_noise_std")
    for stage in plan.stages[1:]:
        assert stage is not None
        expected = (
            np.abs(oracle.normal(0, subgroup.value("noise_std"), 5))
            if pre_sample
            else np.full(5, subgroup.value("noise_std"))
        )
        np.testing.assert_array_equal(stage.scales, expected)
        assert stage.means == (0.0,) * 5
        assert stage.placement == "post-block"
    assert snapshot_generator(rng) == snapshot_generator(oracle)
    assert len(ledger.freeze()) == (2 if pre_sample else 0)


@pytest.mark.parametrize("engine", ["PCG64", "PCG64DXSM", "Philox", "SFC64", "MT19937"])
@pytest.mark.parametrize("in_clique", [False, True])
@pytest.mark.parametrize("y_is_effect", [False, True])
@pytest.mark.parametrize("sort_features", [False, True])
def test_readout_flags_independent_index_oracle(
    engine: str, in_clique: bool, y_is_effect: bool, sort_features: bool
):
    factory = getattr(np.random, engine)
    rng, oracle = np.random.Generator(factory(17)), np.random.Generator(factory(17))
    ledger = RawDrawLedger()
    with ledger.transactions({"readout": rng}) as (streams, capture):
        result = causal_readout(
            21,
            4,
            in_clique=in_clique,
            y_is_effect=y_is_effect,
            sort_features=sort_features,
            rng=streams["readout"],
            ledger=capture,
        )
    if in_clique:
        start = int(oracle.integers(17))
        ordered = start + oracle.permutation(5)
    else:
        start = None
        ordered = oracle.permutation(20)  # Source excludes final pool coordinate before selection.
    selected = ordered[1:5]
    expected_target = 20 if y_is_effect else int(ordered[0])
    if sort_features:
        selected = np.sort(selected)
    assert result.features == tuple(map(int, selected))
    assert result.target == expected_target
    assert result.clique_start == start
    assert result.overlap == (expected_target in selected)
    assert snapshot_generator(rng) == snapshot_generator(oracle)
    assert len(ledger.freeze()) == (2 if in_clique else 1)
    if not in_clique:
        assert 20 not in result.features
        if not y_is_effect:
            assert result.target != 20


@pytest.mark.parametrize("start", [0, 6])
def test_clique_inclusive_endpoints_and_effect_overlap(start: int, monkeypatch: pytest.MonkeyPatch):
    ledger = RawDrawLedger()

    def draw(rng: np.random.Generator, *, role: str, parameters: Any = (), **kwargs: Any):
        if role == "clique-start":
            assert parameters == (("high", 7),)
            return np.asarray(start)
        assert role == "channel-permutation"
        assert parameters == (("count", 3),)
        return np.array([0, 1, 2])

    monkeypatch.setattr(ledger, "draw", draw)
    result = causal_readout(
        9,
        2,
        in_clique=True,
        y_is_effect=True,
        sort_features=False,
        rng=np.random.default_rng(1),
        ledger=ledger,
    )
    assert result.features == (start + 1, start + 2)
    assert result.target == 8
    assert result.overlap is (start == 6)


@pytest.mark.parametrize("overlap", [False, True])
def test_pool_excludes_causes_first_affine_and_preserves_overlap_alias(overlap: bool):
    # C=3, H=5, F=2. Explicit affine/noise nodes expose mapping independently.
    identity = tuple(tuple(float(i == j) for j in range(5)) for i in range(5))
    first = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 1.0, 0.0), (0.0, 1.0, 1.0))
    nodes = (
        FunctionalCausalNode(
            (),
            FrozenLinearFunction(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))),
            JointRootBase("gaussian", 3),
        ),
        FunctionalCausalNode((0,), FrozenLinearFunction(first)),
        FunctionalCausalNode((1,), FrozenLinearFunction(identity)),
        FunctionalCausalNode((2,), FrozenLinearFunction(identity)),
        FunctionalCausalNode((3,), FrozenLinearFunction(identity)),
        FunctionalCausalNode((4,), FrozenLinearFunction(identity)),
    )
    task = LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2)
    readout = TabICLCausalReadout(10, (9, 2) if overlap else (0, 6), 9, 7 if overlap else None)
    graph = causal_graph(task, nodes, (0, 1, 3, 5), readout, CausalLimits())
    assert graph.observed == (((5, 4), (3, 2)) if overlap else ((3, 0), (5, 1)))
    assert graph.target == (((6, 0),) if overlap else ((5, 4),))
    assert len(graph.nodes) == (7 if overlap else 6)
    if overlap:
        assert graph.nodes[-1].parents == (5,)
        assert graph.nodes[-1].function == FrozenLinearFunction(((0.0, 0.0, 0.0, 0.0, 1.0),))
        assert not graph.nodes[-1].noise_scale
    roots = np.arange(48, dtype=np.float64).reshape(16, 3)
    context = population_context(tuple(tuple(map(float, row)) for row in roots), 33, 0)
    values = functional_values(
        graph, lambda *keys: np.random.default_rng(1), "cpu", root_populations=context
    )
    hidden = roots @ np.asarray(first).T
    np.testing.assert_array_equal(
        values[graph.target[0][0]][:, graph.target[0][1]].numpy(), hidden[:, 4]
    )
    if overlap:
        np.testing.assert_array_equal(values[6][:, 0].numpy(), values[5][:, 4].numpy())
