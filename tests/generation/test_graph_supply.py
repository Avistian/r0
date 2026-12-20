"""No cloud, external archive or GPU is needed for the supply contract tests."""

import sys
from collections.abc import Callable
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from r0.modules import model
from r0.modules.episodes import CompactPredictorView, Feature


@pytest.fixture
def supply(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", [str(Path(__file__).parents[2] / "scripts"), *sys.path])
    return import_module("graph_supply")


@pytest.mark.parametrize("classification", [True, False])
def test_demand_matches_model_matmuls(supply: Any, classification: bool) -> None:
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.utils.flop_counter import FlopCounterMode

    task = "classification" if classification else "regression"
    net = model.TabICLv2(
        model.TabICLv2Config(task=task, profile="cpu", v2_layout=True),
        rng=torch.Generator().manual_seed(7),
    )
    x = np.arange(60, dtype=np.float32).reshape(12, 5)
    view = CompactPredictorView(
        "binary" if classification else "regression",
        tuple(Feature(str(i), "continuous") for i in range(5)),
        x,
        np.ones_like(x, dtype=np.uint8),
        (),
        tuple(map(str, range(12))),
        8,
        tuple(str(i % 2) if classification else float(i) for i in range(8)),
        ("0", "1") if classification else (),
        "declared" if classification else None,
    )
    net.requires_grad_(False)
    with sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as counter:
        net.forward_tables([view])
    actual = counter.get_total_flops()
    assert actual > 0
    assert supply.forward_flops(12, 5, 8, classification, profile="cpu") == actual


def test_demand_covers_learner_limits(supply: Any) -> None:
    assert supply.context_size(60000) == 48000
    assert supply.context_size(4096) == 3072
    assert supply.tables_per_second(4096, 512, 0.50) == pytest.approx(8.421, abs=0.001)
    assert supply.tables_per_second(4096, 512, 0.30) == pytest.approx(5.053, abs=0.001)
    for n, f, c in [(60000, 512, 45000), (60001, 512, 48000), (60000, 513, 48000), (20, 1, 20)]:
        with pytest.raises(ValueError, match="shape"):
            supply.forward_flops(n, f, c, True)


def test_graph_shapes_and_bounded_fit(supply: Any) -> None:
    graph = import_module("graph_supply.graph")
    spec = graph.Request(1, 60000, (0, 3) * 256, 2)
    assert spec.fit_rows == 4096
    assert spec.context == 48000
    assert list(spec.slabs()) == [4096] * 14 + [2656]
    for key, value in (
        ("seed", -1),
        ("rows", 60001),
        ("rows", 0),
        ("rows", True),
        ("levels", (1,)),
        ("levels", (0,) * 513),
        ("classes", 1),
        ("mechanism", "other"),
    ):
        from dataclasses import replace

        with pytest.raises(ValueError, match="graph"):
            replace(spec, **{key: value})


def test_tree_gather_stays_identical(supply: Any) -> None:
    from types import SimpleNamespace

    graph = import_module("graph_supply.kernels")
    rng = torch.Generator().manual_seed(7)
    values = torch.randn(19, 16, 173, generator=rng)
    indices = torch.randint(0, 16, (1067, 19), generator=rng)
    ref = values[torch.arange(19), indices].mean(dim=1)
    actual = graph.leaves(SimpleNamespace(leaf_values_=values), indices, scratch=65536)
    assert torch.equal(actual, ref)


def test_distance_shortlist_keeps_ties_and_tiny_em_masses(supply: Any) -> None:
    from types import SimpleNamespace

    kernel = import_module("graph_supply.kernels")
    kernel.enable_simd()
    rng = torch.Generator().manual_seed(987)
    centers = torch.randn(92, 83, generator=rng)
    centers[1] = centers[0]
    centers[2] = centers[0] + 1e-6
    x = torch.randn(384, 83, generator=rng)
    x[:3] = centers[:3]
    for p in (0.53, 1.01, 3.78):
        dist = torch.cdist(x, centers, p)
        assert torch.equal(kernel.nearest(x, centers, p), dist.argmin(-1))
        if p > 1:
            for scale in (0.07, 3):
                state = SimpleNamespace(
                    x_ind_=centers,
                    p_=p,
                    q_=1.8,
                    stds_=torch.linspace(0.01, scale, len(centers)),
                    consts=torch.zeros(1, len(centers)),
                    out_func_=torch.nn.Identity(),
                )
                expected = torch.softmax(-((dist / state.stds_) ** state.q_), -1)
                assert torch.equal(kernel.evaluate_em(state, x), expected)


def test_isolated_profiler_keeps_refusals_and_crashes(supply: Any) -> None:
    import os

    module = import_module("graph_supply.measure")
    graph = import_module("graph_supply.graph")

    def exercise(i: int) -> dict[str, int]:
        if i == 2:
            raise graph.Refused("blocked")
        if i == 5:
            os._exit(3)
        return dict(value=i)

    results = dict(module.isolate(exercise, (1, 2, 5), workers=2, timeout=5))
    assert results[1]["value"] == 1
    assert results[1]["peak_kib"] > 0
    assert results[2]["status"] == "refused"
    assert results[2]["reason"] == "blocked"
    assert results[5]["status"] == "crash"


def test_parity_checks_each_column_ties_classes_and_oob(supply: Any) -> None:
    parity = import_module("graph_supply.parity")
    x = np.zeros((100, 4), dtype=np.float32)
    y = np.arange(100, dtype=np.int64) % 2
    z = x.copy()
    z[:2, -1] = 100
    labels = y.copy()
    labels[0] = 1
    assert parity.compare(x, y, x, labels, 2, True, True)["passed"]
    assert not parity.compare(x, y, z, labels, 2, True, True)["passed"]
    assert parity.compare(x, y, z, labels, 2, True, True)["max_ks"] == 0.02
    labels[2] = 1
    assert not parity.compare(x, y, x, labels, 2, True, True)["passed"]
    assert not parity.compare(x, y, x, y, 2, False, True)["passed"]
    z[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        parity.compare(x, y, z, labels, 2, True, True)


CounterFixture = tuple[Callable[[torch.Tensor, torch.Tensor, float], torch.Tensor], list[int]]


@pytest.fixture
def distance_work(monkeypatch: pytest.MonkeyPatch) -> CounterFixture:
    """Expose the exact oracle and count candidate pairs sent to it."""
    original = torch.cdist
    pairs: list[int] = []

    def count(a: torch.Tensor, b: torch.Tensor, p: float) -> torch.Tensor:
        result = original(a, b, p)
        pairs.append(result.numel())
        return result

    monkeypatch.setattr(torch, "cdist", count)
    return original, pairs


def test_repeated_discrete_vectors_do_not_expand_dense_distance_work(
    supply: Any, distance_work: CounterFixture
) -> None:
    from types import SimpleNamespace

    kernel = import_module("graph_supply.kernels")
    kernel.enable_simd()
    rng = torch.Generator().manual_seed(971)
    centers = torch.randn((84, 150), generator=rng)
    centers[1::2] = centers[::2]
    base = torch.randn((7, 150), generator=rng)
    x = base[torch.randint(len(base), (938,), generator=rng)]
    original, pairs = distance_work
    dist = original(x, centers, 1.53)
    expected = dist.argmin(-1)
    assert torch.equal(kernel.nearest(x, centers, 1.53), expected)
    assert sum(pairs) <= len(base) * len(centers)
    state = SimpleNamespace(
        x_ind_=centers,
        p_=1.53,
        q_=1.92,
        stds_=torch.full((1, len(centers)), 50.0),
        consts=torch.zeros(1, len(centers)),
        out_func_=torch.nn.Identity(),
    )
    pairs.clear()
    expected = torch.softmax(-((dist / state.stds_) ** state.q_), -1)
    assert torch.equal(kernel.evaluate_em(state, x), expected)
    assert sum(pairs) <= len(base) * len(centers)


def test_em_saturated_rows_skip_dense_refinement_without_changing_assignments(
    supply: Any, distance_work: CounterFixture
) -> None:
    from types import SimpleNamespace

    original, pairs = distance_work
    kernel = import_module("graph_supply.kernels")
    kernel.enable_simd()
    rng = torch.Generator().manual_seed(971)
    centers = torch.randn(79, 127, generator=rng)
    x = torch.randn(384, 127, generator=rng)
    x[:, 6] = 1e17
    x[31:36, 6] = 0
    state = SimpleNamespace(
        x_ind_=centers,
        p_=1.29,
        q_=1.65,
        stds_=torch.linspace(0.99983, 1.00018, len(centers)),
        consts=torch.zeros(1, len(centers)),
        out_func_=torch.nn.Identity(),
    )
    oracle = original(x, centers, state.p_)
    expected = torch.softmax(-((oracle / state.stds_) ** state.q_), -1)
    assert torch.equal(kernel.evaluate_em(state, x), expected)
    assert sum(pairs) < len(x) * len(centers) // 4


def test_categorical_shortlist_bounds_small_width_and_preserves_duplicate_order(
    supply: Any, distance_work: CounterFixture
) -> None:
    original, pairs = distance_work
    kernel = import_module("graph_supply.kernels")
    kernel.enable_simd()
    rng = torch.Generator().manual_seed(420)
    for width in (1, 3, 6, 9, 119):
        x = torch.randn((1200, width), generator=rng)
        centers = torch.randn((29, width), generator=rng)
        centers[5] = centers[0]
        x[0] = centers[0]
        x[1] = (centers[2] + centers[3]) / 2
        for p in (0.50, 0.69, 1.34, 2.994, 3.98):
            pairs.clear()
            expected = original(x, centers, p).argmin(-1)
            assert torch.equal(kernel.nearest(x, centers, p), expected)
            assert sum(pairs) < len(x) * len(centers) // 4
            for scale in (1.0e-16, 1.0e20):
                expected = original(x * scale, centers * scale, p).argmin(-1)
                assert torch.equal(kernel.nearest(x * scale, centers * scale, p), expected)


def test_wide_ambiguous_distances_use_exact_bounds_and_missing_rules(
    supply: Any, distance_work: CounterFixture
) -> None:
    original, pairs = distance_work
    kernel = import_module("graph_supply.kernels")
    kernel.enable_simd()
    rng = torch.Generator().manual_seed(511)
    x = torch.randn((800, 128), generator=rng)
    centers = torch.randn((98, 128), generator=rng)
    for i in range(5):
        a, b = x.clone(), centers.clone()
        if i == 0:
            b[:] = centers[0]
        if i == 1:
            a[:780, 10] = 1e10
        if i == 2:
            b[6, 8] = torch.nan
            a[13, 4] = torch.nan
        if i == 3:
            a[0, 0] = torch.nan
            a[1, 0] = torch.inf
            a[2, 0] = -torch.inf
        if i == 4:
            a[:] = x[0]
        p = 2.826
        pairs.clear()
        expected = original(a, b, p).argmin(-1)
        assert torch.equal(kernel.nearest(a, b, p), expected)
        assert sum(pairs) < len(a) * len(b) // 4


def test_large_em_refines_all_material_logits_and_keeps_low_mass_tail(
    supply: Any, distance_work: CounterFixture
) -> None:
    from types import SimpleNamespace

    original, pairs = distance_work
    kernel = import_module("graph_supply.kernels")
    kernel.enable_simd()
    rng = torch.Generator().manual_seed(765)
    x = torch.randn(512, 144, generator=rng)
    centers = torch.randn(512, 144, generator=rng)
    scale = torch.linspace(0.48, 0.63, len(centers))
    scale[:16] = 3
    state = SimpleNamespace(
        x_ind_=centers,
        p_=2.74,
        q_=1.55,
        stds_=scale,
        consts=-torch.log(scale)[None],
        out_func_=torch.nn.Identity(),
    )
    dist = original(x, centers, state.p_)
    expected = (state.consts - (dist / scale) ** state.q_).softmax(-1)
    z = kernel.evaluate_em(state, x)
    assert sum(pairs) < len(x) * len(centers) // 4
    assert torch.allclose(z, expected, atol=5e-13, rtol=0.0)
    assert (z[:, 16:] > 0).any()
    assert torch.equal(z[:, :16], expected[:, :16])
    weights = torch.randn(512, 32, generator=rng)
    assert torch.equal(z @ weights, expected @ weights)


def test_long_reference_never_invokes_candidate(
    supply: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    parity = import_module("graph_supply.parity")
    example = parity.graph.Request(7, 10000, (0,), 2)
    x = np.arange(10000, dtype=np.float32)[:, None]
    y = np.arange(10000) % 2

    def broken(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("independent oracle called the implementation being checked")

    def reference(request: Any) -> Any:
        assert request is example
        return x, y

    monkeypatch.setattr(parity, "_original", reference)
    for fn in ("draw", "_capture", "_freeze_emission", "_source", "_properties"):
        monkeypatch.setattr(parity.graph, fn, broken)
    data, error = parity._sample(example, True)
    assert error is None
    assert data is not None
    assert np.array_equal(data[0], x)
    assert np.array_equal(data[1], y)
    shifted = x.copy()
    shifted[4096:] += 5000
    assert not parity.compare(*data, shifted, y, 2, True, True)["passed"]


def test_prior_randomness_is_local_to_sampler_modules(supply: Any) -> None:
    from types import SimpleNamespace

    graph = import_module("graph_supply.graph")
    module = SimpleNamespace(np=np, torch=torch)
    global_torch = torch.get_rng_state().clone()
    for _ in range(2):
        with graph.random_streams(8654, [module]) as generator:
            expected = torch.Generator().manual_seed(8654)
            assert generator is not torch.default_generator
            assert np is not module.np
            assert torch is not module.torch
            assert np.allclose(module.np.random.rand(2), [0.36153389, 0.67003094])
            assert torch.equal(module.torch.randn(32), torch.randn(32, generator=expected))
            assert torch.equal(module.torch.randperm(8), torch.randperm(8, generator=expected))
        assert module.torch is torch
        assert module.np is np
    assert torch.equal(global_torch, torch.get_rng_state())


def test_masked_parity_matches_missing_cells_then_counts_only_observations(
    supply: Any,
) -> None:
    parity = import_module("graph_supply.parity")
    x = np.zeros((100, 4), dtype=np.float32)
    y = np.arange(100, dtype=np.int64) % 2
    x[:50, 0] = np.nan
    assert parity.compare(x, y, x, y, 2, True, True, masked=True)["identical"]
    z = x.copy()
    z[-1, 0] = 1.0
    pair = parity.compare(x, y, z, y, 2, True, True, masked=True)
    assert pair["max_ks"] == 0.02
    assert not pair["passed"]
    z[23, 0] = 0.0
    with pytest.raises(ValueError, match="missing"):
        parity.compare(x, y, z, y, 2, True, True, masked=True)


@pytest.mark.parametrize("width", [96, 127, 128, 190, 256, 513])
def test_screening_reorders_axes_only_for_nonnegative_partial_bounds(
    supply: Any,
    width: int,
) -> None:
    kernel = import_module("graph_supply.kernels")
    kernel.enable_simd()
    rng = torch.Generator().manual_seed(width)
    centers = torch.randn((57, width), generator=rng)
    x = torch.randn((820, width), generator=rng)
    # Dominant directions at the end must be screened first. Include ties,
    # copies and rows whose winner only appears at the end of the center list.
    centers[:, -3:] *= 10000
    centers[51] = centers[4]
    x[:57] = centers.flip(0)
    x[58:] = x[58:] + centers[-1]
    for p in (0.50001, 1.273, 3.86):
        expected = torch.cdist(x, centers, p).argmin(-1)
        assert torch.equal(kernel.nearest(x, centers, p), expected)
