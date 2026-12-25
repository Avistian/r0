"""Small independent checks on the work avoided during graph emission."""

import sys
from importlib import import_module
from types import SimpleNamespace
from typing import Any

import pytest
import torch


@pytest.fixture
def fast(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", *sys.path])
    return import_module("graph_supply.categorical")


def test_only_evaluate_distinct_levels_after_fitting_all_rows(fast: Any) -> None:
    seen: list[tuple[str, int]] = []
    rng = torch.Generator().manual_seed(420)
    points = torch.randn(4, 4, generator=rng)
    indices = torch.tensor([2, 1, 0, 3, 0, 2, 0, 2] * 512)
    matrix = points[indices]

    class Tree:
        fitted = False

        def _fit(self, x: torch.Tensor) -> None:
            seen.append(("fit", len(x)))
            self.threshold = x.mean()

        def __call__(self, x: torch.Tensor) -> torch.Tensor:
            seen.append(("predict", len(x)))
            return x > self.threshold

    parent = SimpleNamespace(fitted=True, fct_=Tree())
    result = fast.post_process(parent, matrix, indices, points, (Tree,))
    assert torch.equal(result, matrix > matrix.mean())
    assert seen == [("fit", 4096), ("predict", 4)]
    after = fast.post_process(parent, matrix.flip(0), indices.flip(0), points, (Tree,))
    assert torch.equal(after, result.flip(0))
    assert seen == [("fit", 4096), ("predict", 4)]


def test_row_sensitive_floating_point_projection_keeps_full_matrix(fast: Any) -> None:
    points = torch.arange(20).float().view(5, 4)
    indices = torch.arange(4096) % 5
    x = points[indices]
    calls: list[int] = []

    def op(rows: torch.Tensor) -> torch.Tensor:
        calls.append(len(rows))
        return rows + torch.arange(len(rows)).unsqueeze(1)

    parent = SimpleNamespace(fitted=True, fct_=op)
    before = fast.post_process(parent, x, indices, points, ())
    after = fast.post_process(parent, x, indices, points, ())
    assert calls == [4096, 4096]
    assert torch.equal(before, after)
    assert not torch.equal(before[0], before[5])


def test_rejected_first_target_stops_before_predictor_converters(fast: Any) -> None:
    steps: list[str] = []

    def target(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        steps.append("y")
        return x, torch.zeros(len(x), 1)

    y = SimpleNamespace(_transform=target)
    node = SimpleNamespace(converters_={"y": y})

    def evaluate(node: Any, x: Any, n: int) -> Any:
        labels = node.converters_["y"]._transform(torch.ones(n, 2))[1]
        steps.append("other")
        return x, {"y": labels}

    def reject(values: Any) -> None:
        assert values.shape == (4096,)
        raise ValueError("constant")

    with pytest.raises(ValueError, match="constant"):
        fast.inspect_at_source(evaluate, reject, node, [], 4096)
    assert steps == ["y"]
    assert y._transform is target


@pytest.mark.parametrize("operation", ["sum", "max", "product", "logsumexp"])
def test_wide_parent_reducer_never_retains_an_extra_set_of_projections(
    fast: Any,
    operation: str,
) -> None:
    import weakref

    kernel = import_module("graph_supply.kernels")
    rng = torch.Generator().manual_seed(798)
    inputs = [torch.randn((409, 53), generator=rng) for _ in range(15)]
    expected = torch.stack([x.sin() for x in inputs], dim=0)
    reduce = {
        "sum": torch.sum,
        "product": torch.prod,
        "max": torch.amax,
        "logsumexp": torch.logsumexp,
    }
    oracle = reduce[operation](expected, dim=0)
    living: list[weakref.ReferenceType[torch.Tensor]] = []
    calls: list[int] = []

    def projection(x: torch.Tensor) -> torch.Tensor:
        assert not any(previous() is not None for previous in living)
        calls.append(id(x))
        result = x.sin()
        living.append(weakref.ref(result))
        return result

    fn = SimpleNamespace(op_type_=operation, funcs_=[projection] * 15, out_features=53)
    actual = kernel.aggregate(fn, inputs, scratch=1 << 17)
    assert torch.equal(actual, oracle)
    assert calls == list(map(id, inputs))


@pytest.mark.parametrize("rows", [4096, 1904, 4093])
def test_quadratic_projection_keeps_rows_and_coefficients_intact(
    monkeypatch: pytest.MonkeyPatch, rows: int
) -> None:
    monkeypatch.setattr(sys, "path", ["scripts", *sys.path])
    kernel = import_module("graph_supply.kernels")
    rng = torch.Generator().manual_seed(798)
    points = torch.randn((rows, 21), generator=rng)
    weights = torch.randn((97, 21, 21), generator=rng)
    seen: list[int] = []

    def projection(layer: Any, x: torch.Tensor) -> torch.Tensor:
        assert layer.tensor_3d_ is weights
        seen.append(len(x))
        return torch.einsum("oij,bi,bj->bo", weights, x, x)

    fn = SimpleNamespace(tensor_3d_=weights)
    oracle = projection(fn, points)
    seen.clear()
    limit = 1 << 20
    output = kernel.quadratic(projection, scratch=limit)(fn, points)
    assert sum(seen) == rows
    assert max(seen) * 97 * 21 * 4 <= limit
    torch.testing.assert_close(output, oracle, rtol=0, atol=0)


def test_dense_em_respects_exact_distances_even_when_the_exponent_rounds_to_four(
    fast: Any,
) -> None:
    # Downstream threshold decisions magnify even sub-ULP changes in softmax.
    kernels = import_module("graph_supply.kernels")
    kernels.enable_simd()
    rng = torch.Generator().manual_seed(523)
    x = torch.randn(513, 129, generator=rng)
    centers = torch.randn(501, 129, generator=rng)
    centers[0] = x[0]
    for p in (3.9999999999999813, 4.0, 3.95):
        em = SimpleNamespace(
            x_ind_=centers, p_=p, stds_=torch.ones(501), consts=torch.zeros(501), q_=1.21
        )
        expected = torch.cdist(x, centers, p)
        assert torch.equal(kernels._em_distances(em, x), expected)


def test_meta_category_uses_one_seed_and_one_weighted_draw(fast: Any) -> None:
    """Compare a stream of variable sizes against the full, array-valued distribution."""
    import numpy as np

    seed = 0x7F81_9843
    expected_rng = torch.Generator().manual_seed(seed)
    actual_rng = torch.Generator().manual_seed(seed)
    expected = np.random.RandomState(seed)  # noqa: NPY002 - the pinned worker's legacy stream
    actual = np.random.RandomState(seed)  # noqa: NPY002
    sampler = SimpleNamespace(
        config=SimpleNamespace(meta_sampling_mode="meta", use_corrected_cat_meta_sampling=False),
        globals={},
    )

    def unexpected(*args: object) -> None:
        raise AssertionError("expected the fresh-weight path")

    choose = fast.meta_choice(unexpected, actual, actual_rng)
    for n in (1, 2, 2, 3, 5, 8, 15, 16, 23, 31, 32, 63, 64) * 5:
        name = f"n{n}"
        rng = np.random.default_rng(int(expected.randint(2**31 - 1)))
        params: list[float] = []
        for lo, hi, boundary in ((0.1 / np.log(n + 1), 6, True), (0.0001, 10, False)):
            prob = rng.random()
            mass = np.exp(np.log(0.1) + rng.random() * (np.log(1e4) - np.log(0.1)))
            x = rng.beta(prob * mass, (1 - prob) * mass, size=1)
            if boundary:
                x = np.clip(x * 1.2 - 0.1, 0.0, 1.0)
            params.append(float(np.exp(np.log(lo) + x * (np.log(hi) - np.log(lo)))[0]))
        decay, sigma = params
        logits = torch.randn(1, n, generator=expected_rng) * sigma
        logits -= torch.arange(1, n + 1, dtype=torch.float32).log() * decay
        p = logits[:, torch.randperm(n, generator=expected_rng)].softmax(1)
        p = p / torch.dist(p, torch.zeros_like(p)) * float(n**0.5)
        p = p.squeeze(0) / p.sum()
        index = expected.choice(np.arange(n), p=p.numpy())
        got = choose(sampler, name, n)
        assert type(got) is type(index)
        assert got == index
        torch.testing.assert_close(sampler.globals[name + "__meta_weights"], p, rtol=0, atol=0)
    assert torch.equal(actual_rng.get_state(), expected_rng.get_state())
    assert actual.rand() == expected.rand()


@pytest.mark.parametrize(
    ("mode", "configured", "corrected", "n"),
    [
        ("global", "meta", False, 2),
        ("local", "meta", False, 3),
        ("meta", "local", False, 4),
        ("meta", "meta", True, 2),
        ("meta", "meta", False, 65),
        ("meta", "meta", False, 0),
    ],
)
def test_nonstandard_category_modes_keep_the_original_sampler(
    fast: Any, mode: str, configured: str, corrected: bool, n: int
) -> None:
    sampler = SimpleNamespace(
        config=SimpleNamespace(
            meta_sampling_mode=configured, use_corrected_cat_meta_sampling=corrected
        ),
        globals={},
    )
    record: list[tuple[object, ...]] = []

    def original(*args: object) -> int:
        record.append(args)
        return 42

    choose = fast.meta_choice(original, None, None)
    assert choose(sampler, "token", n, mode) == 42
    assert record == [(sampler, "token", n, mode)]
    assert not sampler.globals


def test_preexisting_meta_key_never_advances_the_stream(fast: Any) -> None:
    sampler = SimpleNamespace(
        config=SimpleNamespace(meta_sampling_mode="meta", use_corrected_cat_meta_sampling=False),
        globals={"existing": 1},
    )

    def original(*args: object) -> int:
        return 0

    assert fast.meta_choice(original, None, None)(sampler, "existing", 2) == 0
    assert sampler.globals == {"existing": 1}


def test_category_quantile_boundary_skips_zero_probability(
    fast: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    def probabilities(n: int, seed: int, generator: object) -> torch.Tensor:
        assert (n, seed) == (4, 17)
        return torch.tensor([0.25, 0.0, 0.5, 0.25])

    def seed(limit: int) -> int:
        assert limit == 2**31 - 1
        return 17

    sampler = SimpleNamespace(
        config=SimpleNamespace(meta_sampling_mode="meta", use_corrected_cat_meta_sampling=False),
        globals={},
    )
    monkeypatch.setattr(fast, "_fresh_probabilities", probabilities)
    legacy = SimpleNamespace(randint=seed, rand=lambda: 0.25)
    assert fast.meta_choice(None, legacy, None)(sampler, "v", 4) == 2
