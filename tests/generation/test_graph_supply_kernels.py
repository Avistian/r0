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


def test_dense_fourth_power_uses_the_fp32_exponent_and_respects_the_em_probabilities(
    fast: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    kernels = import_module("graph_supply.kernels")
    kernels.enable_simd()
    rng = torch.Generator().manual_seed(523)
    x = torch.randn(513, 129, generator=rng)
    centers = torch.randn(501, 129, generator=rng)
    centers[0] = x[0]
    p = 3.9999999999999813
    expected = torch.cdist(x, centers, p)
    assert torch.equal(expected, torch.cdist(x, centers, 4.0))
    em = SimpleNamespace(
        x_ind_=centers, p_=p, stds_=torch.ones(501), consts=torch.zeros(501), q_=1.21
    )
    distance = torch.cdist
    calls: list[float] = []

    def track(a: torch.Tensor, b: torch.Tensor, p: float) -> torch.Tensor:
        calls.append(p)
        return distance(a, b, p)

    monkeypatch.setattr(torch, "cdist", track)
    actual = kernels._em_distances(em, x)
    assert not calls
    assert actual[0, 0].item() == 0
    torch.testing.assert_close(actual, expected, rtol=3e-6, atol=2e-6)
    torch.testing.assert_close(
        (-(actual**1.21)).softmax(-1), (-(expected**1.21)).softmax(-1), rtol=1e-5, atol=1e-6
    )
    em.p_ = 3.95
    kernels._em_distances(em, x)
    assert calls == [3.95]
