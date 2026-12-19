"""Synthetic-only tests for the actual producer and paced consumer."""

import sys
from importlib import import_module
from typing import Any

import numpy as np
import pytest


@pytest.fixture
def source(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", *sys.path])
    return import_module("graph_supply.source")


def test_packed_rows_match_typed_model_without_query_labels(source: Any) -> None:
    rng = np.random.default_rng(59)
    x = rng.standard_normal((32, 8), dtype=np.float32)
    x[:, 0] = np.arange(32) % 3
    x[9, 0] = np.nan
    x[13, 3] = np.nan
    y = (np.arange(32) % 2).astype(np.int64)
    levels = (3,) + (0,) * 7
    packed = source.prepare(x, y, levels, 2, 24)
    assert packed.values.shape == (32, 8)
    assert packed.values.dtype == np.float32
    assert np.isfinite(packed.values).all()
    assert packed.values[9, 0] == packed.values[13, 3] == 0
    assert packed.values[0, 0] != packed.values[1, 0]
    np.testing.assert_array_equal(packed.support, y[:24])
    np.testing.assert_array_equal(packed.labels, y[24:])
    other = y.copy()
    other[24:] = 1 - y[24:]
    revised = source.prepare(x, other, levels, 2, 24)
    np.testing.assert_array_equal(packed.values, revised.values)
    np.testing.assert_array_equal(packed.support, revised.support)
    assert (packed.labels != revised.labels).all()


def test_oob_and_routing_never_fit_past_first_4096(
    source: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, int, int, bool]] = []

    def oob(x: Any, y: Any, _classification: bool, *, fp32: bool) -> tuple[float, str]:
        calls.append(("oob", len(x), len(y), fp32))
        return 0.0, "accepted"

    def route(pair: Any, *, train: int, context: int, fp32: bool) -> tuple[int, float]:
        calls.append(("routing", train, context, fp32))
        assert len(pair[1][0]) == len(pair[1][1]) == context
        return 0, 0.1

    monkeypatch.setattr(source, "gate", oob)
    monkeypatch.setattr(source, "_signal", route)
    x = np.arange(60000 * 3, dtype=np.float32).reshape(60000, 3)
    y = (np.arange(60000) % 2).astype(np.int64)
    x[4096:] = np.nan
    source.screen(x, y, (0, 0, 0), 2, 48000, route=True, stats={})
    assert calls == [("routing", 2048, 4096, True), ("oob", 4096, 4096, True)]
    with pytest.raises(source.Refused, match="constant"):
        source.screen(x, np.zeros_like(y), (0, 0, 0), 2, 48000, route=False, stats={})


def test_delivery_plan_locks_accepted_share_and_unique_attempts(source: Any) -> None:
    from collections import Counter

    m = import_module("graph_supply.plan")
    plan = m.Plan(4096, offset=0)
    requests = [plan.issue(i) for i in range(600)]
    assert Counter(q.group for q in requests) == {
        "typed": 210,
        "native": 117,
        "routed": 234,
        "equal": 39,
    }
    assert sum(not q.classes for q in requests) == 201
    for i in range(0, 600, 200):
        assert sum(q.group == "equal" for q in requests[i : i + 200]) == 13
    again = [plan.issue(i) for i in range(600)]
    assert all(
        (a.group, a.classes) == (b.group, b.classes) for a, b in zip(requests, again, strict=True)
    )
    assert len({(q.group, q.address) for q in requests + again}) == 1200
    assert {q.address % 576 for q in requests + again if q.group == "equal"} == set(range(78))
    for height in (10000, 10240, 25000, 60000):
        tall = m.Plan(height, offset=500000)
        assert all(tall.issue(i).group != "equal" for i in range(400))
    with pytest.raises(ValueError, match="invalid delivery plan"):
        m.Plan(4095, offset=0)


def test_refused_proposal_has_visible_address_without_fallback(
    source: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    m = import_module("graph_supply.plan")
    plan = m.Plan(4096, offset=0)
    request = next(q for i in range(200) if (q := plan.issue(i)).group == "equal")

    def refuse(q: Any) -> None:
        raise source.Refused("synthetic refused")

    monkeypatch.setattr(m.equal, "raw", refuse)
    example, stats = m.produce(request)
    assert example is None
    assert stats["status"] == "refused"
    assert stats["reason"] == "synthetic refused"
    assert stats["address"] == request.address
    assert stats["family"]
    assert stats["group"] == "equal"
    assert stats["rows"] == 4096
    assert stats["wall"] > 0
