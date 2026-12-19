"""Only synthetic features and labeled prefixes may drive the live response."""

import sys
from collections import Counter
from importlib import import_module
from typing import Any

import numpy as np
import pytest


@pytest.fixture
def route(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply.routing")


def test_every_block_has_both_routed_groups(route: Any) -> None:
    plan = import_module("graph_supply.plan")
    for n in (4096, 60000):
        draw = plan.Plan(n, offset=4000)
        families = Counter(draw.issue(i).group for i in range(200))
        assert families["history"] >= 39
        assert families["nine-wide"] >= 39
        assert families["equal"] == (13 if n == 4096 else 0)


@pytest.mark.parametrize("classes", [0, 2, 7, 10])
@pytest.mark.parametrize("role", ["nine-wide", "history"])
def test_routed_observations_are_real_and_use_only_prefix(
    route: Any, role: str, classes: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = import_module("graph_supply.plan")
    source = import_module("graph_supply.source")
    rng = np.random.default_rng(77)
    x = rng.standard_normal((10000, 32), dtype=np.float32)
    y = (
        rng.integers(classes, size=len(x))
        if classes
        else rng.standard_normal(len(x), dtype=np.float32)
    )
    stats: dict[str, Any] = {}

    def weak(pair: Any, *, train: int, context: int, fp32: bool) -> tuple[int, float]:
        assert len(pair[1][0]) == len(pair[1][1]) == context == 4096
        assert train == 2048
        assert fp32 is True
        return pair[0], -0.5

    monkeypatch.setattr(source, "_signal", weak)
    for i in range(100):
        job = plan.Job(i, role, classes, len(x), 1020000000 + i)
        if role == "history" and route.history_family(job.address)[0] == "graph-augmented":
            continue
        try:
            a, b = route.render(job, x, y, stats)
        except source.Refused as error:
            if "narrow" not in str(error):
                raise
            continue
        break
    else:
        raise AssertionError("all response addresses refused")
    assert a.shape == x.shape
    assert b.shape == y.shape
    assert a.dtype == x.dtype
    assert b.dtype == y.dtype
    assert not np.array_equal(b, y)
    assert stats["operation"] != "native"
    if role == "nine-wide":
        assert stats["routing_rows"] == 2048
    if classes:
        assert len(np.unique(b[:4096])) == classes
    x[4096:] *= -7
    y[4096:] = 0
    _, changed = route.render(job, x, y, {})
    np.testing.assert_array_equal(b[:4096], changed[:4096])


def test_native_routing_depends_on_actual_signal(
    route: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = import_module("graph_supply.plan")
    source = import_module("graph_supply.source")
    job = plan.Job(70, "nine-wide", 2, 4096, 1020020000)
    x = np.arange(4096 * 5, dtype=np.float32).reshape(-1, 5)
    y = np.arange(len(x)) % 2

    def strong(pair: Any, **kwargs: Any) -> tuple[int, float]:
        return pair[0], 0.99

    monkeypatch.setattr(source, "_signal", strong)
    stats: dict[str, Any] = {}
    _, result = route.render(job, x, y, stats)
    np.testing.assert_array_equal(result, y)
    assert stats["operation"] == "native"
    assert 0.5 < stats["cutoff"] < 0.7
    assert stats["routing_rows"] == 2048


@pytest.mark.parametrize("n", [4096, 10000, 60000])
def test_response_columns_match_original_fp32_order_with_bounded_fits(
    route: Any, n: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    from r0.modules.generation import mixture_numeric

    pilot = import_module("mixture367.pilot_response")
    x = np.random.default_rng(5500).standard_normal((n, 24), dtype=np.float32)
    fit = min(4096, n * 3 // 4)
    x[::151, 2] = np.nan
    x[:, 1] = 0
    x[fit:, :] *= 30
    rng = np.random.default_rng(753)
    values = np.tanh(mixture_numeric(x, fit) * 0.8)
    spread = values[:fit].std(axis=0)
    pool = np.flatnonzero(spread >= np.median(spread))
    idx = rng.choice(pool, 4, replace=len(pool) < 4)
    expected = (values[:, idx] * rng.choice([-1, 1], 4).astype(np.float32)).T
    sizes: list[int] = []

    def calibrate(rows: Any, context: int) -> Any:
        sizes.append(len(rows))
        assert context <= 4096
        return mixture_numeric(rows, context)

    monkeypatch.setattr(pilot, "mixture_numeric", calibrate)
    result = pilot._terms(x, fit, np.random.default_rng(753))
    np.testing.assert_array_equal(result, expected)
    assert max(sizes) <= 4096
    if n > 4096:
        with pytest.raises(ValueError, match="4096"):
            pilot._terms(x, n - 1, rng)


def test_scheduled_parity_compares_real_jobs_and_unmodified_filter(
    route: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    audit = import_module("graph_supply.scheduled")
    cases = list(audit.cases(4096, offset=100000))
    assert Counter(j.group for j in cases) == {
        "typed": 70,
        "native": 39,
        "history": 39,
        "nine-wide": 39,
    }
    tall = list(audit.cases(60000, offset=200000))
    assert len(tall) == 32
    assert len({j.address for j in tall}) == 32
    q = next(j for j in cases if j.group == "nine-wide" and j.classes == 0)
    x = np.arange(4096 * 512, dtype=np.float32).reshape(4096, 512)
    y = np.arange(4096, dtype=np.float32)
    calls: list[tuple[str, int]] = []

    def inputs(job: Any, *, width: int) -> tuple[int, ...]:
        assert width == 512
        return (0,) * width

    def draw(request: Any, reference: bool) -> Any:
        calls.append(("baseline" if reference else "new", request.seed))
        return (x, y), None

    def baseline(data: Any, target: Any, cls: bool, *, fp32: bool) -> Any:
        calls.append(("sklearn", len(data)))
        return 0.1, "unpredictable"

    def fast(data: Any, target: Any, cls: bool, *, fp32: bool) -> Any:
        calls.append(("candidate", len(data)))
        return 0.0, "accepted"

    def signal(pair: Any, *, train: int, context: int, fp32: bool) -> Any:
        calls.append(("score", train))
        assert context == 3072
        return 0, 1.0

    monkeypatch.setattr(audit.plan, "levels", inputs)
    monkeypatch.setattr(audit.parity, "_sample", draw)
    monkeypatch.setattr(audit.parity, "gate", baseline)
    monkeypatch.setattr(audit.forest, "gate", fast)
    monkeypatch.setattr(audit, "routing_signal", signal)
    monkeypatch.setattr(route.source, "_signal", signal)
    result = audit.paired(q)
    assert result["identical"]
    assert not result["passed"]
    assert calls.count(("score", 2048)) == 2
    assert ("sklearn", 3072) in calls
    assert ("candidate", 3072) in calls
    assert ("baseline", q.address) in calls
    assert ("new", q.address) in calls


@pytest.mark.parametrize(("context", "fit"), [(48, 32), (176, 117), (3072, 2048), (4096, 2048)])
@pytest.mark.parametrize("classes", [0, 2])
def test_scheduled_reference_keeps_a_real_holdout_at_short_lengths(
    context: int, fit: int, classes: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    from r0.modules.generation import routing_signal

    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    audit = import_module("graph_supply.scheduled")
    x = np.arange((context + 60) * 3, dtype=np.float32).reshape(-1, 3)
    y = (x[:, 0] > context * 1.5).astype(np.int64) if classes else np.sin(x[:, 0])

    def observe(data: Any, target: Any) -> float:
        return float(audit._reference_score(data, target, classes, context, {}))

    expected = routing_signal((int(bool(classes)), (x, y)), train=fit, context=context, fp32=True)[
        1
    ]
    assert observe(x, y) == expected
    x[context:] = np.nan
    y[context:] = 0
    assert observe(x, y) == expected
