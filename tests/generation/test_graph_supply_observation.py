"""The observation rule is decided using labeled rows and never a query label."""

import sys
from importlib import import_module
from typing import Any

import numpy as np
import pytest


@pytest.fixture
def obs(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply.observation")


@pytest.mark.parametrize("kind", ["random", "conditional"])
@pytest.mark.parametrize("rate", [0.004, 0.025, 0.10, 0.26])
@pytest.mark.parametrize("categorical", [True, False])
def test_full_size_replays_the_archived_mask(
    obs: Any, kind: str, rate: float, categorical: bool
) -> None:
    original = import_module("mixture367.coverage_policy")
    rng = np.random.default_rng(99821)
    values = rng.integers(0, 7, (4096, 9)).astype(np.float32)
    schema = (7,) * 9 if categorical else (0, 0, 0, 0, 7, 7, 7, 7, 7)
    seed = 2**56 + 217
    reference = original.mask(values, schema, kind, rate, seed)
    actual = obs.apply(values, schema, 3072, obs.Policy(kind, rate, seed))
    assert np.array_equal(reference, actual, equal_nan=True)
    assert np.isfinite(values).all()
    assert actual.dtype == np.float32


def test_context_decision_is_independent_of_missing_or_changed_queries(obs: Any) -> None:
    rng = np.random.default_rng(981)
    x = rng.normal(size=(129, 5)).astype(np.float32)
    x[:8, 0] = 0
    y = rng.integers(0, 2, 96, dtype=np.int64)
    first = obs.context_key(x[:96], y, 0, 2)
    x[0, 0] = -0.0
    x[96:] = 1.0e3
    assert first == obs.context_key(x[:96], y, 0, 2)
    first_mask = obs.apply(x, (0,) * 5, 96, obs.Policy("conditional", 0.26, 7))
    x[96:] = -1.0e3
    second = obs.apply(x, (0,) * 5, 96, obs.Policy("conditional", 0.26, 7))
    assert np.array_equal(first_mask[:96], second[:96], equal_nan=True)
    assert np.isfinite(second).all(0).sum() == 1
    assert np.isnan(second[:96]).any()
    assert obs.context_key(x[:96], 1 - y, 0, 2) != first
    with pytest.raises(ValueError, match="context"):
        obs.context_key(x, y, 0, 2)
    with pytest.raises(ValueError, match="observation"):
        obs.apply(x, (0,), 96, obs.Policy("random", 0.025, 7))
    with pytest.raises(ValueError, match="observation"):
        obs.apply(x, (0,) * 5, 96, obs.Policy("random", 0.9, 7))


def test_six_percent_boundary_uses_hash_bytes_in_frozen_order(obs: Any) -> None:
    assert obs.variant(f"{136:064x}") == obs.Policy("conditional", 0.26, 11568936347863048474)
    assert obs.variant(f"{144:064x}") is None


def test_typed_missingness_requests_keep_frozen_cell_counts(obs: Any) -> None:
    from collections import Counter

    strata = import_module("graph_supply.strata")
    plan = import_module("graph_supply.plan")
    counts: Counter[tuple[str, float]] = Counter()
    for slot in range(10_000):
        group, k, _ = strata.role(slot)
        if group != "typed":
            continue
        job = plan.Job(slot, group, k, 128, 1000 + slot)
        arm, choice = obs.selection(job, np.ones((96, 2)), np.zeros(96), (0, 0))
        counts[arm, choice.rate if choice else 0.0] += 1
        if arm == "supplement" and choice:
            assert choice.seed == job.address
            assert choice.mode == ("random" if choice.rate in (0.004, 0.1) else "conditional")
    assert sum(v for (arm, _), v in counts.items() if arm == "fresh") == 2171
    assert counts["supplement", 0.0] == 649
    assert sum(v for (arm, rate), v in counts.items() if arm == "supplement" and rate) == 680


def test_a_mask_failure_consumes_the_proposal_without_returning_the_complete_table(
    obs: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = import_module("graph_supply.plan")
    x = np.arange(1024, dtype=np.float32).reshape(128, 8)
    y = (x[:, 0] % 3).astype(np.int64)
    job = plan.Job(0, "typed", 3, len(x), 12345)

    def selected(*args: Any) -> Any:
        return "supplement", obs.Policy("conditional", 0.26, job.address)

    def rejected(masked: np.ndarray, *args: Any, **kw: Any) -> None:
        assert np.isnan(masked[:96]).any()
        raise plan.graph.Refused("post-mask control")

    monkeypatch.setattr(obs, "selection", selected)
    monkeypatch.setattr(plan.source, "screen", rejected)
    stats: dict[str, Any] = dict(active=8, pvalue=0.0, filter_s=0.02, oob="accepted")
    with pytest.raises(plan.graph.Refused, match="post-mask control"):
        obs.present(job, x, y, (0,) * 8, 96, stats)
    assert stats["observation"] == obs.VERSION
    assert stats["base_filter_s"] == 0.02
    assert stats["base_oob"] == "accepted"
    assert not {"oob", "pvalue", "filter_s"}.intersection(stats)
    assert stats["masked_cells"] > 0
    assert np.isfinite(x).all()


def test_augmented_inventory_is_opt_in_and_only_in_stage_a(obs: Any) -> None:
    from dataclasses import replace

    curr = import_module("graph_supply.curriculum")
    sizes = import_module("graph_supply.size_law")
    layout = curr.Layout((49_057_200, 822_400, 120_400), seed=3670001)
    first = layout.at(0)
    base = first.case(recipe="C128")
    changed = first.case(recipe=obs.RECIPE)
    assert changed == replace(base, recipe=obs.RECIPE)
    assert first.identity(base.series(), recipe="C128") != first.identity(
        changed.series(), recipe=obs.RECIPE
    )
    for cursor in (49057200, 49879600):
        w = layout.at(cursor)
        assert w.case(recipe=obs.RECIPE) == w.case()
    assert sizes.widths("C128")[1] > 0
    assert sizes.widths(obs.RECIPE)[1] == 0
    assert np.array_equal(sizes.widths(obs.RECIPE)[3:], sizes.widths("C128")[3:])
    assert np.array_equal(sizes.heights(obs.RECIPE, 4096), sizes.heights("C128", 4096))


def test_delivery_screens_the_selected_presentation_again(
    obs: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    plan = import_module("graph_supply.plan")
    n = 256
    values = np.tile(np.arange(n, dtype=np.float32)[:, None], (1, 4))
    labels = values[:, 0].copy()
    calls: list[int] = []

    def draw(*args: Any, **kw: Any) -> Any:
        kw["screen"](values, labels)
        return SimpleNamespace(x=values, y=labels, nodes=1, disjoint_graphs=0)

    def screen(x: np.ndarray, *args: Any, **kw: Any) -> None:
        calls.append(int(np.isnan(x).sum()))
        kw["stats"].update(active=4, pvalue=0.0, filter_s=0.02, oob="accepted")
        if calls[-1]:
            raise plan.graph.Refused("post-mask control")

    def select(*args: Any) -> Any:
        return "supplement", obs.Policy("random", 0.26, 7)

    monkeypatch.setattr(obs, "selection", select)
    monkeypatch.setattr(plan.graph, "draw", draw)
    monkeypatch.setattr(plan.source, "screen", screen)
    job = plan.Job(0, "typed", 0, n, 4)
    outcome, stats = plan.produce(job, width=4, observe=True)
    assert outcome is None
    assert stats["status"] == "refused"
    assert stats["reason"] == "post-mask control"
    assert len(calls) == 2
    assert not calls[0]
    assert calls[1] > 0


@pytest.mark.parametrize(("observed", "screened"), [(True, False), (False, False), (True, True)])
def test_worker_uses_the_selected_recipe_for_all_typed_draws(
    obs: Any, monkeypatch: pytest.MonkeyPatch, observed: bool, screened: bool
) -> None:
    from contextlib import nullcontext
    from dataclasses import asdict, replace
    from types import SimpleNamespace
    from unittest.mock import Mock

    pool = import_module("graph_supply.variable_pool")
    case = pool.cases("linked")[0]
    if observed:
        case = replace(case, recipe=obs.RECIPE)
    if screened:
        case = pool.Screened(**asdict(case))
    seen: list[tuple[int, bool, bool]] = []
    slots = tuple(i for i in range(200) if case.role(i) == ("typed", 2, "rare"))[:4]

    def produce(job: Any, *, width: int, observe: bool = False, **kwargs: Any) -> Any:
        request = pool.plan.graph.Request(
            getattr(job, "origin", job.address), job.rows, (0,) * width, 2
        )
        kwargs["sample"](request, screen=None, inspect_target=None, stats={})
        seen.append((getattr(job, "part", 0), observe, kwargs.get("screened", False)))
        return SimpleNamespace(location=0, scale=1), dict(job.__dict__, status="accepted")

    monkeypatch.setattr(pool.plan.graph, "fitted", Mock(return_value=nullcontext(Mock())))
    monkeypatch.setattr(pool.plan, "produce", produce)
    worker = import_module("graph_supply.variable_worker")
    monkeypatch.setattr(worker.signal, "alarm", Mock())
    task = SimpleNamespace(bundle=pool.variable.Group(256, 4, slots))
    pages = Mock()
    records = worker.generate(Mock(), case, task, pages, pool.variable.make)
    assert [r["slot"] for r in records] == list(slots)
    assert [r["slot"] for r in pages.write.call_args.args[2]] == list(slots)
    assert seen == [(i, observed, screened) for i in range(4)]


def test_supplementary_mode_is_pinned_to_the_source_request(
    obs: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    archive = import_module("graph_supply_audit.observation")
    monkeypatch.setattr(obs, "TEMPLATES", {"rare": (1, 0, 1, 0, 0, 0)})
    base = dict(classes=2, minority=512, identity="A", support_missing=True)
    pair: list[Any] = [
        ({}, "rare", base, False),
        ({}, "fresh", dict(base, support_missing=False), True),
    ]
    result = archive.cells(pair, {"A": SimpleNamespace(mode="random", rate=0.004)})
    assert result[0]["random_004"] == 1
    assert result[0]["fresh"] == 1
    with pytest.raises(ValueError, match="mode mismatch"):
        archive.cells(pair, {"A": SimpleNamespace(mode="conditional", rate=0.004)})
    with pytest.raises(ValueError, match="mask mismatch"):
        archive.cells(pair, {"A": SimpleNamespace(mode="none", rate=0.0)})
    with pytest.raises(ValueError, match="unmatched template"):
        archive.cells(pair[:1], {"A": SimpleNamespace(mode="random", rate=0.004)})
