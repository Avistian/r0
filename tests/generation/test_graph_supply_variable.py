"""An address determines a table, never padding or a substitute task."""

import sys
from collections import Counter
from importlib import import_module
from typing import Any

import numpy as np
import pytest


@pytest.fixture
def variable(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply.variable")


@pytest.mark.parametrize("fraction", range(4))
@pytest.mark.parametrize("width", [1, 2, 7, 128, 512])
def test_variable_conditions_and_declared_schema_are_reproducible(
    variable: Any, fraction: int, width: int
) -> None:
    plan = import_module("graph_supply.plan")
    item = plan.Job(0, "typed", 2, 733, 1_000_061_200 + fraction)
    first = plan.levels(item, width=width)
    assert first == plan.levels(item, width=width)
    assert len(first) == width
    assert sum(k > 0 for k in first) == (fraction * width) // 4
    if width == 512:
        assert first == plan.levels(item)


def test_balance_matches_legacy_boundaries_and_never_uses_queries(variable: Any) -> None:
    mix = import_module("graph_supply.strata")
    assert mix.bounds(3072) == (32, 612)
    for n in (48, 321, 3072):
        lo, hi = mix.bounds(n)
        assert 1 < lo <= hi < n // 2
        y = np.zeros(n + 100, np.int64)
        y[:lo] = 1
        y[n:] = 1
        assert mix.check(y, "rare", context=n) == lo
        y[lo:hi] = 1
        assert mix.check(y, "rare", context=n) == hi
        y[hi] = 1
        assert mix.check(y, "other", context=n) == hi + 1
        with pytest.raises(ValueError, match="outside"):
            mix.check(y, "rare", context=n)


def test_series_has_both_heads_exact_quotas_real_widths_and_no_oversized_batch(
    variable: Any,
) -> None:
    mix = import_module("graph_supply.strata")
    packages = variable.series("L", 10000, 68133)
    assert packages == variable.series("L", 10000, 68133)
    assert packages != variable.series("L", 10000, 68134)
    slots: list[int] = []
    shapes: set[tuple[int, int]] = set()
    for part in packages:
        assert len(part.slots) <= variable.capacity(part.rows, part.width)
        assert len({bool(mix.role(i)[1]) for i in part.slots}) == 1
        slots.extend(part.slots)
        shapes.add((part.rows, part.width))
    assert sorted(slots) == list(range(10000))
    assert len(shapes) > 100
    assert Counter(mix.role(i) for i in slots) == mix.quotas(10000)
    assert all(64 <= n <= 4096 and 1 <= f <= 512 for n, f in shapes)
    assert any(n % 16 and f % 8 for n, f in shapes)
    assert variable.capacity(4096, 512) == 1
    assert variable.capacity(92, 370) <= 32
    assert variable.capacity(92, 4) >= 128
    with pytest.raises(ValueError, match="size"):
        variable.capacity(4096, 513)


def test_bundles_share_only_compatible_binary_draws_and_refuse_visibly(
    variable: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    mix = import_module("graph_supply.strata")
    slots = tuple(i for i in range(200) if mix.role(i)[2] == "rare")[:5]
    other = next(i for i in range(200) if mix.role(i)[0] == "native")
    part = variable.Group(85, 7, (*slots, other))
    work = list(variable.bundles(part))
    assert {t for item in work for t in item.slots} == set(part.slots)
    assert sorted(len(item.slots) for item in work) == [1, 1, 4]
    bundle = next(item for item in work if len(item.slots) == 4)
    seen: list[dict[str, Any]] = []

    def fake(self: Any, job: Any, *, width: int) -> tuple[Any, dict[str, Any]]:
        assert width == 7
        assert job.rows == 85
        if len(seen) == 1:
            return None, dict(**vars(job), status="refused", reason="deliberate")
        return job.slot, dict(**vars(job), status="accepted")

    monkeypatch.setattr(variable.reuse.Producer, "__call__", fake)
    samples = variable.make(bundle, count=200, offset=1000000, emit=seen.append)
    assert samples == list(bundle.slots)
    assert [r["status"] for r in seen] == [
        "accepted",
        "refused",
        "accepted",
        "accepted",
        "accepted",
    ]
    assert seen[1]["part"] == 1
    assert seen[1]["origin"] == seen[0]["address"]
    assert seen[1]["slot"] == seen[2]["slot"]
    assert "part" not in seen[2]
    assert seen[3]["origin"] == seen[4]["origin"] == seen[2]["address"]
    assert len({r["address"] for r in seen}) == len(seen)
    assert seen[4]["part"] == 2


def test_shuffled_slots_and_retry_sequences_have_increasing_continuation_addresses(
    variable: Any,
) -> None:
    slots = tuple(i for i in range(600) if variable.strata.role(i)[2] == "rare")[:4]
    b = next(variable.bundles(variable.Group(652, 7, slots[::-1])))
    assert set(b.slots) == set(slots)
    sequence = [
        variable.issue(slot, 652, 600, 0, attempt, None).address
        for page in range(variable.LIMIT // variable.PAGE_ATTEMPTS)
        for slot in b.slots
        for pos in range(variable.PAGE_ATTEMPTS)
        for attempt in (page * variable.PAGE_ATTEMPTS + pos,)
    ]
    assert sequence == sorted(set(sequence))


def test_preassignment_preserves_shapes_and_all_roles_without_inspecting_targets(
    variable: Any,
) -> None:
    for seed in (36741, 36742, 36743):
        groups = variable.series("L", 10000, seed)
        arranged = variable.assign(groups)
        assert arranged == variable.assign(groups)
        assert arranged != groups
        assert sorted(s for g in arranged for s in g.slots) == list(range(10000))
        for before, after in zip(groups, arranged, strict=True):
            assert (after.rows, after.width, len(after.slots)) == (
                before.rows,
                before.width,
                len(before.slots),
            )
            head = bool(variable.strata.role(before.slots[0])[1])
            for s in after.slots:
                source, classes, _ = variable.strata.role(s)
                assert bool(classes) == head
                if source in ("typed", "equal"):
                    assert after.rows >= 128
                    assert after.width <= after.rows // 2
                    assert after.rows >= 32 * classes
                if source == "native":
                    assert after.rows >= 12 * classes
    slot = next(s for s in range(200) if variable.strata.role(s)[0] == "typed")
    with pytest.raises(ValueError, match="no eligible"):
        variable.assign([variable.Group(64, 512, (slot,))])


def test_original_refusals_are_retained_before_bounded_extension(
    variable: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[dict[str, Any]] = []

    def force(self: Any, job: Any, *, width: int) -> tuple[Any, dict[str, Any]]:
        assert (job.slot, job.group, job.classes, job.rows, width) == (9870, "equal", 7, 68, 17)
        if len(seen) < 185:
            return None, dict(**vars(job), status="refused", reason="deliberate")
        return job.slot, dict(**vars(job), status="accepted")

    monkeypatch.setattr(variable.reuse.Producer, "__call__", force)
    group = variable.Group(68, 17, (9870,))
    assert variable.make(group, count=10000, offset=80_100_000, emit=seen.append) == [9870]
    assert [r["address"] for r in seen[:128]] == list(range(81_373_230, 81_373_358))
    assert seen[-1]["address"] == 81_373_230 + 1_290_000 + 57
    assert [r["attempt"] for r in seen] == list(range(186))
    assert sum(r["status"] == "refused" for r in seen) == 185
    with pytest.raises(ValueError, match="proposal range"):
        variable.issue(9870, 68, 10000, 80_100_000, variable.LIMIT, None)


def test_late_acceptance_cannot_be_reused_backwards(variable: Any) -> None:
    a, b = [i for i in range(600) if variable.strata.role(i)[2] == "rare"][:2]
    first = variable.issue(a, 68, 600, 0, 128, None)
    second = variable.issue(b, 68, 600, 0, 0, vars(first))
    assert second.address < first.address
    assert not hasattr(second, "origin")
    assert type(second) is type(first)
