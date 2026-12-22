"""The planned stream starts in the production address range, never in the 1M replay."""

import sys
from dataclasses import replace
from importlib import import_module
from itertools import pairwise
from typing import Any

import pytest


@pytest.fixture
def plan(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("pretrain.plan")


@pytest.mark.parametrize(
    ("total", "expected"),
    [
        (40_000_000, (36_400_000, 2_800_000, 800_000)),
        (45_000_000, (40_950_000, 3_150_000, 900_000)),
        (50_000_000, (45_500_000, 3_500_000, 1_000_000)),
    ],
)
def test_complete_campaign_including_the_final_full_shape(
    plan: Any, total: int, expected: tuple[int, ...]
) -> None:
    layout = plan.select(total)
    windows = list(layout.windows())
    assert layout.counts == expected
    assert tuple(sum(w.count for w in windows if w.stage == s) for s in "ABC") == expected
    assert windows[0].first == 0
    assert windows[0].count == 10_000
    assert windows[-1].end == total
    assert len({w.seed for w in windows}) == len(windows)
    assert all(w.end == v.first for w, v in pairwise(windows))
    assert all(
        layout.at(w.first) == w and w.index == i and w.count % 200 == 0
        for i, w in enumerate(windows)
    )
    assert all(w.count % 10000 == 0 for w in windows if w.stage == "A")
    for cursor in (-1, 200, total, True):
        with pytest.raises(ValueError, match="exact start"):
            layout.at(cursor)
    with pytest.raises(ValueError, match="unapproved"):
        replace(layout, counts=(expected[0] + 200, expected[1] - 200, expected[2]))


@pytest.mark.parametrize(
    "total", [None, True, 40.0, 40_000_000.0, 41_000_000, 1_000_000, 0, 50_000_200]
)
def test_no_default_or_arbitrary_campaign(plan: Any, total: object) -> None:
    with pytest.raises(ValueError, match="choose"):
        plan.select(total)


def test_curve_is_slow_continuous_and_moves_both_axes(plan: Any) -> None:
    for stage, start, end in zip(
        "ABC",
        [(512, 24), (1024, 30), (3072, 35)],
        [(1024, 30), (3072, 35), (15750, 44)],
        strict=True,
    ):
        assert plan.target(stage, 0) == start
        assert plan.target(stage, 1) == end
        curve = [plan.target(stage, i / 100) for i in range(101)]
        for col in (0, 1):
            values = [p[col] for p in curve]
            assert all(before < after for before, after in pairwise(values))
            assert values[50] < start[col] + 0.1 * (end[col] - start[col])
            assert values[90] > start[col] + 0.5 * (end[col] - start[col])
    for n in (float("nan"), -0.01, 1.01, True):
        with pytest.raises(ValueError, match="curriculum position"):
            plan.target("A", n)


@pytest.mark.parametrize("total", [40_000_000, 45_000_000, 50_000_000])
def test_max_shape_is_applied_throughout_c_not_a_final_update(plan: Any, total: int) -> None:
    layout = plan.select(total)
    blocks = [(w, layout.anchors(w)) for w in layout.windows() if layout.anchors(w)]
    assert len(blocks) == 100
    assert sum(head for _, heads in blocks for head in heads) == 135
    assert sum(not head for _, heads in blocks for head in heads) == 65
    assert all(w.stage == "C" and len(heads) == 2 for w, heads in blocks)
    c = total * 2 // 100
    assert blocks[0][0].first > total - c * 0.96
    assert blocks[-1][0].end < total - c * 0.04
    assert blocks[-1][0].first - blocks[0][0].first > 0.85 * c


@pytest.mark.parametrize("stage", list("ABC"))
def test_worker_groups_reproduce_real_slots_and_usable_batches(plan: Any, stage: str) -> None:
    layout = plan.select(40_000_000)
    w = next(
        w for w in layout.windows() if w.stage == stage and (stage != "C" or layout.anchors(w))
    )
    case = layout.case(w)
    source = w.case(**plan.POLICY)
    assert case.workers == (61 if stage == "A" else 60)
    assert case.offset == source.offset
    original = source.role
    actual = case.role
    assert [original(i) for i in range(w.count)] == [actual(i) for i in range(w.count)]
    assert sum(original(i)[0] == "equal" for i in range(w.count)) == (650 if stage == "A" else 0)
    groups = case.series()
    assert groups == layout.case(w).series()
    assert sorted(k for g in groups for k in g.slots) == list(range(w.count))
    assert len({g.rows for g in groups}) > 7
    assert len({g.width for g in groups}) > 7
    maximum: list[bool] = []
    for group in groups:
        batch = case.schedule(group).balanced()
        assert batch.peak_gib <= 72
        assert 1 <= batch.batch == len(group.slots) <= case.capacity(group.rows, group.width)
        assert batch.batch * group.rows * (4 * group.width + 8) <= case.page_bytes
        if stage == "A":
            assert batch.batch <= 160
        heads = {bool(actual(slot)[1]) for slot in group.slots}
        assert len(heads) == 1
        if group.rows == 60000 and group.width == 512:
            maximum.extend(bool(actual(slot)[1]) for slot in group.slots)
            assert batch.recompute
    assert sorted(maximum) == sorted(layout.anchors(w))
    with pytest.raises(ValueError, match="production window"):
        layout.case(replace(w, seed=w.seed + 1))


def test_wide_equal_search_starts_before_the_window_drains(plan: Any) -> None:
    from collections import Counter

    cycle = import_module("graph_supply.strata")
    Group = import_module("graph_supply.variable").Group
    # Slot 38833 waited on 13 refusals at 780 x 499 in the second rehearsal.
    assert cycle.role(38833) == ("equal", 8, None)
    early = [Group(410, 16, (i,)) for i in range(306)]
    costly = Group(780, 499, (38833,))
    other = Group(1000, 512, (next(i for i in range(307, 500) if cycle.role(i)[0] != "equal"),))
    old = [*early, other, costly]
    new = plan.dispatch(old)
    assert list(new[:2]) == old[:2]
    assert new.index(costly) < 64
    assert new.index(other) > 64
    assert Counter(new) == Counter(old)
    assert [g for g in new if g != costly] == old[:-1]
