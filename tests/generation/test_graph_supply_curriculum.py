"""An offline, seekable 50M-table schedule uses only the measured worker plans."""

import sys
from dataclasses import replace
from importlib import import_module
from typing import Any

import pytest


@pytest.fixture
def curriculum(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply.curriculum")


def test_segments_cover_exactly_50m_slots_in_nonoverlapping_address_ranges(curriculum: Any) -> None:
    layout = curriculum.Layout((49_057_200, 822_400, 120_400), seed=789123)
    segments: list[Any] = list(layout.windows())
    assert len(segments) == 1227 + 343 + 101
    assert len({x.seed for x in segments}) == len(segments)
    assert [s.index for s in segments] == list(range(len(segments)))
    cursor = 0
    for s in segments:
        assert s.first == cursor
        assert layout.at(cursor) == s
        c = s.case()
        assert c.seed == s.seed
        assert c.offset == 2**31 + 42 * cursor
        assert s.end == cursor + c.count
        assert c.count % 200 == 0
        assert c.stage == s.stage
        assert (c.workers, c.pages, c.recipe) == {
            "A": (61, 64, "C1024"),
            "B": (16, 16, "C"),
            "C": (12, 16, "C"),
        }[s.stage]
        assert c.offset + 42 * c.count <= 2**32
        cursor = s.end
    assert cursor == 50_000_000
    assert [s.count for s in segments if s.end in (49_057_200, 49_879_600, cursor)] == [
        17_200,
        1600,
        400,
    ]
    for wrong in (True, -1, 200, 40_001, cursor, cursor - 200):
        with pytest.raises(ValueError, match="start of a window"):
            layout.at(wrong)


@pytest.mark.parametrize(
    "counts",
    [
        (1, 399, 49_999_600),
        (0, 600, 49_999_400),
        (200,) * 3,
        (200, 49_999_800),
        (200, 200, 49_999_600.0),
    ],
)
def test_bad_allocations_refused(curriculum: Any, counts: tuple[float, ...]) -> None:
    with pytest.raises(ValueError, match="allocation"):
        curriculum.Layout(counts, seed=3)


def test_window_identity_rejects_mixed_plan_and_stale_group_hash(curriculum: Any) -> None:
    layout = curriculum.Layout((49_999_200, 400, 400), seed=7)
    last = layout.at(49_999_600)
    batches = last.case().series()
    proof = last.identity(batches)
    again = layout.at(49_999_600)
    assert again.identity(again.case().series()) == proof
    assert replace(last, seed=9).identity(batches) != proof
    assert replace(last, first=last.first - 400).identity(batches) != proof
    assert last.identity(batches[::-1]) != proof
    with pytest.raises(ValueError, match="table slots"):
        last.identity(batches[:-1])
    with pytest.raises(ValueError, match="table slots"):
        last.identity(
            [replace(batches[0], slots=(batches[-1].slots[0], *batches[0].slots[1:])), *batches[1:]]
        )


def test_audit_accounts_for_real_slots_true_dimensions_and_counter(curriculum: Any) -> None:
    audit = import_module("graph_supply_audit.curriculum")
    demand = import_module("graph_supply.demand")
    layout = curriculum.Layout((400, 400, 49_999_200), seed=998)
    for first, equal, positive in ((0, 26, 268), (400, 0, 270), (800, 0, 810)):
        window = layout.at(first)
        case = window.case()
        groups = case.series()
        result = audit.measure(window)
        assert result["tables"] == sum(len(g.slots) for g in groups) == case.count
        assert result["equal"] == equal
        assert result["classification"] == positive
        assert result["shape_sha256"] == window.identity(groups)
        assert result["max_page_bytes"] == max(
            g.rows * len(g.slots) * (4 * g.width + 8) for g in groups
        )
        assert result["max_page_bytes"] <= case.page_bytes
        assert result["flops"] == sum(
            3
            * demand.batch_forward_flops(
                g.rows,
                g.width,
                demand.context_size(g.rows),
                bool(case.role(g.slots[0])[1]),
                len(g.slots),
                case.schedule(g).balanced().options()["schedule"],
            )
            for g in groups
        )
        assert result["width_ge_128"] == sum(len(g.slots) for g in groups if g.width >= 128)
        assert result["above_4096"] == sum(len(g.slots) for g in groups if g.rows > 4096)


def test_inventory_rejects_tampered_addresses_or_quotas(curriculum: Any) -> None:
    audit = import_module("graph_supply_audit.curriculum")
    layout = curriculum.Layout((400, 400, 49_999_200), seed=998)
    sample = audit.inventory(layout)
    assert audit.validate(sample, 998) == layout
    for name in (
        "seed_begin",
        "seed_end_exclusive",
        "tables",
        "equal",
        "classification",
        "first",
        "end",
        "cap",
        "regression",
    ):
        bad = [dict(row) for row in sample]
        bad[1][name] += 1
        with pytest.raises(ValueError, match="inventory"):
            audit.validate(bad, 998)


def test_price_and_layout_use_same_worker_plan_and_same_slots(curriculum: Any) -> None:
    audit = import_module("graph_supply_audit.curriculum")
    case = curriculum.variable_pool.cases("linked")[0]
    layout = curriculum.Layout((400, 400, 49_999_200), seed=3670001)
    first = layout.at(0)
    v = first.case(recipe="C128")
    assert v == replace(case, count=400, seed=first.seed, offset=2**31)
    assert v.series() == replace(v, workers=61).series()
    assert v.workers == 53
    entries = [
        audit.measure(window, recipe="C128") for window in (first, layout.at(400), layout.at(800))
    ]
    assert [r["workers"] for r in entries] == [53, 16, 12]


def test_stage_chains_are_a_partition_even_after_interruption(curriculum: Any) -> None:
    layout = curriculum.Layout((49_057_200, 822_400, 120_400), seed=3670001)
    ordered = list(layout.windows())
    for width in (1, 2, 3, 6, 12):
        joined = list(layout.chains(width))
        assert [x for group in joined for x in group] == ordered
        assert all(len({x.stage for x in group}) == 1 for group in joined)
        assert all(len(group) == 1 for group in joined if group[0].stage != "A")
        assert len(joined) == (1227 + width - 1) // width + 343 + 101
        for cursor in (40_000, 80_000, 49_040_000, 49_057_200, 49_879_600, 49_999_600):
            resumed = list(layout.chains(width, cursor=cursor))
            assert resumed[0][0] == layout.at(cursor)
            assert resumed == [
                tuple(x for x in g if x.first >= cursor) for g in joined if g[-1].first >= cursor
            ]
    for bad in (0, -1, True, 4, 13):
        with pytest.raises(ValueError, match="chain"):
            list(layout.chains(bad))
    with pytest.raises(ValueError, match="start of a window"):
        list(layout.chains(3, cursor=200))
    last = curriculum.Layout((49_999_600, 200, 200), seed=2)
    chain = list(last.chains(3))[-3]
    assert [w.count for w in chain] == [40000, 39600]


def test_audit_measures_the_actual_linked_plan_without_reordering(curriculum: Any) -> None:
    audit = import_module("graph_supply_audit.curriculum")
    layout = curriculum.Layout((49_057_200, 822_400, 120_400), seed=3670001)
    first, second, third = next(layout.chains(3))
    chain = tuple(
        replace(w, first=400 * i, count=400) for i, w in enumerate((first, second, third))
    )
    records = audit.measure_chain(chain, recipe="C128")
    assert [audit.measure(w, recipe="C128") for w in chain] == records
    assert all(r["workers"] == 53 for r in records)
    with pytest.raises(ValueError, match="incompatible generation"):
        audit.measure_chain(chain[::-1], recipe="C128")
    with pytest.raises(ValueError, match="ordered inventory"):
        audit.summarize(layout, records)


def test_long_chains_align_to_each_stage_even_after_a_resume(curriculum: Any) -> None:
    layout = curriculum.Layout((49_057_200, 822_400, 120_400), seed=3670001)
    groups = list(layout.chains(3, later_width=3))
    assert len(groups) == 409 + 115 + 34
    assert [w for block in groups for w in block] == list(layout.windows())
    assert all(len({w.stage for w in block}) == 1 for block in groups)
    assert [w.count for w in groups[523]] == [1600]
    assert [w.count for w in groups[524]] == [1200] * 3
    assert [w.count for w in groups[-1]] == [1200, 400]
    for width in (1, 2, 3):
        parts = list(layout.chains(2, later_width=width))
        for cursor in (49_059_600, 49_878_000, 49_880_800, 49_999_600):
            actual = list(layout.chains(2, cursor=cursor, later_width=width))
            assert actual == [
                tuple(w for w in g if w.first >= cursor) for g in parts if g[-1].first >= cursor
            ]
    for bad in (0, 4, True, 1.0):
        with pytest.raises(ValueError, match="chain"):
            list(layout.chains(1, later_width=bad))


def test_long_chain_preserves_individual_plan_receipts(curriculum: Any) -> None:
    audit = import_module("graph_supply_audit.curriculum")
    layout = curriculum.Layout((49_057_200, 822_400, 120_400), seed=3670001)
    for position in (49_057_200, 49_879_600):
        rows = next(layout.chains(3, later_width=3, cursor=position))
        assert len(rows) == 3
        assert audit.measure_chain(rows, recipe="C128M6") == [
            audit.measure(w, recipe="C128M6") for w in rows
        ]


@pytest.mark.parametrize(("width", "expected"), [(6, 205), (12, 103)])
def test_longer_refills_keep_existing_stage_boundaries_and_interior_cursors(
    curriculum: Any, width: int, expected: int
) -> None:
    layout = curriculum.Layout((49_057_200, 822_400, 120_400), seed=3670001)
    groups = list(layout.chains(width, later_width=3))
    assert len(groups) == expected + 115 + 34
    assert [w for group in groups for w in group] == list(layout.windows())
    assert [w.count for w in groups[expected - 1]] == [40000, 40000, 17200]
    assert [w.stage for w in groups[expected]] == ["B"] * 3
    assert groups[-1][-1].end == 50_000_000
    for pos in (1, width - 1, width, width + 1, expected * width - width):
        cursor = 40000 * pos
        block = next(layout.chains(width, later_width=3, cursor=cursor))
        assert block == groups[pos // width][pos % width :]
    with pytest.raises(ValueError, match="chain"):
        list(layout.chains(3, later_width=width))
