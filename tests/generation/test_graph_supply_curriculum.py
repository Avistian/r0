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
