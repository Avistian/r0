"""The order comparison may change time of exposure, never the training examples."""

import sys
from collections import Counter
from importlib import import_module
from typing import Any

import pytest


@pytest.fixture
def ramp(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("rehearsal.ramp")


def test_midrank_uses_table_counts_and_respects_ties(ramp: Any) -> None:
    items = [(345, 9), (126, 10), (345, 1)]
    assert ramp.midrank(items) == [0.75, 0.25, 0.75]
    with pytest.raises(ValueError, match="count"):
        ramp.midrank([(128, -1)])


def test_pacing_order_is_deterministic_with_a_mixed_tail(ramp: Any) -> None:
    pairs = [(128 + 40 * i, 4 + i, 4 + i % 4) for i in range(80)] * 25
    order: list[int] = ramp.order(pairs, seed=3, gradual=True)
    shuffled = ramp.order(pairs, seed=3, gradual=False)
    assert sorted(order) == sorted(shuffled) == list(range(len(pairs)))
    assert order == ramp.order(pairs, seed=3, gradual=True)
    assert order != shuffled
    assert order != ramp.order(pairs, seed=4, gradual=True)
    means: list[float] = []
    for part in (order[:600], order[600:1200], order[1200:]):
        widths = Counter(pairs[i][1] for i in part)
        assert min(widths) < 10
        assert max(widths) > 76
        means.append(sum(f * n for f, n in widths.items()) / len(part))
    assert means[0] < means[1] < means[2]


def test_atomic_blocks_preserve_partial_steps_and_every_batch(ramp: Any) -> None:
    groups = [
        ramp.Batch(0, 100, 6, 9, 10),
        ramp.Batch(1, 512, 16, 24, 80),
        ramp.Batch(2, 8192, 128, 40, 6300),
        ramp.Batch(3, 256, 2, 7, 5),
    ]
    blocks = list(ramp.pack(groups, 32))
    assert [len(block) for block in blocks] == [2, 1, 1]
    assert [g for block in blocks for g in block] == groups
    assert ramp.shape(blocks[0]) == ((100 * 9 + 512 * 24) / 33, (6 * 9 + 16 * 24) / 33, 33)
    with pytest.raises(ValueError, match="target"):
        list(ramp.pack(groups, 0))


def test_orders_match_the_input_work_and_all_shape_counts(ramp: Any) -> None:
    def batches(start: int) -> list[tuple[Any]]:
        return [(ramp.Batch(start + i, 700 + 20 * i, 4 + i, 40, 5200 + i),) for i in range(120)]

    items = {True: batches(0), False: batches(120)}
    a, b = [list(ramp.paired("A", "original", items, "sha", gradual=k)) for k in (False, True)]
    for x in (a, b):
        assert len(x) == 3
        assert x[0]["population"] == "original"
        assert sum(r["steps"] for r in x) == 240
        assert sum(r["tables"] for r in x) == 240 * 40
        assert sum(r["classification"] for r in x) == 120 * 40
        assert sum(r["medium_flops"] for r in x) == 2 * sum(range(5200, 5320))
    assert a[0]["inventory"] == b[0]["inventory"]
    assert a[0]["sequence"] != b[0]["sequence"]
