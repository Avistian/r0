"""Lock every position before generation and isolate ordering from size changes."""

import sys
from collections import Counter
from importlib import import_module
from typing import Any

import pytest


@pytest.fixture
def curriculum(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("rehearsal.next_run.curriculum")


@pytest.mark.parametrize(("stage", "cap"), [("A", 4096), ("B", 25000), ("C", 60000)])
def test_both_policies_prepare_the_same_shape_for_every_source_before_sampling(
    curriculum: Any, stage: str, cap: int
) -> None:
    def unpack(groups: Any) -> dict[int, tuple[int, int]]:
        return {s: (g.rows, g.width) for g in groups for s in g.slots}

    gradual = curriculum.trial(stage, "gradual")
    shuffled = curriculum.trial(stage, "shuffled")
    case = gradual.cases[0]
    groups = gradual.groups
    assert groups == case.series()
    assert gradual.ends == [len(groups)]
    assert unpack(groups) == unpack(shuffled.groups)
    assert groups != shuffled.groups
    assert gradual.inventory == shuffled.inventory
    assert gradual.order != shuffled.order
    assert sorted(s for g in groups for s in g.slots) == list(range(case.count))
    roles = Counter(case.role(s)[0] for s in range(case.count))
    assert roles["equal"] == (case.count * 13 // 200 if stage == "A" else 0)
    for g in groups:
        assert 128 <= g.rows <= cap
        assert 2 <= g.width <= 512
        assert len({bool(case.role(s)[1]) for s in g.slots}) == 1
        assert case.schedule(g).batch == len(g.slots) <= case.capacity(g.rows, g.width)
    # Jitter inside a phase is intentional. A ready tall group cannot win across phases.
    i, j, last = gradual.limits
    assert 0 < i < j < last == len(groups)
    assert gradual.pick(i - 1, {i}) is None
    assert gradual.pick(i - 1, {i + 1, i - 2}) == i - 2
    assert gradual.pick(i, {j, i + 1}) == i + 1
    assert gradual.pick(j - 1, {j + 1}) is None
    assert gradual.pick(last, set()) is None


def test_table_probabilities_anchor_the_modelled_mean_without_erasing_short_examples(
    curriculum: Any,
) -> None:
    for stage, mean in (("A", 2000), ("B", 12500), ("C", 35000)):
        law = curriculum.heights(stage)
        assert sum(law) == pytest.approx(1.0)
        assert min(law) >= 0.0
        assert sum(i * p for i, p in enumerate(law)) == pytest.approx(mean, abs=1.0)
        assert sum(law[: 400 if stage == "A" else 1000]) > 0.03
        assert sum(law[int(0.9 * len(law)) :]) > 0.03
        assert not law.flags.writeable
    with pytest.raises(ValueError, match="unknown curriculum"):
        curriculum.trial("A", "other")
    with pytest.raises(ValueError, match="unknown curriculum"):
        curriculum.trial("D", "gradual")


def test_actual_short_check_guards_against_inverted_size_order(curriculum: Any) -> None:
    gradual = curriculum.trial("A", "gradual")
    early, mid, _ = gradual.limits
    groups = gradual.groups
    for axis in ("rows", "width"):

        def average(seq: Any, axis: str = axis) -> float:
            return sum(getattr(g, axis) * len(g.slots) for g in seq) / sum(
                len(g.slots) for g in seq
            )

        assert average(groups[:early]) < average(groups[mid:])
    assert gradual.total == 10_000
    assert all(c.stage == "A" and c.workers == 61 for c in gradual.cases)
