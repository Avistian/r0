"""Shape-cue measurements only train on independent sampler seeds."""

import sys
from collections import Counter
from importlib import import_module

import pytest


def test_rule_fits_the_first_fold_and_handles_no_support(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    cues = import_module("graph_supply_audit.association")
    train = Counter({("a", True): 9, ("a", False): 2, ("b", True): 1, ("b", False): 18})
    assert cues.score(train, train) == pytest.approx(0.90)
    assert cues.score(train, Counter({("b", True): 10, ("a", False): 20})) == 0
    assert cues.score(train, Counter({("c", True): 10, ("c", False): 20})) == 0.5
    assert cues.score(train, Counter({("b", False): 20})) is None


def test_preassignment_exposes_a_shape_cue_on_the_seeded_workload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    cues = import_module("graph_supply_audit.association")
    v = import_module("graph_supply.variable")
    # Use the same dimensions, change only the role assignment.
    groups = v.series("L", 10000, 36741)
    before = cues.observations(groups)
    after = cues.observations(v.assign(groups))
    key = "typed or equal among under 128"
    assert cues.totals(before[key])[1] > 0
    assert cues.totals(after[key])[1] == 0
    assert cues.totals(before["typed"]) == cues.totals(after["typed"])


@pytest.mark.parametrize("recipe", ["C", "C128M6"])
def test_shape_comparison_keeps_both_folds_on_the_requested_law(
    recipe: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    cues = import_module("graph_supply_audit.association")
    sizes = import_module("graph_supply.variable")
    calls: list[tuple[str, int, int, bool]] = []

    def record(recipe: str, count: int, seed: int, *, calibrated: bool) -> list[object]:
        calls.append((recipe, count, seed, calibrated))
        return []

    monkeypatch.setattr(sizes, "series", record)

    cues.run(2, base=31415, recipe=recipe)
    assert calls == [(recipe, 10000, 31415 + i, True) for i in range(4)]
