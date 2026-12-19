"""Preserve rare sizes and charge the combined A/B/C dollar budget."""

import sys
from importlib import import_module
from typing import Any

import numpy as np
import pytest


@pytest.fixture
def law(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply_audit.size_law")


@pytest.mark.parametrize(("recipe", "width", "rows"), [("M", 76.7, 1312.3), ("L", 43.7, 621.7)])
def test_every_size_has_mass_and_stage_laws_are_table_weighted(
    law: Any, recipe: str, width: float, rows: int
) -> None:
    widths = law.widths(recipe)
    assert widths.sum() == pytest.approx(1)
    assert all(widths[1:] > 0)
    assert len(widths) == 513
    assert np.dot(np.arange(len(widths)), widths) == pytest.approx(width, abs=1.5)
    for cap in (4096, 25000, 60000):
        probabilities = law.heights(recipe, cap)
        floor = 64 if cap == 4096 else 400
        assert probabilities.sum() == pytest.approx(1)
        assert not probabilities[:floor].any()
        assert all(probabilities[floor:] > 0)
        assert len(probabilities) == cap + 1
        if cap == 4096:
            assert np.dot(np.arange(len(probabilities)), probabilities) == pytest.approx(
                rows, abs=4
            )
        else:
            assert np.dot(np.arange(len(probabilities)), probabilities) == pytest.approx(
                (cap - 400) / np.log(cap / 400), abs=0.01
            )


def test_weighted_forward_cost_matches_direct_enumeration(law: Any) -> None:
    rows = np.array([67, 79, 1000, 50125], dtype=np.int64)
    masses = np.full(4, 0.25)
    features = np.array([1, 4, 22, 512], dtype=np.int64)
    probabilities = np.array([0.5, 0.1, 0.3, 0.1])
    demand = import_module("graph_supply.demand")
    for classification in (True, False):
        expected = sum(
            p
            * q
            * demand.forward_flops(
                int(n), int(f), demand.context_size(int(n)), classification, pooled=True
            )
            for p, n in zip(masses, rows, strict=True)
            for q, f in zip(probabilities, features, strict=True)
        )
        assert law.work(rows, masses, features, probabilities, classification) == pytest.approx(
            expected, rel=1e-10
        )


def test_forecast_splits_dollars_keeps_graphs_separate_and_rejects_bad_evidence(law: Any) -> None:
    price = import_module("graph_supply_audit.forecast")
    stage = price.Stage
    rates = [stage(n, 100, 0.01, 0.1) for n in (4096, 25000, 60000)]
    result = price.estimate(rates, 900, cores=24, ram=48, reserve=0.1)
    cost = 0.000747 + 24 * 0.0000131 + 48 * 0.00000222
    expected = [int(900 * 0.90 * s / cost / 0.01) for s in (0.80, 0.14, 0.06)]
    assert [result[k] for k in ("tables_4096", "tables_25000", "tables_60000")] == expected
    assert result["tables"] == sum(expected)
    assert result["minimum_graphs"] == sum(
        (n + 3) // 4 for n in [expected[0] - round(expected[0] * 0.065), *expected[1:]]
    )
    assert result["equal"] == round(expected[0] * 0.065)
    assert result["max_distinct_sources"] == result["tables"]
    assert result["min_distinct_sources"] == result["minimum_graphs"] + result["equal"]
    with pytest.raises(ValueError, match="stage"):
        price.estimate(rates[:2], 900, cores=24, ram=48, reserve=0.1)
    with pytest.raises(ValueError, match="configuration"):
        price.estimate(rates, 900, cores=65, ram=130, reserve=0.1)


def test_law_rejects_a_gap_or_oom_instead_of_renormalizing(law: Any) -> None:
    price = import_module("graph_supply_audit.forecast")
    with pytest.raises(ValueError, match="missing"):
        price.calibrate("M", 4096, {})
    table = {(92, 4, True): dict(status="oom")}
    with pytest.raises(ValueError, match="oom"):
        price.calibrate("M", 4096, table)


def test_forecast_does_not_charge_phantom_rows_below_the_floor(law: Any) -> None:
    price = import_module("graph_supply_audit.forecast")
    sizes = import_module("graph_supply.sizes")
    table = {
        (r.rows, r.width, r.classification): dict(status="complete", mfu=0.08)
        for r in sizes.cases("sizes")
    }
    result = price.calibrate("L", 4096, table)
    assert result.mfu == pytest.approx(0.08)
    assert result.forward / 1e9 == pytest.approx(104.632, abs=0.01)


def test_expected_exposure_counts_all_cells_and_rare_sizes(law: Any) -> None:
    price = import_module("graph_supply_audit.forecast")
    budgets = dict(tables_4096=10000, tables_25000=500, tables_60000=250)
    result = price.exposure("L", budgets)
    expected = 0.0
    for cap, count in zip((4096, 25000, 60000), (10000, 500, 250), strict=True):
        expected += count * float(np.arange(cap + 1) @ law.heights("L", cap))
    width = law.widths("L")
    assert result["rows"] == round(expected)
    assert result["predictor_cells"] == round(expected * float(np.arange(513) @ width))
    assert result["width_512"] == round(10750 * width[512])
    assert result["classification"] + result["regression"] == 10750
    assert 0 < result["above_25k"] < 250
