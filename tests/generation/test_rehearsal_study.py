"""The offline planning page must distinguish cost of coverage from cost of order."""

import copy
import sys
from importlib import import_module
from typing import Any

import pytest


@pytest.fixture
def study(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["docs/verification/rehearsal", *sys.path])
    return import_module("size_study")


def test_budget_uses_stage_specific_weights(study: Any) -> None:
    data = study.data()
    assert len(data) == 3
    for item in data:
        assert sum(r["tables"] for r in item["stages"]) == 1000000
        assert len(item["schedule"]) == 18
    assert data[1]["paper_usd_at_peak"] / 0.30 == pytest.approx(1295.53, abs=0.01)
    assert data[2]["medium_usd_at_peak"] > data[1]["medium_usd_at_peak"]
    gradual = [r for r in data[2]["schedule"] if r["arm"] == "gradual"]
    for field in ("mean_rows", "mean_width"):
        values = [r[field] for r in gradual]
        assert values == sorted(values)


def test_control_and_trial_must_share_an_inventory(study: Any) -> None:
    item = copy.deepcopy(study.data()[1])
    item["schedule"][0]["inventory"] = "wrong"
    with pytest.raises(ValueError, match="inventory"):
        study.check(item["stages"], item["schedule"])
    item = copy.deepcopy(study.data()[0])
    item["schedule"][0]["medium_flops"] += 1
    with pytest.raises(ValueError, match="work"):
        study.check(item["stages"], item["schedule"])


def test_split_changes_tail_coverage_even_at_identical_shapes(study: Any) -> None:
    base, _, wide = study.data()
    for arm in (base, wide):
        assert len(arm["projections"]) == 5
        for split in arm["projections"]:
            assert sum(split["counts"]) == 50000000
            assert all(n % 200 == 0 for n in split["counts"])
            assert sum(split["paper"]) == pytest.approx(split["paper_usd_at_peak"])
            assert split["equal"] == split["counts"][0] // 200 * 13
        assert arm["projections"][0]["paper_usd_at_peak"] == arm["paper_usd_at_peak"]
    original = base["projections"][0]
    middle = base["projections"][1]
    more = wide["projections"][1]
    assert original["over_25000"] == pytest.approx(428 * 120400 / 2400)
    assert middle["over_25000"] == pytest.approx(428 * 250000 / 2400)
    assert more["over_25000"] == pytest.approx(1641 * 250000 / 2400)
    assert middle["long_wide"] == pytest.approx(10 * 250000 / 2400)
    assert more["long_wide"] == pytest.approx(24 * 250000 / 2400)
    assert middle["paper_usd_at_peak"] / 1250 == pytest.approx(0.1025, abs=0.0001)
    assert more["paper_usd_at_peak"] / 1250 == pytest.approx(0.4195, abs=0.0001)
    proposal = base["projections"][-1]
    assert proposal["counts"] == (45000000, 3500000, 1500000)
    proportional = study.project(base["stages"], "initial", proposal["counts"])
    assert proportional["over_25000"] == pytest.approx(267500)
    assert proportional["paper_usd_at_peak"] / 0.3 == pytest.approx(1181.57, abs=0.01)
    assert proposal["scheduled"] is True
    assert proposal["over_25000"] == 264782
    assert proposal["over_50000"] == 55225
    assert proposal["long_wide"] == 3150
    assert proposal["paper_usd_at_peak"] / 0.3 == pytest.approx(1216.30, abs=0.01)
    assert wide["projections"][-1]["paper_usd_at_peak"] / 0.3 == pytest.approx(5035.86, abs=0.01)
    with pytest.raises(ValueError, match="split"):
        study.project(base["stages"], "wrong", (49057200, 822400, 120401))


def test_projection_page_preserves_the_original_planning_table(study: Any) -> None:
    html = study.page()
    ids = {x.split('"')[0] for x in html.split(' id="')[1:]}
    assert {"distribution", "coverage", "projected-coverage", "tilt", "split"} <= ids
    assert len(ids) == html.count(' id="')
    assert "%%" not in html
