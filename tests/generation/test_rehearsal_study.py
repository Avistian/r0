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
