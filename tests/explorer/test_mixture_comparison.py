"""Declared plan deltas stay read-only and preserve exact documents and identities."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.explorer import ExplorerSession


def _plan(first: int, second: int, total: int = 100) -> g.CoveragePlan:
    request = g.RunRequest(
        p.LinearRecipe(rows=16, context_rows=8, features=1, signal_features=1, active_features=1),
        seed=3,
        count=1,
        max_seconds=30,
        max_bytes=8 * 1024**2,
    )
    return g.CoveragePlan(
        (
            g.CoverageStratum("a", request, weight=first, minimum=0),
            g.CoverageStratum("b", replace(request, seed=4), weight=second, minimum=0),
        ),
        total=total,
        start=2**53 + 7,
        require_fresh=False,
    )


def test_public_comparison_60_40_to_30_70_retains_exact_plans(tmp_path: Path) -> None:
    session = ExplorerSession(tmp_path)
    before, after = _plan(60, 40).to_json(), _plan(30, 70).to_json()
    result = session.request("mixture_view", {"plan_json": before, "comparison_plan_json": after})
    view = result["mixture_comparison"]
    assert [(r["before_count"], r["after_count"]) for r in view["strata"]] == [(60, 30), (40, 70)]
    assert view["strata"][0]["share_delta"] == pytest.approx(-0.3)
    assert view["reallocated_share"] == pytest.approx(0.3)
    assert view["before"]["planned"]["strata"][0]["start"] == str(2**53 + 7)
    exact = json.loads(result["mixture_comparison_json"])
    assert exact["before_plan_json"] == before
    assert exact["after_plan_json"] == after
    assert exact["before"]["planned"]["strata"][0]["start"] == 2**53 + 7
    assert session.task is None
    assert list(tmp_path.iterdir()) == []


def test_different_totals_added_removed_and_changed_request(tmp_path: Path) -> None:
    before = _plan(60, 40)
    after = _plan(30, 70, total=200)
    after = replace(
        after,
        strata=(
            replace(after.strata[0], request=replace(after.strata[0].request, seed=8)),
            replace(after.strata[1], key="c"),
        ),
    )
    result = ExplorerSession(tmp_path).request(
        "mixture_view", {"plan_json": before.to_json(), "comparison_plan_json": after.to_json()}
    )["mixture_comparison"]
    rows = {r["stratum"]: r for r in result["strata"]}
    assert rows["a"]["before_count"] == rows["a"]["after_count"] == 60
    assert rows["a"]["before_share"] == 0.6
    assert rows["a"]["after_share"] == 0.3
    assert rows["a"]["request_changed"] is True
    assert rows["b"]["presence"] == "removed"
    assert rows["c"]["presence"] == "added"


@pytest.mark.parametrize("invalid", ["not JSON", "{}", "", None])
def test_invalid_comparison_document_has_no_side_effect(tmp_path: Path, invalid: object) -> None:
    session = ExplorerSession(tmp_path)
    with pytest.raises(ValueError, match="plan|JSON|Expecting|coverage document"):
        session.request(
            "mixture_view", {"plan_json": _plan(60, 40).to_json(), "comparison_plan_json": invalid}
        )
    assert session.task is None
    assert list(tmp_path.iterdir()) == []
