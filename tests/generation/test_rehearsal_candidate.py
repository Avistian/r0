"""The proposed allocation is an offline inventory, separate from the control."""

import sys
from importlib import import_module
from typing import Any

import pytest


@pytest.fixture
def candidate(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("rehearsal.candidate")


@pytest.mark.parametrize("scale", [1, 50])
def test_candidate_changes_stage_doses_only(candidate: Any, scale: int) -> None:
    windows = list(candidate.windows(scale))
    expected = [900000 * scale, 70000 * scale, 30000 * scale]
    assert [sum(w.count for w in windows if w.stage == key) for key in "ABC"] == expected
    assert len({w.seed for w in windows}) == len(windows)
    assert all(w.count % 200 == 0 for w in windows)
    assert all(a.end == b.first for a, b in zip(windows[:-1], windows[1:], strict=True))
    assert windows[0].first == (candidate.campaign.REHEARSAL if scale == 1 else 0)
    assert windows[-1].end == windows[0].first + scale * 1000000
    assert candidate.plan.COUNTS == (981200, 16400, 2400)
    if scale == 1:
        assert windows[0] == candidate.plan.selected("A")[0]
    with pytest.raises(ValueError, match="scale"):
        list(candidate.windows(2))


def test_bounded_summary_matches_independent_group_count(candidate: Any) -> None:
    windows = [w for w in candidate.windows(1) if w.stage == "B"][:3]
    prepared = [candidate.plan.case(w) for w in windows]
    brute = candidate.height.summarize("candidate", [(c, c.series()) for c in prepared])
    result = candidate.summarize(windows)
    for k in (
        "tables",
        "classifications",
        "medium_flops",
        "paper_flops",
        "mean_rows",
        "long_wide",
        "over_10000",
        "batches",
        "all_chains_fit_pages",
        "median_rows",
    ):
        assert result[k] == brute[k]
    with pytest.raises(ValueError, match="window"):
        candidate.summarize([windows[0], windows[2]])


def test_projection_charges_a_full_review_once_and_accounts_for_short_jobs(candidate: Any) -> None:
    stage = dict(
        stage="C", tables=30000, windows=25, medium_flops=12 * 10**15, paper_flops=42 * 10**15
    )
    h = dict(stage="C", tables=2400, active_s=500, worker_s=4800, flops=10**15, capacity_tps=8)
    d = candidate.forecast(stage, h, jobs=1, exit_s=4200)
    assert d["calls"] == 13
    assert d["active_s"] == pytest.approx(6000)
    assert d["worker_s"] == pytest.approx(6000 + 100 * 13 + 4200)
    assert d["worker_usd"] == pytest.approx(11500 * 0.00169196)
    assert d["table_scaled_active_usd"] == pytest.approx(6250 * 0.00169196)
    assert d["paper_at_30_usd"] == pytest.approx(42e15 / 312e12 / 0.30 * 0.00169196)
    for change in (dict(stage="A"), dict(active_s=610), dict(flops=-1)):
        with pytest.raises(ValueError, match="baseline"):
            candidate.forecast(stage, dict(h, **change), jobs=1, exit_s=4200)
    with pytest.raises(ValueError, match="baseline"):
        candidate.forecast(stage, h, jobs=0, exit_s=4200)


def test_forecast_does_not_repeat_the_final_review_per_window(candidate: Any) -> None:
    stage = dict(
        stage="A",
        windows="24",
        tables="900000",
        medium_flops="2000000000000000",
        paper_flops="4000000000000000",
    )
    h = dict(
        stage="A",
        tables="981200",
        active_s="80",
        worker_s="120",
        flops="1000000000000000",
        capacity_tps="10000",
    )
    jobs = [dict(stage="A", exit_code=x) for x in ("0", "0", "1")]
    reviews = [
        dict(stage="A", scope="A", stage_updates="0", seconds="100"),
        dict(stage="A", scope="fast", stage_updates="5000", seconds="4"),
        dict(stage="A", scope="A", stage_updates="6200", seconds="20"),
    ]
    row = candidate.estimate(stage, [h], jobs, reviews)
    assert row["calls"] == 9
    assert row["worker_s"] == pytest.approx(160 + 90 + 20)
    with pytest.raises(ValueError, match="exit"):
        candidate.estimate(stage, [h], jobs, reviews[:-1])
    with pytest.raises(ValueError, match="exit"):
        candidate.estimate(stage, [h], jobs, [*reviews, reviews[-1]])
    with pytest.raises(ValueError, match="timing"):
        candidate.estimate(stage, [h, h], jobs, reviews)


def test_short_shape_matching_uses_only_pretraining_plan_metadata(candidate: Any) -> None:
    sizing = import_module("rehearsal.next_run.match")
    control = dict(rows=4000, features=12, cells=60000, medium_flops=12_000, over_2048=200)
    sample = dict(rows=80, features=0.24, cells=1200, medium_flops=240, over_2048=4)
    assert sizing.distance("A", control, sample) == 0
    assert sizing.distance("A", control, dict(sample, seconds=77, loss=0.6, refused=3)) == 0
    assert sizing.distance("A", control, dict(sample, rows=160)) == pytest.approx(5**-0.5)
    assert sizing.distance("A", control, dict(sample, over_2048=0)) == pytest.approx(5**-0.5)
    with pytest.raises(ValueError, match="reference"):
        sizing.distance("A", dict(control, features=0), sample)
    assert (
        "scripts/rehearsal/next_run/match.py"
        not in import_module("rehearsal.next_run.launch").PAYLOAD
    )
