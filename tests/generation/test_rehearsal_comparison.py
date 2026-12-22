"""A matched development comparison and a projection from measured rehearsal clocks."""

import sys
from importlib import import_module
from typing import Any

import pytest


@pytest.fixture
def prices(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("rehearsal.price_run")


def test_costs_hold_one_full_exit_and_price_all_future_fast_checks(prices: Any) -> None:
    h = dict(
        tables=10000,
        model_s=50,
        active_s=100,
        worker_s=200,
        flops=312e12 * 20,
        capacity_tps=50,
        worker_mfu=0.1,
    )
    r = prices.scale(
        h, target=500000, steps=4000, paper=312e12 * 40, exit_s=70, fast_s=0, fast_check_s=2
    )
    assert r["additional_fast_checks"] == 40
    assert r["active_s"] == 5000
    assert r["worker_s"] == (200 - 70) * 50 + 70 + 40 * 2
    assert r["repeat_all_s"] == 10000
    assert r["supply_floor_s"] == 10000
    assert r["paper_peak_s"] == 2000
    assert r["budgeted_worker_usd"] == pytest.approx(r["worker_s"] * 0.00169196)
    assert r["active_usd"] == pytest.approx(0.00169196 * 5000)
    assert r["at_30_usd"] == pytest.approx(0.00169196 * 2000 / 0.3)
    assert r["paper_min_mfu_1250"] == pytest.approx(0.00169196 * 2000 / 1250)
    assert r["paper_supply_constrained_usd"] == pytest.approx(0.00169196 * 10000)
    with pytest.raises(ValueError, match="interval"):
        prices.scale(
            h, target=500000, steps=4000, paper=312e12 * 40, exit_s=110, fast_s=0, fast_check_s=2
        )


def test_existing_fast_reviews_removed_before_rescaling(prices: Any) -> None:
    h = dict(
        tables=10000, model_s=80, active_s=81, worker_s=110, flops=312e12 * 5, capacity_tps=200
    )
    r = prices.scale(
        h, target=150000, steps=5500, paper=312e12 * 7, exit_s=10, fast_s=3, fast_check_s=3
    )
    assert r["additional_fast_checks"] == 1
    assert r["worker_s"] == 97 * 15 + 10 + 16 * 3
    with pytest.raises(ValueError, match="interval"):
        prices.scale(
            h, target=150000, steps=5500, paper=312e12 * 7, exit_s=10, fast_s=0, fast_check_s=3
        )


def test_cross_inventory_overlap_counts_addresses_and_features_separately(prices: Any) -> None:
    compare = import_module("rehearsal.compare")
    first = {1: b"a", 2: b"b", 3: b"c", 4: b"d"}
    second = {1: b"a", 2: b"x", 5: b"c", 6: b"z"}
    assert compare.overlap(first, second) == dict(
        tables_each=4,
        shared_addresses=2,
        shared_features=2,
        same_address_and_features=1,
        same_address_changed_features=1,
        same_features_changed_address=1,
        distinct_features_across_runs=6,
    )
    with pytest.raises(ValueError, match="inventory"):
        compare.overlap(first, {**second, 100: b"c"})
    with pytest.raises(ValueError, match="inventory"):
        compare.overlap(first, {1: b"a", 2: b"a", 3: b"b", 4: b"c"})


def test_matched_comparison_uses_only_exact_points_and_same_start(prices: Any) -> None:
    compare = import_module("rehearsal.compare")

    def curve(arm: str, values: tuple[int, ...]) -> list[dict[str, Any]]:
        return [
            dict(tables=str(n), weights_sha256=arm if n else "start", panel_sha256="matched")
            for n in values
        ]

    anchors = (0, 100, 1000)
    left = curve("a", anchors)
    right = curve("b", (0, 50, 100, 1000))
    assert list(compare.aligned(left, right, anchors)) == [
        (left[i], right[j]) for i, j in enumerate((0, 2, 3))
    ]
    for key in ("panel_sha256", "weights_sha256"):
        with pytest.raises(ValueError, match="match"):
            list(compare.aligned(left, [dict(right[0], **{key: "other"}), *right[1:]], anchors))
    with pytest.raises(ValueError, match="anchor"):
        list(compare.aligned(left, [right[0], right[1], right[-1]], anchors))


def test_measured_windows_count_examples_and_exposed_wait(prices: Any) -> None:
    timing = import_module("rehearsal.timings")
    rows = [
        dict(rows=n, width=f, count=b, model_s=3, wait_s=1, peak_gib=peak)
        for n, f, b, peak in ((512, 16, 3, 60), (1024, 32, 1, 62), (2048, 64, 2, 70))
    ]
    first, last = timing.measured_windows("A", rows, [4, 2])
    assert first["mean_rows"] == 640
    assert first["mean_width"] == 20
    assert first["mean_cells"] == 14336
    assert first["wait_fraction"] == 0.25
    assert first["start"] == 0
    assert first["peak_gib"] == 62
    assert last["end"] == 6
    assert last["mean_cells"] == 2048 * 64
    with pytest.raises(ValueError, match="window"):
        timing.measured_windows("A", rows, [3, 1, 1, 1])
    with pytest.raises(ValueError, match="window"):
        timing.measured_windows("A", rows, [4, 3])


def test_price_the_elapsed_review_on_the_reserved_worker(prices: Any) -> None:
    # Separate hosts can report different elapsed values for the same review.
    # The worker waits for the response, which includes upload and IPC.
    assert prices.paid_review(dict(seconds="4352.177", worker_seconds="4091.605")) == 4091.605
    assert prices.paid_review(dict(seconds="99.016", worker_seconds="115.185")) == 115.185
    for extra in ({}, {"worker_seconds": "nan"}, {"worker_seconds": "0"}):
        with pytest.raises(ValueError, match="worker"):
            prices.paid_review(dict(seconds="400", **extra))
