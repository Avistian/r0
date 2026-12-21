"""Medium-model batch predictions must be distinct from paper-model calibrations."""

import sys
from importlib import import_module
from typing import Any

import pytest


@pytest.fixture
def packing(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("rehearsal.next_run.packing")


def test_medium_targets_real_capacity_without_changing_paper_control(packing: Any) -> None:
    old = import_module("graph_supply.step_schedule")
    for n, f in ((512, 16), (1024, 64), (2000, 32), (4096, 256)):
        baseline = old.resident_capacity(n, f)
        before = packing.resident(n, f, baseline)
        candidate = packing.select(n, f)
        assert before < 42
        assert candidate.batch > baseline
        assert 60 < candidate.peak_gib <= 70
        assert not candidate.recompute
        assert old.resident_capacity(n, f) == baseline
    assert old.measured(4096, 512).batch == 2


def test_long_schedule_uses_real_axes_and_bounds_staging(packing: Any) -> None:
    for rows in (128, 512, 1024, 2048, 4096, 4097, 10000, 25000, 26500, 60000):
        for width in (2, 4, 19, 62, 129, 256, 511, 512):
            selected = packing.select(rows, width)
            assert selected.rows == rows
            assert selected.width == width
            assert 0 < selected.peak_gib <= 72.0
            assert 1 <= selected.columns <= width
            assert 1 <= selected.row_tile <= min(rows * selected.batch, 65535)
            assert selected.batch * rows * (4 * width + 8) <= packing.page(rows)
            actual = packing.select(rows, width, batch=1)
            assert actual.batch == 1
            assert actual.peak_gib <= selected.peak_gib + 1e-6
            with pytest.raises(ValueError, match="capacity"):
                packing.select(rows, width, batch=selected.batch + 1)
    for n in (10000, 25000, 60000):
        chosen = packing.select(n, 512)
        assert chosen.batch in (1, 2)
        assert chosen.options()["schedule"].recompute


def test_never_advertise_unverified_shape_or_model_as_calibrated(packing: Any) -> None:
    for pair in ((127, 2), (60_001, 128), (1024, 0), (1024, 513), (1024, True)):
        with pytest.raises(ValueError, match="envelope"):
            packing.select(*pair)
    with pytest.raises(ValueError, match="profile"):
        packing.select(4096, 64, profile="paper")
