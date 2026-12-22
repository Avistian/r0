"""An explicit choice and every window digest must survive the offline handoff."""

import sys
from importlib import import_module
from pathlib import Path
from typing import Any

import pytest


@pytest.fixture
def prepare(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("pretrain.prepare")


@pytest.mark.parametrize(
    "args", [[], ["--tables", "1000000"], ["--tables", "50000000", "--jobs", "0"]]
)
def test_no_implicit_size_or_invalid_workers(prepare: Any, args: list[str], tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        prepare.main([*args, "--out", str(tmp_path / "plan")])
    assert not (tmp_path / "plan").exists()


def test_never_overwrite_an_inventory(prepare: Any, tmp_path: Path) -> None:
    with pytest.raises(FileExistsError):
        prepare.main(["--tables", "40000000", "--out", str(tmp_path)])


def test_wrong_shape_seal_fails_before_use(prepare: Any, tmp_path: Path) -> None:
    path = tmp_path / "windows.jsonl"
    path.write_text("{}\n")
    with pytest.raises(ValueError, match="inventory"):
        prepare.read(path, 40_000_000)
    with pytest.raises(ValueError, match="stage"):
        prepare.locks.verify(40_000_000, "C", ["a" * 64] * 667)


def test_do_not_double_bill_slow_generation_and_maximum_shapes(prepare: Any) -> None:
    units = prepare.forecast.Calibration(
        mfu=0.25, usd_per_s=0.001, supply_s=1.0, overhead_s=0.1, boundary_s=7.0
    )
    peak = prepare.forecast.demand.PEAK
    row = dict(tables=12, exact=2, flops=peak * 100, exact_flops=peak * 99)
    base = units.price(row)
    assert base["active_s"] == 10 + 2 * 7
    assert base["base_usd"] == pytest.approx((24 + 1.2) * 0.001)
    assert base["stress_usd"] == pytest.approx((24 / 0.85 + 1.2) * 0.001)
    assert base["at30_usd"] == pytest.approx((24 + 1.2) * 0.001)
    row["exact_flops"] = 0
    assert units.price(row)["active_s"] == pytest.approx(400 + 14)


def test_all_sizes_have_different_full_and_stage_locks(prepare: Any) -> None:
    all_seals: set[str] = set()
    for total in prepare.plan.TOTALS:
        all_seals.update(prepare.locks.SHAPES[total])
        all_seals.add(prepare.locks.WINDOWS[total])
    assert len(all_seals) == 12
    assert all(len(k) == 64 for k in all_seals)


def test_estimates_are_pinned_to_the_measured_clocks(prepare: Any) -> None:
    a, b, c = [prepare.forecast.calibrations()[s] for s in "ABC"]
    assert a.supply_s < b.supply_s < c.supply_s
    assert a.mfu == pytest.approx(0.084925103)
    assert c.boundary_s == pytest.approx(363.018848 / 30)
    assert a.usd_per_s == pytest.approx(0.00169196 * 1.0033868961221784)
