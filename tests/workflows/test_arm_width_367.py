"""Fixed-width diagnostic keeps the public pilot receipts unchanged."""

import importlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))


def test_width_report_charges_narrow_and_refused_draws() -> None:
    audit = importlib.import_module("mixture367.arm_width")
    rows = [
        dict(address=1, active=256, status="accepted", seconds=2),
        dict(address=2, active=255, status="accepted", seconds=3),
        dict(address=3, active=None, status="refused", seconds=5),
    ]
    report = audit.summarize(rows, 256)
    assert report["exact_per_second"] == pytest.approx(0.1)
    assert report["exact"] == report["narrow"] == report["refused"] == 1
    assert report["attempts"] == 3
    with pytest.raises(ValueError, match="duplicate"):
        audit.summarize(rows + rows[:1], 256)


def test_control_sample_contains_every_family_and_preserves_input_order() -> None:
    audit = importlib.import_module("mixture367.arm_width")
    rows = [dict(address=i, family=str(i % 48), selected=i < 48) for i in range(144)]
    chosen = audit.sample(rows, "equal-weight")
    assert len({r["family"] for r in chosen}) == len(chosen) == 48
    assert chosen == audit.sample(list(reversed(rows)), "equal-weight")
    assert [r["address"] for r in rows] == list(range(144))
    with pytest.raises(ValueError, match="48"):
        audit.sample(rows[:47], "equal-weight")
