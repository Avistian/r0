"""Cloud-free tests of the separately reserved CPU-only app."""

import json
import sys
from decimal import Decimal
from importlib import import_module
from pathlib import Path
from typing import Any

import pytest


@pytest.fixture
def cpu(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", *sys.path])
    return import_module("graph_supply.modal_cpu")


def test_cpu_limits_and_guard(cpu: Any, tmp_path: Path) -> None:
    options = cpu.resources("profile")
    assert options["cpu"] == (64, 64)
    assert options["memory"] == (131072, 131072)
    assert options["max_containers"] == 1
    assert options["retries"] == 0
    assert "gpu" not in options
    prior = tmp_path / "prior.jsonl"
    original = json.dumps(dict(reserved_total_usd="248.50", cumulative_limit_usd=250)) + "\n"
    prior.write_text(original)
    first = cpu.reserve(prior, "profile", "1" * 40, "a" * 64)
    assert Decimal("0.75") < Decimal(first["usd"]) < Decimal("1.50")
    assert Decimal(first["gross_usd"]) == Decimal("248.50") + Decimal(first["usd"])
    with pytest.raises(ValueError, match="cap"):
        cpu.reserve(prior, "profile", "1" * 40, "b" * 64)
    assert prior.read_text() == original
    assert len((tmp_path / cpu.LEDGER).read_text().splitlines()) == 1
    with pytest.raises(ValueError, match="phase"):
        cpu.resources("training")
