"""A failed cloud invocation spends its full reservation. Never upload real panels."""

import json
import sys
from decimal import Decimal
from importlib import import_module
from pathlib import Path
from typing import Any

import pytest


@pytest.fixture
def budget(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", *sys.path])
    return import_module("rehearsal.budget")


def test_cap_contains_failures_cpu_memory_and_startup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, budget: Any
) -> None:
    monkeypatch.setattr(budget, "SEALED", {})
    packet = dict(stage="A", cursor=0, windows=1, cores=64, timeout=800, job="pilot")
    first = budget.reserve(tmp_path, packet)
    cost = Decimal(first["usd"])
    assert Decimal("0.00169") * (800 + 242) <= cost < 2
    assert first["resources"]["retries"] == 0
    assert first["resources"]["max_containers"] == 1
    assert first["resources"]["block_network"]
    with pytest.raises(ValueError, match="duplicate"):
        budget.reserve(tmp_path, packet)
    monkeypatch.setattr(budget, "LIMIT", cost)
    with pytest.raises(ValueError, match="cap"):
        budget.reserve(tmp_path, dict(packet, job="another"))
    path = tmp_path / budget.LEDGER
    assert json.loads(path.read_text()) == first
    path.write_text(json.dumps(dict(first, usd="0")) + "\n")
    with pytest.raises(ValueError, match="ledger"):
        budget.reserve(tmp_path, dict(packet, job="tamper"))


def test_rehearsal_limits_exclude_multiple_gpus_or_other_hosts(budget: Any) -> None:
    for k, s in ((65, 700), (True, 800), (62, 25000), (60, 120)):
        with pytest.raises(ValueError, match="resource"):
            budget.resources(k, s)
