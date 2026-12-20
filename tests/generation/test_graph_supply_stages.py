"""Execution at the three requested heights must preserve the trained function."""

import sys
from importlib import import_module

import pytest


def test_real_stages_and_accounting_use_the_declared_shapes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    demand = import_module("graph_supply.demand")
    assert demand.STAGES == (4096, 25000, 60000)
    assert [demand.context_size(n) for n in demand.STAGES] == [3072, 18750, 48000]


def test_stage_packet_measures_both_specialists_without_changing_the_width(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    app = import_module("graph_supply.a100")
    gpu = import_module("graph_supply.gpu_budget")
    from decimal import Decimal

    cases = app.stage_cases()
    assert len(cases) == 6
    assert {(c.rows, c.classification) for c in cases} == {
        (n, cls) for n in (4096, 25000, 60000) for cls in (True, False)
    }
    for case in cases:
        req = app.request(case)
        assert req.rows == case.rows
        assert bool(req.classes) == case.classification
        assert case.width == 512
        assert case.steps >= 4
        assert case.warmup >= 2
        schedule = app.settings(case)["schedule"]
        assert schedule.recompute == (case.rows > 4096)
    assert gpu.maximum_usd("stages") < Decimal("2")
    assert gpu.resources("stages")["gpu"] == "A100-80GB"
