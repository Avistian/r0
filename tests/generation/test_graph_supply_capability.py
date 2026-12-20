"""Audit processor-specific admission differences without changing the learner trial."""

import sys
from importlib import import_module
from typing import Any

import pytest


@pytest.fixture
def cpu(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply.capability")


def test_two_fresh_40000_table_confirmations_pay_for_every_trial(cpu: Any) -> None:
    from decimal import Decimal

    budget = import_module("graph_supply.gpu_budget")
    first = cpu.variable_pool.configuration("holdC")
    second = cpu.variable_pool.configuration("holdC2")
    assert first.count == second.count == 40000
    assert first.seed != second.seed
    assert first.pages == second.pages == 32
    assert first.recipe == second.recipe == "C"
    assert first.offset + 40000 * 129 * 16 <= second.offset
    for phase in ("holdC", "holdC2"):
        assert budget.resources(phase)["cpu"] == (64, 64)
        assert budget.maximum_usd(phase) < Decimal("2")


def test_changed_proposals_are_rebuilt_from_the_original_slots(cpu: Any) -> None:
    cases = list(cpu.inputs())
    assert len({job.address for job, _ in cases}) == 36
    assert [job.address for job, _ in cases[:3]] == [81019902, 80297116, 81196117]
    assert cases[-1] == (cpu.plan.Job(5053, "typed", 2, 4096, 1010109767), 512)
    assert all(not isinstance(job, cpu.plan.Sibling) for job, _ in cases)
    assert set(cpu.protocols("AVX512")) == {"native", "aten", "fixed"}
    assert cpu.protocols("AVX2")["fixed"]["ATEN_CPU_CAPABILITY"] == "avx2"
    assert cpu.protocols("AVX2")["native"] == {}
    with pytest.raises(ValueError, match="x86"):
        cpu.protocols("DEFAULT")


def test_reverse_order_checks_all_labels_and_detects_one_changed_address(cpu: Any) -> None:
    calls: list[dict[str, Any]] = []
    for i, ids in enumerate(([1, 2], [2, 1])):
        for address in ids:
            calls.append(dict(address=address, test=i, disposition="accepted", digest="e" * 64))
    assert cpu.review(calls, [1, 2]) == [calls[0], calls[1]]
    calls[2]["digest"] = "a" * 64
    with pytest.raises(ValueError, match="repeat"):
        cpu.review(calls, [1, 2])
    with pytest.raises(ValueError, match="order"):
        cpu.review(calls[:-1], [1, 2])
