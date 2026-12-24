"""Separate addresses and blind comparisons for synthetic calibration."""

from importlib import import_module
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("pretrain_scripts")


def test_separated_independent_proposals() -> None:
    campaign = import_module("graph_supply.campaign")
    challenges = import_module("pretrain.challenges")

    seen: set[int] = set()
    for index in (0, 7, 68, 80):
        for slot in (0, 1, 2000, 4095):
            for attempt in (0, 39, 127):
                address = challenges.address(index, slot, attempt)
                assert campaign.start(45_000_000) <= address < campaign.start(50_000_000)
                assert address not in seen
                seen.add(address)
    for args in ((-1, 0, 0), (0, -1, 0), (0, 4096, 0), (0, 500, 128)):
        with pytest.raises(ValueError, match="challenge address"):
            challenges.address(*args)


def test_controlled_comparison() -> None:
    challenges = import_module("pretrain.challenges")

    k = 2
    y = np.arange(256) % 2
    x = np.repeat(y[:, None], 4, axis=1).astype("f")
    task = SimpleNamespace(values=x, support=y[:192], labels=y[192:])
    assert challenges.measure(task, k, np.eye(k)[y[192:]]) == pytest.approx((1, 1))
    assert challenges.measure(task, k, np.full((64, k), 0.5)) == pytest.approx((1, 0))


def test_stop_search_before_scoring_reserved_test_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    challenges = import_module("pretrain.challenges")

    positions: list[int] = []
    scored: list[int] = []

    def candidate(
        round_id: int, index: int, spec: Any, start: int
    ) -> tuple[int, dict[str, int], int]:
        positions.append(start)
        return start, {"address": start, "classes": 0}, start

    def describe(item: int, row: dict[str, Any]) -> list[float]:
        assert not scored
        return [0.1 if item == 1 else 0.01] + [0.0] * 12

    def measure(models: Any, item: int, row: dict[str, Any]) -> dict[str, float]:
        scored.append(item)
        return dict(teacher=0.7, student=0.5)

    monkeypatch.setattr(challenges, "draw", candidate)
    monkeypatch.setattr(challenges.adaptive, "describe", describe)
    monkeypatch.setattr(challenges, "score", measure)
    policy = [dict(trees=[0.1] * 16, threshold=0.05)] * 3
    result = challenges.challenge(1, 0, ("A", 1), None, policy)
    assert positions == [0, 1]
    assert scored == [0, 1]
    assert result["outcome"] == "priority"
    assert result["attempts"] == 2


def test_paired_score_retains_limits_and_exhaustion() -> None:
    curriculum_fit = import_module("pretrain.curriculum_fit")

    def record(outcome: str, old: float, new: float) -> dict[str, Any]:
        return dict(
            attempts=3,
            outcome=outcome,
            control=dict(teacher=0.4, student=old),
            selected=dict(teacher=0.4, student=new),
        )

    pairs = [record("priority", 0.6, 0.2), record("limit", 0.15, 0.15)] * 256
    result = curriculum_fit.compare([*pairs, dict(outcome="exhausted", attempts=128)])
    assert result["matches"] == 512
    assert result["exhausted"] == 1
    assert result["priority"] == 256
    assert result["limit"] == 256
    assert result["gap_gain_low"] > 0
    assert result["control"]["witness_rate"] == 0.5
    assert result["selected"]["witness_rate"] == 1.0


def test_adaptation_manifest_binds_seeds_slots_and_checkpoint() -> None:
    calibrate = import_module("pretrain.calibrate")
    challenges = import_module("pretrain.challenges")

    tasks = [(1, 0, ("A", 651, "typed", 2, "rare", 224, 8))]
    ok = dict(index=0, role=list(tasks[0][2]), attempts=5, address=challenges.address(1, 0, 4))
    calibrate.verify(tasks, [ok])
    for key, value in (
        ("role", ()),
        ("index", 1),
        ("address", challenges.address(1, 1, 4)),
        ("attempts", 128),
    ):
        with pytest.raises(ValueError, match="different challenge"):
            calibrate.verify(tasks, [{**ok, key: value}])
    with pytest.raises(ValueError, match="longer than"):
        calibrate.verify(tasks, [ok, ok])
