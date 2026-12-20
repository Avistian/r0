"""Online shortcut checks use the labeled support and no other examples."""

import sys
from importlib import import_module
from typing import Any

import numpy as np
import pytest


@pytest.fixture
def screen(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply.support_screen")


@pytest.mark.parametrize("kind", ["ordered", "missing", "categorical"])
def test_single_feature_must_predict_labels_twice_without_a_query(screen: Any, kind: str) -> None:
    y = np.tile([0, 1, 1, 0], 192)
    feature = {
        "ordered": y,
        "missing": np.where(y, 0, np.nan),
        "categorical": np.arange(len(y)) % 4,
    }[kind]
    x = np.stack((np.zeros(len(y)), feature), axis=1).astype(np.float32)
    levels = (0, 4 if kind == "categorical" else 0)
    verdict = screen.decide(x, y, levels, classes=2, slot=33, address=3_670_788)
    assert verdict["screen"] == "simple"
    assert verdict["confirmation"] is True
    assert verdict["shuffled"] < 0.8
    assert screen.decide(
        x,
        np.roll(y, 1) if kind != "categorical" else np.zeros_like(y),
        levels,
        classes=2,
        slot=33,
        address=3_670_788,
    ) == {"screen": "retained"}


def test_only_the_scheduled_labeled_prefix_can_be_scored(screen: Any) -> None:
    n = 192
    z = np.arange(n)
    x = np.stack((z, z // 3), axis=1).astype(np.float32)

    def decide(y: Any, classes: int) -> dict[str, Any]:
        return screen.decide(x, y, (0, 0), classes=classes, slot=101, address=2313)

    assert decide(z % 2, 0) == {"screen": "two_level", "confirmation": False, "shuffled": None}
    assert decide(z % 3, 0) == {"screen": "retained"}
    assert decide(z % 3, 3) == {"screen": "not_scored"}
    with pytest.raises(ValueError, match="labeled support"):
        decide(z[:-1], 0)
    with pytest.raises(ValueError, match="labeled support"):
        screen.decide(x[:95], z[:95], (0, 0), classes=2, slot=101, address=2313)
