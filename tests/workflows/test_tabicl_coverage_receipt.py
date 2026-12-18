"""Address integrity for a supplemental synthetic draw, including all rejections."""

import json
import sys
from dataclasses import asdict
from importlib import import_module
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture
def receipt(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    root = Path(__file__).parents[2]
    paths = ["docs/verification/issue367/tabicl", "scripts/mixture367", "scripts"]
    monkeypatch.setattr(sys, "path", [*(str(root / p) for p in paths), *sys.path])
    return import_module("coverage_receipt")


def test_no_silent_retries_or_replacement_after_admission(receipt: ModuleType) -> None:
    def one(j: int) -> dict[str, object]:
        return {
            "request": json.loads(json.dumps(asdict(receipt.policy.request(0, j)))),
            "reason": "unpredictable",
        }

    a, b = one(0), dict(one(1), reason="accepted", sha256="2" * 64)
    assert receipt.history(0, [a, b], 5) == b
    assert receipt.history(0, [a, one(1)], 2) is None
    with pytest.raises(ValueError, match="short"):
        receipt.history(0, [a], 5)
    with pytest.raises(ValueError, match="proposal"):
        receipt.history(0, [b], 5)
    with pytest.raises(ValueError, match="admission"):
        receipt.history(0, [a, b, one(2)], 5)
    with pytest.raises(ValueError, match="payload"):
        receipt.history(0, [dict(a, sha256="5" * 64), b], 5)


def test_difficulty_counts_keep_failures_on_second_rows(receipt: ModuleType) -> None:
    report = receipt.recheck([0.02, 0.08, 0.15, 0.4, -0.01])
    assert report["still_in_band"] == 2
    assert report["weak"] == 1
    assert report["higher"] == 2
    with pytest.raises(ValueError, match="difficulty"):
        receipt.recheck([float("inf")])
