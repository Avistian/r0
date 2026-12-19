"""Repeating one policy is a paired diagnostic. All twelve primary scores stay fixed."""

import hashlib
import json
import sys
from importlib import import_module
from itertools import combinations
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest


@pytest.fixture
def followup(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    root = Path(__file__).parents[2]
    paths = [
        "docs/verification/issue367/tabicl",
        "scripts/mixture366",
        "scripts/mixture367",
        "scripts",
    ]
    monkeypatch.setattr(sys, "path", [*(str(root / p) for p in paths), *sys.path])
    return import_module("repeat_results")


def test_only_the_preregistered_decision_can_be_repeated(followup: ModuleType) -> None:
    scores = {str(k): {"macro": 0.1} for k in followup.rank.NAMES}
    pairs = [dict(higher=a, lower=b) for a, b in combinations(scores, 2)]
    missing: list[str] = []
    decision = dict(scores=scores, carry_forward="search", contrasts=pairs, missing=missing)
    valid = dict(
        split="development",
        diagnostic_only=True,
        frozen_primary=None,
        seal="abc",
        decision=decision,
    )
    assert followup.choice(valid, "abc") == "search"
    for bad in (
        dict(valid, seal="wrong"),
        dict(valid, decision=dict(decision, missing=["pair"])),
        dict(valid, decision=dict(decision, contrasts=pairs[1:])),
        dict(valid, decision=dict(decision, carry_forward="10000")),
    ):
        with pytest.raises(ValueError, match="complete primary"):
            followup.choice(bad, "abc")


def test_secondary_analysis_requires_the_original_loss_table_and_study(
    followup: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    errors = tmp_path / "matched-scores.csv"
    errors.write_bytes(b"losses")
    report = tmp_path / "matched-scores.json"
    checksum = hashlib.sha256(errors.read_bytes()).hexdigest()
    full = dict(errors_sha256=checksum, decision="choice")
    report.write_text(json.dumps(full))
    expected = hashlib.sha256(report.read_bytes()).hexdigest()
    receipt = tmp_path / "repeat-decision.json"
    receipt.write_text(json.dumps(dict(primary=expected, errors=checksum)))
    monkeypatch.setattr(
        import_module("mixture367.typed_remote"),
        "REPEAT_DECISION_SHA256",
        hashlib.sha256(receipt.read_bytes()).hexdigest(),
    )
    assert followup.verified_primary(tmp_path, tmp_path, expected) == full
    errors.write_bytes(b"changed")
    with pytest.raises(ValueError, match="primary"):
        followup.verified_primary(tmp_path, tmp_path, expected)
    errors.write_bytes(b"losses")
    report.write_text(json.dumps(dict(decision="choice")))
    replacement = hashlib.sha256(report.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="primary"):
        followup.verified_primary(tmp_path, tmp_path, replacement)


def test_a_positive_mean_alone_is_insufficient(followup: ModuleType) -> None:
    tasks = ["binary"] * 29 + ["multiclass"] * 7 + ["regression"] * 12
    rows = [dict(did=i, task=t, imbalanced=i < 16) for i, t in enumerate(tasks)]
    control = np.full((2, 48), 0.3)
    original = control + 0.02
    repeat = control + 0.03
    repeat[:, :29] += 0.06
    result = followup.contrasts(rows, control, original, repeat)
    assert result["repeated_direction"]
    assert result["vs_control"]["gain"] == pytest.approx(0.05)
    assert result["vs_original"]["interval"] == pytest.approx([0.03, 0.03])
    repeat[0] = control[0]
    assert not followup.contrasts(rows, control, original, repeat)["repeated_direction"]
    repeat[0] = repeat[1]
    repeat[:, -12:] = 0.279
    result = followup.contrasts(rows, control, original, repeat)
    assert min(result["vs_control"]["per_seed"]) > 0
    assert result["below_guard"] == ["regression"]
    assert not result["repeated_direction"]
    repeat[:, -12:] = 0.28
    assert followup.contrasts(rows, control, original, repeat)["repeated_direction"]
    for invalid in (repeat[:1], repeat[:, :-1], repeat * np.nan, repeat + 2):
        with pytest.raises(ValueError, match="complete"):
            followup.contrasts(rows, control, original, invalid)
