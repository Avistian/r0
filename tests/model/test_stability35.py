"""Prevent comparing models which can fit a marginal without using the support labels."""

from importlib import import_module
from typing import Any

import pytest


@pytest.fixture
def stability(architecture35_scripts: None) -> Any:
    return import_module("architecture35.stability")


def control() -> dict[str, dict[str, float]]:
    return {
        "binary": dict(error=0.16, shuffled=0.18, spread=0.04, baseline=0.22, count=12),
        "multiclass": dict(error=0.43, shuffled=0.46, spread=0.2, baseline=0.6, count=12),
        "regression": dict(error=0.67, shuffled=0.95, spread=0.51, baseline=0.94, count=24),
    }


@pytest.mark.parametrize("task", ["binary", "multiclass", "regression"])
@pytest.mark.parametrize("defect", ["spread", "response", "error", "size", "nonfinite"])
def test_skill_without_label_dependence_fails(stability: Any, task: str, defect: str) -> None:
    scores = control()
    assert stability.passes(scores)
    row = scores[task]
    if defect == "spread":
        row["spread"] = 1e-5
    elif defect == "response":
        row["shuffled"] = row["error"] + 1e-6
    elif defect == "error":
        row.update(error=row["baseline"] + 0.1, shuffled=1.5)
    elif defect == "size":
        row["count"] -= 1
    else:
        row["error"] = float("nan")
    assert not stability.passes(scores)


def test_confirming_tables_disjoint_from_development_probe(stability: Any) -> None:
    entries = [(i, 5, k) for i in range(96) for k in (0, 0, 2, 4)]
    meta = dict(entries=entries, orders={str(s): list(range(len(entries))) for s in (36701, 36702)})
    pilot = stability.sample(meta, 72)
    confirmation = stability.sample(meta, 72, confirm=True)
    assert len(set(pilot)) == len(set(confirmation)) == 48
    assert set(pilot).isdisjoint(confirmation)


def test_optimizer_proof_cannot_be_substituted_for_another(stability: Any) -> None:
    screen = import_module("architecture35.screen")
    base = [
        "flash_attention_forward",
        "flash_attention_backward",
        "CompiledFunction",
        "CompiledFunctionBackward",
    ]
    adamw = [*base, "aten::_fused_adamw_"]
    muon = [*base, "r0::muon-v2-fp32", "aten::bmm"]
    screen.verify_operators("scaled", adamw)
    screen.verify_operators("muon", muon)
    for method, keys in (
        ("muon", adamw),
        ("muon", muon[:-1]),
        ("scaled", muon),
        ("muon", [*muon, "aten::attention_math"]),
    ):
        with pytest.raises(ValueError, match="proof|backend"):
            screen.verify_operators(method, keys)
