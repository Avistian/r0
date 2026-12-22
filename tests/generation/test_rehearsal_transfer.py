"""A change in context size must never be reported as a change in weights."""

import sys
from importlib import import_module
from typing import Any

import pytest


@pytest.fixture
def transfer(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("rehearsal.transfer")


def design() -> list[dict[str, Any]]:
    return [
        dict(
            stage=s,
            scope=k,
            weights=s.lower() * 64,
            context_cap=c,
            panel=k.lower() * 64,
            loss=(1 + i * 3 + j) / 10,
            at_cap=(i + j + 1) / 100,
        )
        for i, s in enumerate("ABC")
        for j, (k, c) in enumerate(zip("ABC", [4096, 10000, 60000], strict=True))
    ]


def test_transfer_changes_only_one_axis_at_a_time(transfer: Any) -> None:
    result = transfer.compare(design())
    assert len(result) == 9
    assert (result[0]["vs_a_weights"], result[0]["vs_4k_context"]) == (0, 0)
    assert result[4]["vs_a_weights"] == pytest.approx(0.3)
    assert result[4]["vs_4k_context"] == pytest.approx(0.1)
    assert result[8]["vs_a_weights"] == pytest.approx(0.6)
    assert result[8]["vs_4k_context"] == pytest.approx(0.2)
    assert result[8]["at_cap_vs_a_weights"] == pytest.approx(0.02)


def test_refuse_unrelated_rows_or_columns(transfer: Any) -> None:
    rows = design()
    for change in (
        dict(weights="a" * 64),
        dict(panel="a" * 64),
        dict(scope="A"),
        dict(context_cap=4096),
        dict(loss=float("nan")),
        dict(at_cap=-1),
    ):
        with pytest.raises(ValueError, match="grid"):
            transfer.compare([*rows[:-1], dict(rows[-1], **change)])
    for invalid in (rows[1:], [*rows, rows[0]]):
        with pytest.raises(ValueError, match="grid"):
            transfer.compare(invalid)
