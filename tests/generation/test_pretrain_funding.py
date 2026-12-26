"""An explicit single-call permit is bound to the committed schedule and gross history."""

import json
from decimal import Decimal
from importlib import import_module
from pathlib import Path
from typing import Any

import pytest


@pytest.fixture
def funds(pretrain_scripts: None, monkeypatch: pytest.MonkeyPatch) -> Any:
    ledger = import_module("pretrain.funding")
    monkeypatch.setattr(ledger, "SEALED", {})
    return ledger


def pilot(total: int = 40_000_000) -> dict[str, Any]:
    return dict(
        job="pretrain-40-0000",
        revision="d" * 40,
        source="a" * 64,
        arm="pretrain",
        campaign=dict(total=total, version="pretrain-91-7-2-v1"),
        stage="A",
        cursor=0,
        cores=64,
        windows=1,
        tables=10000,
        timeout=800,
    )


def test_one_budget_and_no_implicit_choice_across_totals(funds: Any, tmp_path: Path) -> None:
    p = pilot()
    dry = funds.history(tmp_path, p)
    assert dry.total == 0
    assert not list(tmp_path.iterdir())
    first = funds.reserve(tmp_path, p, dry, Decimal(2))
    cost = Decimal(first["usd"])
    assert cost < 2
    assert Decimal(first["gross_usd"]) == Decimal("608.98769380") + cost
    assert first["resources"]["max_containers"] == 1
    assert first["resources"]["retries"] == 0
    second = dict(p, job="pretrain-40-0001", cursor=10000, tables=40000, timeout=1000)
    with pytest.raises(ValueError, match="changed"):
        funds.reserve(tmp_path, second, dry, Decimal(100))
    active = funds.history(tmp_path, second)
    assert active.total == cost
    for limit in ("0", "NaN", "-1", "1250.01", "Infinity", "2"):
        with pytest.raises(ValueError, match="cap"):
            funds.reserve(tmp_path, second, active, Decimal(limit))
    for other in (
        dict(second, campaign=pilot(50_000_000)["campaign"]),
        dict(second, source="b" * 64),
    ):
        with pytest.raises(ValueError, match="campaign"):
            funds.history(tmp_path, other)
    assert json.loads((tmp_path / funds.LEDGER).read_bytes()) == first
    with pytest.raises(ValueError, match="duplicate"):
        funds.reserve(tmp_path, p, active, Decimal("1250"))
    second_row = funds.reserve(tmp_path, second, active, Decimal("1250"))
    assert Decimal(second_row["reserved_usd"]) == cost + funds.budget.maximum(64, 1000)
    path = tmp_path / funds.LEDGER
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="ledger"):
        funds.history(tmp_path, p)


def test_bad_seal_or_oversized_pilot_cannot_book(
    funds: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = pilot()
    current = funds.history(tmp_path, p)
    with pytest.raises(ValueError, match="pilot"):
        funds.reserve(tmp_path, dict(p, windows=2), current, Decimal("1250"))
    with pytest.raises(ValueError, match="pilot"):
        funds.reserve(tmp_path, dict(p, timeout=900), current, Decimal("1250"))
    monkeypatch.setattr(funds, "SEALED", {"rehearsal-rising-v4": "a" * 64})
    (tmp_path / "rehearsal-rising-v4-reservations.jsonl").write_text("different")
    with pytest.raises(ValueError, match="ledger"):
        funds.history(tmp_path, p)
    with pytest.raises(ValueError, match="ledger"):
        funds.reserve(tmp_path, p, current, Decimal("1250"))
    assert not (tmp_path / funds.LEDGER).exists()


def test_measured_budget_is_limited_to_one_fixed_45m_campaign(funds: Any, tmp_path: Path) -> None:
    base = dict(pilot(45_000_000), job="pretrain-45-0000")
    packet = dict(base, policy="metered-45m-v1")
    cap = Decimal(1500)
    with pytest.raises(ValueError, match="cap"):
        funds.check(base, funds.history(tmp_path, base), cap)
    with pytest.raises(ValueError, match="campaign"):
        funds.history(tmp_path, dict(packet, campaign=pilot()["campaign"]))
    history = funds.history(tmp_path, packet)
    with pytest.raises(ValueError, match="cap"):
        funds.check(packet, history, cap + Decimal(".01"))
    row = funds.reserve(tmp_path, packet, history, cap)
    with pytest.raises(ValueError, match="campaign"):
        funds.history(tmp_path, base)
    new = funds.history(tmp_path, packet)
    assert new.total == Decimal(row["usd"])
    assert new.total == Decimal("1.92595845")
    assert funds.confirm(tmp_path, row)
    with pytest.raises(FileExistsError):
        funds.confirm(tmp_path, row)
    (tmp_path / funds.LEDGER).write_text(json.dumps(row, separators=(",", ":")) + "\n")
    with pytest.raises(FileExistsError):
        funds.confirm(tmp_path, row)
    with pytest.raises(ValueError, match="reservation"):
        funds.confirm(tmp_path, dict(row, packet=dict(packet, tables=12000)))


def test_retired_pilot_never_refunds_or_resumes_stopped_state(
    funds: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = dict(
        pilot(45_000_000), job="pretrain-45-0000", policy="metered-45m-v1", initial_weights="4" * 64
    )
    cap = Decimal(1500)
    row = funds.reserve(tmp_path, first, funds.history(tmp_path, first), cap)
    before = funds.history(tmp_path, first)
    replacement = dict(
        first, job="pretrain-45-0000-q2", revision="7" * 40, source="5" * 64, restart=before.digest
    )
    with pytest.raises(ValueError, match="pilot"):
        funds.history(tmp_path, replacement)
    monkeypatch.setattr(funds, "STOPPED_PILOT", before.digest)
    active = funds.history(tmp_path, replacement)
    assert active.total == Decimal(row["usd"])
    assert active.rows == ()
    with pytest.raises(ValueError, match="pilot"):
        funds.check(dict(replacement, initial_weights="7" * 64), active, cap)
    with pytest.raises(ValueError, match="pilot"):
        funds.check(dict(replacement, parents=["4" * 64]), active, cap)
    with pytest.raises(ValueError, match="cap"):
        funds.check(replacement, active, Decimal(2))
    second = funds.reserve(tmp_path, replacement, active, cap)
    after = funds.history(tmp_path, replacement)
    assert after.total == 2 * Decimal(row["usd"])
    assert after.rows == (second,)
    with pytest.raises(ValueError, match="source"):
        funds.history(tmp_path, dict(replacement, revision="8" * 40))
    with pytest.raises(ValueError, match="campaign"):
        funds.history(tmp_path, first)
    with pytest.raises(ValueError, match="pilot"):
        funds.history(tmp_path, dict(replacement, restart="0" * 64))
