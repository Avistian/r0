"""Prevent an interruption, a stale survey or an incomplete check from releasing a result."""

from importlib import import_module
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.usefixtures("architecture35_scripts")


def test_only_timeouts_can_supply_a_partial_continuation() -> None:
    audit = import_module("architecture35.audit")
    clean = [dict(stage="checkpoint", step=1000)]
    audit.check_exit(0, clean)
    audit.check_exit(124, clean)
    for code in (1, 137, -9, 143):
        with pytest.raises(ValueError, match="failure"):
            audit.check_exit(code, clean)
    for code in (0, 124):
        with pytest.raises(ValueError, match="failure"):
            audit.check_exit(code, [*clean, dict(stage="training_failed")])


def test_seal_survey_to_latest_reservation_before_starting_any_pair() -> None:
    budget = import_module("architecture35.budget")
    survey = dict(phase="survey", utc="first")
    newer = dict(phase="survey", utc="second")
    booking = dict(funded_by="first", survey="app")
    previous = dict(phase="train", packet=booking)
    budget.pairing([survey], "train", booking)
    budget.pairing([survey, previous], "train", booking)
    with pytest.raises(ValueError, match="survey"):
        budget.pairing([survey, newer], "train", booking)
    with pytest.raises(ValueError, match="survey"):
        budget.pairing([survey, previous], "survey", {})
    with pytest.raises(ValueError, match="survey"):
        budget.pairing([survey, previous], "train", dict(booking, survey="other"))


def probe(step: int) -> dict[str, Any]:
    p = import_module("graph_supply.fixed_probe")
    report = dict(
        stage="probe",
        step=step,
        arm="tabicl",
        seed=36701,
        alerts=[],
        panel=p.SEAL,
        seconds=1.0,
        buckets=[
            dict(rows=n, task=t, count=c, loss=0.4, spread=0.14, skill=0.25)
            for n, counts in p.COUNTS.items()
            for t, c in zip(p.TASKS, counts, strict=True)
        ],
    )
    return dict(**report, scores=p.verify(report))


def test_keep_three_complete_recoveries_with_history(tmp_path: Path) -> None:
    import torch

    train = import_module("architecture35.train")
    recipe = train.Recipe("tabicl", 36701, "medium", 5000, "muon", extend=True)
    records = [probe(i * 1000) for i in range(5)]
    for i in range(1, 5):
        path = tmp_path / "state.pt"
        tmp = path.with_suffix(".tmp")
        torch.save(dict(step=i * 1000, probes=records[: i + 1]), tmp)
        train.rotate(tmp, path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["older.pt", "previous.pt", "state.pt"]
    for i, filename in enumerate(("state.pt", "previous.pt", "older.pt")):
        state = torch.load(tmp_path / filename, weights_only=True)
        assert state["step"] == (4 - i) * 1000
        train.validate_probes(recipe, state["probes"], state["step"])
        with pytest.raises(ValueError, match="incomplete"):
            train.validate_probes(recipe, state["probes"][:-1], state["step"])


def test_failed_release_does_not_leave_decision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    report = import_module("architecture35.report")
    final = tmp_path / "release"

    def fail(_root: Path, _folder: Path, _ledgers: Path, _tables: Path, out: Path) -> None:
        out.mkdir()
        (out / "decision.json").write_text("{}")
        raise ValueError("unmatched monitor")

    monkeypatch.setattr(report, "_build", fail)
    with pytest.raises(ValueError, match="monitor"):
        report.build(tmp_path, tmp_path, tmp_path, tmp_path, final)
    assert not final.exists()


def test_budget_protects_the_remaining_cells_during_recovery() -> None:
    from decimal import Decimal

    budget = import_module("architecture35.budget")
    follow = import_module("architecture35.continuation")
    survey = dict(phase="survey", utc="hold")
    cells: list[tuple[str, int]] = list(follow.PARENTS)
    arm, seed = cells[0]
    models = [a for a, _ in cells]
    packet = dict(
        funded_by="hold",
        survey="app",
        recipe=dict(arm=arm, seed=seed),
        funding=dict.fromkeys(models, 2),
        start=0,
    )
    attempt = budget.maximum("train")
    budget.protect([survey], packet, 11 * attempt)
    with pytest.raises(ValueError, match="paired"):
        budget.protect([survey], packet, 11 * attempt - Decimal("0.001"))
    previous = dict(phase="train", packet=packet)
    first_retry = dict(packet, start=1000)
    budget.protect([survey, previous], first_retry, 10 * attempt)
    with pytest.raises(ValueError, match="paired"):
        budget.protect(
            [survey, previous, dict(phase="train", packet=first_retry)],
            dict(packet, start=2000),
            9 * attempt,
        )
    with pytest.raises(ValueError, match="funding"):
        budget.protect(
            [survey, previous],
            dict(first_retry, funding=dict.fromkeys(models, 1)),
            10 * attempt,
        )
    with pytest.raises(ValueError, match="funding"):
        budget.protect([survey], dict(packet, funding={arm: 1}), 11 * attempt)
