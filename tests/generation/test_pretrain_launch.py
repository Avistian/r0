"""The default command prepares only a single immutable, locally checked segment."""

import json
import sys
from decimal import Decimal
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest


@pytest.fixture
def launch(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("pretrain.launch")


def test_operator_has_no_implicit_size_or_spend(launch: Any, tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        launch.main([])
    flags = [
        "--root",
        str(tmp_path),
        "--ledgers",
        str(tmp_path),
        "--schedule",
        str(tmp_path),
        "--segment",
        "0",
        "--tables",
        "40000000",
        "--upstream",
        str(tmp_path),
    ]
    for extra in (["--submit"], ["--submit", "--cap-usd", "1250.1"], ["--cap-usd", "NaN"]):
        with pytest.raises(SystemExit):
            launch.main(flags + extra)
    with pytest.raises(ValueError, match="inventory"):
        launch.main(flags)
    assert not list(tmp_path.iterdir())


def test_gpu_archive_excludes_reviewers_and_operator(launch: Any) -> None:
    assert "scripts/pretrain/engine.py" in launch.PAYLOAD
    assert "scripts/rehearsal/next_run/schedule.py" in launch.PAYLOAD
    assert ":(exclude)scripts/graph_supply/dev_panel.py" in launch.PAYLOAD
    assert ":(exclude)scripts/graph_supply/dev_worker.py" in launch.PAYLOAD
    assert not any(
        file.endswith(("launch.py", "offline_review.py", "dev_metrics.py", "scorecard.py"))
        for file in launch.PAYLOAD
    )


def test_plan_and_reservation_sequence_must_agree(launch: Any) -> None:
    selection = dict(total=40_000_000, version=launch.plan.VERSION, digests={})
    pilot = dict(stage="A", cursor=0, first=0, tables=10000, windows=1, timeout=800)
    following = dict(stage="A", cursor=10000, first=10000, tables=40000, windows=1, timeout=600)
    calls = [pilot, following]
    packet = launch.request(selection, calls, 0, "a" * 40, "b" * 64)
    assert packet["job"] == "pretrain-40-0000"
    assert packet["arm"] == "pretrain"
    assert packet["cores"] == 64
    second = launch.request(selection, calls, 1, "a" * 40, "b" * 64)
    assert second["cursor"] == 10000
    with pytest.raises(ValueError, match="segment"):
        launch.request(selection, calls, -1, "a" * 40, "b" * 64)
    with pytest.raises(ValueError, match="segment"):
        launch.request(selection, calls, 2, "a" * 40, "b" * 64)
    launch.sequence(selection, calls, 1, [dict(packet=packet)])
    for raw in (
        [],
        [dict(packet=second)],
        [dict(packet=dict(packet, cursor=1))],
        [dict(packet=dict(packet, first=7))],
    ):
        with pytest.raises(ValueError, match="sequence"):
            launch.sequence(selection, calls, 1, raw)


def test_main_dry_run_never_loads_provider_or_reserves(
    launch: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def reject(*args: Any, **kwargs: Any) -> None:
        pytest.fail("unexpected paid path")

    def local(*args: Any, **kwargs: Any) -> Any:
        return dict(job="pretrain-40-0000", revision="a" * 40, timeout=800, cores=64), None

    monkeypatch.setattr(launch, "prepare_call", local)
    monkeypatch.setattr(launch.shared, "provider", reject)
    monkeypatch.setattr(launch.funding, "reserve", reject)
    args = [
        "--root",
        str(tmp_path),
        "--ledgers",
        str(tmp_path),
        "--schedule",
        str(tmp_path),
        "--segment",
        "0",
        "--tables",
        "40000000",
        "--upstream",
        str(tmp_path),
    ]
    assert launch.main(args) == 0
    assert "status=DRY_RUN" in capsys.readouterr().out
    assert not list(tmp_path.iterdir())


def test_late_arriving_result_never_overwrites_own_reservation(launch: Any, tmp_path: Path) -> None:
    packet: dict[str, Any] = dict(
        job="pretrain-40-0000", stage="A", campaign={}, cursor=0, tables=10000
    )
    folder = tmp_path / packet["job"]
    folder.mkdir()
    target = folder / "reservation.json"
    target.write_text(json.dumps(dict(packet=packet)))
    evil = dict(exit_code=0, files={packet["job"] + "/reservation.json": "a" * 64})
    with pytest.raises(ValueError, match="evidence"):
        launch.shared.receive(None, tmp_path, packet, evil)
    assert json.loads(target.read_bytes()) == dict(packet=packet)


@pytest.fixture
def prepared(launch: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Any, Any]:
    monkeypatch.setattr(launch.funding, "SEALED", {})
    pilot = dict(stage="A", cursor=0, first=0, tables=10000, windows=1, timeout=800)
    campaign = dict(total=40_000_000, version=launch.plan.VERSION, digests={})
    packet = launch.request(campaign, [pilot], 0, "a" * 40, "b" * 64)
    history = launch.funding.history(tmp_path, packet)
    args = SimpleNamespace(
        root=tmp_path / "test",
        submit=True,
        tables=40_000_000,
        ledgers=tmp_path,
        cap_usd=Decimal("2"),
        dev_tables=tmp_path / "local-only",
        threads=2,
    )

    def local(*args: Any) -> Any:
        return packet, history

    monkeypatch.setattr(launch, "prepare_call", local)
    return args, packet, history


def test_over_budget_stays_local_and_failed_reservation_does_not_claim_output(
    launch: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prepared: tuple[Any, Any, Any]
) -> None:
    args, packet, _ = prepared
    visited: list[bool] = []
    monkeypatch.setattr(launch.shared, "provider", lambda: visited.append(True))
    args.cap_usd = Decimal("1.90")
    with pytest.raises(ValueError, match="cap"):
        launch.execute(args, tmp_path)
    assert not visited
    assert not list(tmp_path.iterdir())
    args.cap_usd = Decimal("2")
    path = tmp_path / launch.funding.LEDGER
    path.write_text("changed after preflight")
    with pytest.raises(ValueError, match="history"):
        launch.execute(args, tmp_path)
    assert not (args.root / packet["job"]).exists()
    assert path.read_text() == "changed after preflight"


@pytest.mark.parametrize("exit_code", [0, 1])
def test_local_review_follows_successful_shutdown_and_receipt_audit_only(
    launch: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    prepared: tuple[Any, Any, Any],
    exit_code: int,
) -> None:
    args, _, _ = prepared
    events: list[str] = []
    operator = import_module("rehearsal.offline_review")

    def dispatch(modal: Any, work: Any, root: Any, reservation: Any, **kw: Any) -> int:
        assert str(args.dev_tables) not in json.dumps([reservation, kw])
        assert kw["app_name"] == "r0-pretrain"
        assert modal == "test-provider"
        events.append("shutdown")
        return exit_code

    def audit(root: Any, reservation: Any) -> None:
        assert root == args.root
        events.append("audit")

    def review(stage_dir: Path, reviewer: Any) -> None:
        assert stage_dir == args.root / "A"
        assert reviewer == (args.dev_tables, 2)
        events.append("local")

    def factory(path: Path, threads: int) -> tuple[Path, int]:
        return path, threads

    monkeypatch.setattr(launch.shared, "provider", lambda: "test-provider")
    monkeypatch.setattr(launch.shared, "dispatch", dispatch)
    monkeypatch.setattr(launch, "audit_result", audit)
    monkeypatch.setattr(operator.dev_metrics, "Reviewer", factory)
    monkeypatch.setattr(operator, "run", review)
    assert launch.execute(args, tmp_path) == exit_code
    assert events == (["shutdown"] if exit_code else ["shutdown", "audit", "local"])
