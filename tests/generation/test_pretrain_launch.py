"""The default command prepares only a single immutable, locally checked segment."""

import json
import sys
from importlib import import_module
from pathlib import Path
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
    pilot = dict(stage="A", cursor=0, tables=10000, windows=1, timeout=800)
    following = dict(stage="A", cursor=10000, tables=40000, windows=1, timeout=600)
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
    for raw in ([], [dict(packet=second)], [dict(packet=dict(packet, cursor=1))]):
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
