"""The default command prepares only a single immutable, locally checked segment."""

import json
from decimal import Decimal
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest


@pytest.fixture
def launch(pretrain_scripts: None) -> Any:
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


@pytest.mark.parametrize(
    "packet", [{"arm": "pretrain"}, {"campaign": {}}, {"arm": "rising", "campaign": {}}]
)
def test_either_main_marker_closes_both_rehearsal_entry_points(
    launch: Any, tmp_path: Path, packet: dict[str, Any]
) -> None:
    with pytest.raises(ValueError, match="guarded"):
        launch.shared.dispatch(
            None, tmp_path, tmp_path, {"packet": packet}, volume_name="x", app_name="x"
        )
    with pytest.raises(ValueError, match="guarded"):
        launch.shared.remote()(None, None, packet)
    with pytest.raises(ValueError, match="campaign"):
        import_module("rehearsal.worker").recipe_for(packet)
    assert not list(tmp_path.iterdir())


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
        submit=False,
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


def test_no_manual_main_submission_even_with_a_valid_cap(
    launch: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    prepared: tuple[Any, Any, Any],
    capsys: pytest.CaptureFixture[str],
) -> None:
    args, packet, _ = prepared

    def reject(*args: Any, **kwargs: Any) -> None:
        pytest.fail("guarded path must be unavailable")

    monkeypatch.setattr(launch.shared, "provider", reject)
    monkeypatch.setattr(launch.funding, "reserve", reject)
    with pytest.raises(SystemExit):
        launch.main(
            [
                "--root",
                str(args.root),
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
                "--cap-usd",
                "1250",
                "--submit",
            ]
        )
    assert "guarded" in capsys.readouterr().err
    with pytest.raises(ValueError, match="guarded"):
        launch.shared.dispatch(
            None, tmp_path, args.root, dict(packet=packet), volume_name="x", app_name="x"
        )
    args.cap_usd = Decimal("1.90")
    with pytest.raises(ValueError, match="cap"):
        launch.execute(args, tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("exit_code", [0, 1])
def test_local_review_follows_successful_shutdown_and_receipt_audit_only(
    launch: Any,
    monkeypatch: pytest.MonkeyPatch,
    prepared: tuple[Any, Any, Any],
    exit_code: int,
) -> None:
    args, packet, _ = prepared
    events: list[str] = []
    operator = import_module("rehearsal.offline_review")

    def audit(root: Any, reservation: Any) -> Any:
        assert root == args.root
        assert str(args.dev_tables) not in json.dumps(reservation)
        events.append("audit")
        if exit_code:
            raise launch.stability.Stop("previous job failed")
        return {}, dict(tables=10000)

    def review(stage_dir: Path, reviewer: Any) -> None:
        assert stage_dir == args.root / "A"
        assert reviewer == (args.dev_tables, 2)
        events.append("local")

    def factory(path: Path, threads: int) -> tuple[Path, int]:
        return path, threads

    monkeypatch.setattr(launch, "audit_result", audit)
    monkeypatch.setattr(operator.dev_metrics, "Reviewer", factory)
    monkeypatch.setattr(operator, "run", review)
    if exit_code:
        with pytest.raises(launch.stability.Stop, match="job failed"):
            launch.postflight(args, dict(packet=packet))
    else:
        assert launch.postflight(args, dict(packet=packet)) == 0
    assert events == (["audit"] if exit_code else ["audit", "local"])


@pytest.mark.parametrize("wait", [0.049, 0.05])
def test_last_job_must_be_measured_even_without_another_reservation(
    launch: Any,
    wait: float,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    end = 40_000_000
    packet = dict(
        job="last",
        stage="C",
        campaign=dict(total=end),
        cursor=799_800,
        first=end - 200,
        tables=200,
        previous_counts=dict(
            tables=end - 200,
            graphs=30_000_000,
            extra_draws=7_633_800,
            equal=2_366_000,
            exact=200,
            refusals=5,
        ),
    )
    job = tmp_path / "last"
    stage = tmp_path / "C"
    stage.mkdir()
    job.mkdir()
    (stage / "latest.json").write_text("test manifest")
    digest = launch.on_track.file_digest(stage / "latest.json")
    record = dict(packet=packet)
    for name, value in {
        "reservation": record,
        "result": dict(exit_code=0),
        "handoff": dict(files={"latest.json": digest}),
    }.items():
        (job / f"{name}.json").write_text(json.dumps(value))

    def latest(root: Path) -> Any:
        return None, dict(cursor=800_000, sha256="d" * 64)

    def verify(*args: Any) -> Any:
        return dict(
            stage="C",
            start=799_800,
            end=800_000,
            short_wait=0.01,
            hardware=dict(
                wait_fraction=wait, compute_mfu=0.33, active_mfu=0.31, max_allocated_gib=68.2
            ),
            counts=dict(fits=200, additional=0, equal=0),
            refusals=0,
            exact=0,
        )

    monkeypatch.setattr(launch.checkpoint_store, "latest", latest)
    monkeypatch.setattr(launch.audit, "verify", verify)
    if wait == 0.05:
        with pytest.raises(launch.stability.Stop, match="learner_wait"):
            launch.audit_result(tmp_path, record)
    else:
        _, total = launch.audit_result(tmp_path, record)
        assert total["tables"] == end
    saved = json.loads((job / "audit.json").read_bytes())
    assert saved["performance_failures"] == (["learner_wait"] if wait == 0.05 else [])


def test_metered_transport_scopes_manifest_and_validates_before_lease(launch: Any) -> None:
    packet = dict(
        arm="pretrain",
        campaign=dict(total=45_000_000, version=launch.plan.VERSION),
        policy="metered-45m-v1",
        job="pretrain-45-0000",
        cores=64,
        stage="A",
    )
    assert launch.shared.return_folders(packet) == ("pretrain-45-0000",)
    assert launch.shared.return_folders(dict(job="probe", stage="C")) == ("probe", "C")
    worker = launch.shared.remote(seal="0" * 64)
    with pytest.raises(ValueError, match="guarded"):
        worker(None, None, packet)
    with pytest.raises(ValueError, match="guarded"):
        worker(None, None, dict(job="probe", stage="C"))
