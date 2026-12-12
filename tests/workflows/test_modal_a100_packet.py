"""Offline contracts: no Modal SDK import or paid work is needed for planning."""

import importlib
import json
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))


def documents() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    run = {
        "manifest": {
            "tasks": [
                {"stratum": "large", "request": {"count": 1, "start": i, "device": "cpu"}}
                for i in range(20)
            ]
        },
        "training": {
            "device": "cuda",
            "max_steps": 10,
            "max_memory_gib": 64,
            "max_wall_seconds": 300,
            "model": {"execution_profile": "a100-v1"},
        },
        "batch_datasets": 2,
        "prefetch_batches": 2,
        "storage_bytes": 1024**3,
        "rolling": {"startup_datasets": 4, "dataset_bytes_upper": 1024**2},
        "benchmark_budgets": {
            "version": "explicit-attempt-budgets-v1",
            "supply": {"pilot": 10, "comparison": 70, "diagnostic": 10, "overhead": 60},
            "delivery": {"pilot": 10, "comparison": 70, "recovery": 10, "overhead": 60},
        },
        "stage_budgets": {
            "version": "qualification-stage-budgets-v1",
            "cpu_steps": {
                name: 60
                for name in (
                    "prepare-replay",
                    "audit-inventory",
                    "check-dimensions",
                    "export-compact",
                    "prepare-rolling",
                )
            },
            "gpu_auxiliary_steps": {
                name: 60
                for name in (
                    "supply-audit",
                    "delivery-audit",
                    "delivery-cost",
                )
            },
            "phase_overhead_seconds": 30,
            "step_overhead_seconds": 10,
        },
    }
    resources = {
        "mode": "sustained",
        "cpu_cores": 8,
        "memory_mib": 65536,
        "ephemeral_disk_mib": 524288,
        "workspace_bytes": 100 * 1024**3,
        "retained_bytes": 200 * 1024**3,
        "cpu_seconds": 3600,
        "gpu_seconds": 10800,
        "startup_seconds": 300,
        "step_seconds": 3600,
        "benchmark_seconds": 3000,
        "artifact_sync_seconds": 300,
        "repetitions": 3,
        "minimum_datasets": 256,
        "max_estimated_cost": 100,
    }
    prices = {
        "currency": "USD",
        "rate_source": "caller supplied quotation",
        "cpu_allocation_cost_per_hour": 1,
        "gpu_allocation_cost_per_hour": 4,
        "storage_cost_per_gib_hour": 0.001,
        "retention_hours": 24,
        "transfer_cost": 0,
        "image_build_cost_allowance": 1,
    }
    return run, resources, prices


def test_offline_plan_preserves_exact_schedule_and_does_not_import_modal() -> None:
    module = importlib.import_module("modal_a100_qualification.plan")
    before = "modal" in sys.modules
    run, resources, prices = documents()
    original = json.dumps(run, sort_keys=True)
    plan = module.validate_documents(run, resources, prices)
    assert plan["gpu"] == "A100-80GB"
    assert plan["status"] == "NOT_RUN"
    assert plan["batch_datasets"] == 2
    assert plan["storage_recommendation"] == "NOT_MEASURED"
    assert json.dumps(run, sort_keys=True) == original
    assert ("modal" in sys.modules) == before


@pytest.mark.parametrize(
    ("field", "value"),
    [("cpu_cores", 0), ("gpu_seconds", 90000), ("repetitions", 1), ("max_estimated_cost", 0.01)],
)
def test_bad_caps_or_insufficient_sustained_protocol_are_rejected(field: str, value: float) -> None:
    module = importlib.import_module("modal_a100_qualification.plan")
    run, resources, prices = documents()
    resources[field] = value
    with pytest.raises(ValueError, match="CPU|cpu|timeout|repeats|cost"):
        module.validate_documents(run, resources, prices)


def test_runner_rejects_missing_rolling_bounds_and_never_resizes_run() -> None:
    module = importlib.import_module("modal_a100_qualification.plan")
    run, resources, prices = documents()
    del run["rolling"]
    with pytest.raises(ValueError, match="rolling"):
        module.validate_documents(run, resources, prices)


@pytest.mark.parametrize("disk_mib", [65536, 262144, 524287, 3145729])
def test_provider_disk_limits_rejected_offline(disk_mib: int) -> None:
    module = importlib.import_module("modal_a100_qualification.plan")
    run, resources, prices = documents()
    resources["ephemeral_disk_mib"] = disk_mib
    with pytest.raises(ValueError, match="524288..3145728 MiB"):
        module.validate_documents(run, resources, prices)


@pytest.mark.parametrize("disk_mib", [524288, 3145728])
def test_provider_disk_boundary_preserves_workspace_cap(disk_mib: int) -> None:
    module = importlib.import_module("modal_a100_qualification.plan")
    run, resources, prices = documents()
    resources["ephemeral_disk_mib"] = disk_mib
    workspace = resources["workspace_bytes"]
    assert module.validate_documents(run, resources, prices)["status"] == "NOT_RUN"
    assert resources["workspace_bytes"] == workspace


def test_launch_requires_explicit_user_boundary_before_loading_sdk(tmp_path: Path) -> None:
    module = importlib.import_module("modal_a100_qualification.launch")
    with pytest.raises(ValueError, match="execute-paid-run"):
        module.launch(tmp_path, tmp_path / "out", volume_name="unused", execute_paid_run=False)


def write_valid_packet(tmp_path: Path, stop_after: str | None = None) -> None:
    planning = importlib.import_module("modal_a100_qualification.plan")
    run, resources, prices = documents()
    if stop_after is not None:
        run["qualification_stop_after"] = stop_after
        resources["mode"] = "smoke"
    from dataclasses import asdict

    from r0.modules.delivery import Manifest, TaskSpec
    from r0.modules.generation import RunRequest
    from r0.modules.model import LearnerConfig
    from r0.modules.priors import LinearRecipe

    run["manifest"] = Manifest(
        tuple(
            TaskSpec(
                "linear",
                RunRequest(
                    LinearRecipe(
                        rows=16, context_rows=8, features=1, active_features=1, signal_features=1
                    ),
                    seed=1,
                    start=i,
                    count=1,
                    max_seconds=10,
                    max_bytes=1024**2,
                ),
            )
            for i in range(20)
        )
    ).document()
    run["training"]["model"] = asdict(LearnerConfig(execution_profile="a100-v1", max_queries=8))
    plan = planning.validate_documents(run, resources, prices)
    plan["source_revision"] = "a" * 40
    archive = importlib.import_module("modal_a100_qualification.source_archive")
    (tmp_path / "source.tar").write_bytes(b"mock provider archive; no extraction occurs")
    plan["source_archive"] = archive.archive_receipt(tmp_path / "source.tar")
    plan["protocol_sha256"] = planning.digest(plan)
    for name, value in (
        ("run", run),
        ("resources", resources),
        ("pricing", prices),
        ("plan", plan),
    ):
        (tmp_path / f"{name}.json").write_text(json.dumps(value))


@pytest.mark.parametrize("drift", ["revision", "dirty", "policy", "archive"])
def test_launcher_drift_rejected_before_provider_access(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    drift: str,
) -> None:
    module = importlib.import_module("modal_a100_qualification.launch")
    planning = importlib.import_module("modal_a100_qualification.plan")
    write_valid_packet(tmp_path)
    if drift == "archive":
        (tmp_path / "source.tar").write_bytes(b"changed archive")
    if drift == "policy":
        path = tmp_path / "plan.json"
        plan = json.loads(path.read_text())
        plan["runtime_policy"]["packages"][0] = "numpy==0.0.0"
        plan["protocol_sha256"] = planning.digest(
            {key: value for key, value in plan.items() if key != "protocol_sha256"}
        )
        path.write_text(json.dumps(plan))

    def git(args: list[str], **_kwargs: Any) -> str:
        if "rev-parse" in args:
            return ("b" if drift == "revision" else "a") * 40
        return " M scripts/launch_modal_a100.py" if drift == "dirty" else ""

    monkeypatch.setattr("subprocess.check_output", git)
    with pytest.raises(ValueError, match="launcher source|frozen packet documents|archive changed"):
        module.launch(
            tmp_path,
            tmp_path / "out",
            volume_name="unused",
            execute_paid_run=True,
            provider=object(),
        )
    assert not (tmp_path / "launch-claim.json").exists()
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "outcome", ["failed-cpu", "cpu-only", "default-gpu", "gpu-insufficient", "gpu-failed"]
)
def test_cpu_preparation_gates_gpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    outcome: str,
) -> None:
    module = importlib.import_module("modal_a100_qualification.launch")
    write_valid_packet(tmp_path, "cpu" if outcome == "cpu-only" else None)

    def git(args: list[str], **_kwargs: Any) -> str:
        return "a" * 40 if "rev-parse" in args else ""

    monkeypatch.setattr("subprocess.check_output", git)
    calls: list[str] = []
    definitions: list[dict[str, Any]] = []
    image_calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    class Image:
        object_id = "test-image"

        @classmethod
        def debian_slim(cls, **_kwargs: Any) -> Any:
            return cls()

        def __getattr__(self, _name: str) -> Any:
            def chain(*_args: Any, **_kwargs: Any) -> Any:
                image_calls.append((_name, _args, _kwargs))
                return self

            return chain

    class Function:
        def remote(self, _packet: Any, phase: str) -> Any:
            calls.append(phase)
            if phase == "gpu":
                assert _packet["cpu_audit_sha256"] == "a" * 64
            return {
                "status": "FAILED"
                if outcome == "failed-cpu" or (phase == "gpu" and outcome == "gpu-failed")
                else "PREPARED"
                if phase == "cpu"
                else "COMPLETED",
                "artifact_status": "VERIFIED",
                "cpu_audit_sha256": "a" * 64,
                "qualification": (
                    {"status": "ROLLING_SCALING_ONLY", "evidence_status": "INSUFFICIENT_EVIDENCE"}
                    if outcome in ("gpu-insufficient", "gpu-failed")
                    else {"status": "SMOKE_ONLY"}
                ),
            }

    class App:
        app_id = "test-app"

        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def function(self, **kwargs: Any) -> Any:
            definitions.append(kwargs)

            def decorate(_function: Any) -> Any:
                return Function()

            return decorate

        def run(self) -> Any:
            return nullcontext()

    class Volume:
        @staticmethod
        def from_name(*_args: Any, **_kwargs: Any) -> Any:
            return object()

    class Provider:
        enable_output = staticmethod(nullcontext)

    provider: Any = Provider()
    provider.App, provider.Image, provider.Volume = App, Image, Volume
    expectation = (
        pytest.raises(RuntimeError, match="A100 was not requested")
        if outcome == "failed-cpu"
        else nullcontext()
    )
    with expectation:
        module.launch(
            tmp_path,
            tmp_path / "out",
            volume_name="test-volume",
            execute_paid_run=True,
            provider=provider,
        )
    assert calls == (["cpu", "gpu"] if outcome not in ("failed-cpu", "cpu-only") else ["cpu"])
    assert [row["gpu"] for row in definitions] == [None, "A100-80GB"]
    assert all(row["retries"] == 0 and row["min_containers"] == 0 for row in definitions)
    assert definitions[1]["cpu"] == (8, 8)
    assert definitions[1]["memory"] == (65536, 65536)
    upload = next(row for row in image_calls if row[0] == "add_local_file")
    assert upload[1] == (tmp_path / "source.tar",)
    assert upload[2] == {"remote_path": "/opt/r0-source.tar", "copy": True}
    commands = next(row[1] for row in image_calls if row[0] == "run_commands")
    assert any("sha256sum --check --strict" in command for command in commands)
    assert any(
        "tar --extract" in command and "--same-permissions" in command for command in commands
    )
    assert not any(row[0] == "add_local_dir" for row in image_calls)
    assert json.loads((tmp_path / "out/submission.json").read_text())["status"] == (
        "FAILED_OR_UNCERTAIN"
        if outcome == "failed-cpu"
        else "FAILED"
        if outcome == "gpu-failed"
        else "INCOMPLETE"
        if outcome == "gpu-insufficient"
        else "COMPLETED"
    )
    assert (tmp_path / "launch-claim.json").exists()
    if outcome == "cpu-only":
        receipt = json.loads((tmp_path / "out/submission.json").read_text())
        assert receipt["qualification_status"] == "CPU_PREPARATION_ONLY"
        assert receipt["gpu"]["status"] == "NOT_REQUESTED"
        assert receipt["cpu"]["status"] == "PREPARED"


@pytest.mark.parametrize(("field", "value"), [("repetitions", 4)])
def test_existing_benchmark_domain_is_rejected_before_any_allocation(
    field: str, value: int
) -> None:
    module = importlib.import_module("modal_a100_qualification.plan")
    run, resources, prices = documents()
    resources["step_seconds"] = 4000
    resources["cpu_seconds"] = 5000
    resources[field] = value
    with pytest.raises(ValueError, match="existing sustained"):
        module.validate_documents(run, resources, prices)


def test_existing_supply_batch_domain_is_explicit_not_clamped() -> None:
    module = importlib.import_module("modal_a100_qualification.plan")
    run, resources, prices = documents()
    run["batch_datasets"] = 257
    with pytest.raises(ValueError, match="batch domain"):
        module.validate_documents(run, resources, prices)


def test_cpu_only_cost_and_strict_stop_flag() -> None:
    planning = importlib.import_module("modal_a100_qualification.plan")
    run, resources, prices = documents()
    resources["mode"] = "smoke"
    baseline = planning.validate_documents(run, resources, prices)
    run["qualification_stop_after"] = "cpu"
    cpu = planning.validate_documents(run, resources, prices)
    assert cpu["execution_scope"] == "CPU_PREPARATION_ONLY"
    assert cpu["gpu_allocation_scenario_seconds"] == 0
    expected_saving = (
        baseline["gpu_allocation_scenario_seconds"] * prices["gpu_allocation_cost_per_hour"] / 3600
    )
    assert baseline["estimated_allocation_scenario_cost"] - cpu[
        "estimated_allocation_scenario_cost"
    ] == pytest.approx(expected_saving)
    assert cpu["estimated_allocation_scenario_cost"] > 0
    assert cpu["run_sha256"] != baseline["run_sha256"]
    invalid_values: list[Any] = [None, True, "", "CPU", "prepare", 1, []]
    for invalid in invalid_values:
        run["qualification_stop_after"] = invalid
        with pytest.raises(ValueError, match="qualification_stop_after"):
            planning.validate_documents(run, resources, prices)


def test_unknown_stop_flag_fails_before_provider_or_claim(tmp_path: Path) -> None:
    module = importlib.import_module("modal_a100_qualification.launch")
    write_valid_packet(tmp_path)
    path = tmp_path / "run.json"
    run = json.loads(path.read_text())
    run["qualification_stop_after"] = "unknown"
    path.write_text(json.dumps(run))
    with pytest.raises(ValueError, match="qualification_stop_after"):
        module.launch(
            tmp_path,
            tmp_path / "out",
            volume_name="unused",
            execute_paid_run=True,
            provider=object(),
        )
    assert not (tmp_path / "out").exists()
    assert not (tmp_path / "launch-claim.json").exists()
