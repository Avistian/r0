"""Offline scaling protocol admission, composition, custody and failure evidence."""

import copy
import importlib
import json
from pathlib import Path
from typing import Any

import pytest
from test_modal_a100_packet import documents


def scaling_documents() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    from r0.modules.delivery import Manifest, TaskSpec
    from r0.modules.generation import RunRequest
    from r0.modules.priors import LinearRecipe

    run, resources, prices = documents()
    run["manifest"] = Manifest(
        tuple(
            TaskSpec(
                "fixture",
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
    run["rolling_scaling"] = {
        "version": "rolling-scaling-v1",
        "workers": [1, 2, 4],
        "repetitions": 3,
        "producer_memory_bytes": 20 * 2**30,
        "producer_memory_budget_bytes": 80 * 2**30,
        "host_headroom_bytes": 48 * 2**30,
        "evidence_reserve_bytes": 16 * 2**30,
        "budgets": {
            "cpu_steps": {
                "prepare-replay": 1800,
                "audit-inventory": 600,
                "check-dimensions": 180,
                "export-compact": 720,
            },
            "prefill_seconds": 120,
            "step_overhead_seconds": 30,
            "phase_overhead_seconds": 180,
        },
    }
    run["storage_bytes"] = 4 * 2**30
    run["training"]["max_wall_seconds"] = 1800
    resources.update(
        mode="smoke",
        cpu_seconds=5400,
        gpu_seconds=24600,
        step_seconds=2400,
        benchmark_seconds=120,
        artifact_sync_seconds=600,
        memory_mib=128 * 1024,
        workspace_bytes=64 * 2**30,
        retained_bytes=128 * 2**30,
        max_estimated_cost=1000,
    )
    return run, resources, prices


def test_scaling_reserves_every_attempt_and_rotates_exact_cases(tmp_path: Path) -> None:
    plan = importlib.import_module("modal_a100_qualification.plan")
    steps = importlib.import_module("modal_a100_qualification.steps")
    run, resources, prices = scaling_documents()
    result = plan.validate_documents(run, resources, prices)
    schedule = result["stage_schedule"]
    assert result["qualification_protocol"] == "ROLLING_SCALING_ONLY"
    assert schedule["phases"]["cpu"]["required_seconds"] == 4950
    assert schedule["phases"]["gpu"]["required_seconds"] == 23970
    cpu = steps.phase_steps("cpu", tmp_path, resources, run)
    gpu = steps.phase_steps("gpu", tmp_path, resources, run)
    assert len(cpu) == len(gpu) == 13
    assert (
        len(
            {
                row["args"][row["args"].index("--inventory") + 1]
                for row in cpu
                if row["name"].startswith("prepare-rolling")
            }
        )
        == 9
    )
    assert [row["name"] for row in gpu][1::4] == [
        "train-compact-r1",
        "train-rolling-w1-r2",
        "train-rolling-w2-r3",
    ]
    assert all(row["seconds"] == 1830 for row in gpu)
    assert all("scaling-configs" in row["args"][1] for row in gpu)
    assert schedule["inventory_reservation_bytes"] == 60 * 2**30


@pytest.mark.parametrize(
    "mutation",
    [
        "memory",
        "cpu",
        "disk",
        "gpu_seconds",
        "cpu_seconds",
        "sustained",
        "workers",
        "stop",
        "steps",
    ],
)
def test_scaling_rejects_unfunded_or_changed_protocol(mutation: str) -> None:
    plan = importlib.import_module("modal_a100_qualification.plan")
    run, resources, prices = scaling_documents()
    if mutation == "memory":
        resources["memory_mib"] = 127 * 1024
    elif mutation == "cpu":
        resources["cpu_cores"] = 2
    elif mutation == "disk":
        resources["workspace_bytes"] = 59 * 2**30
    elif mutation == "gpu_seconds":
        resources["gpu_seconds"] = 23969
    elif mutation == "cpu_seconds":
        resources["cpu_seconds"] = 4949
    elif mutation == "sustained":
        resources["mode"] = "sustained"
    elif mutation == "workers":
        run["rolling_scaling"]["workers"] = [2, 1]
    elif mutation == "stop":
        run["qualification_stop_after"] = "cpu"
    elif mutation == "steps":
        run["rolling_scaling"]["budgets"]["prefill_seconds"] = 2400
    with pytest.raises(ValueError, match="rolling|phase"):
        plan.validate_documents(run, resources, prices)


def test_derived_configs_are_frozen_and_manifest_model_unchanged(tmp_path: Path) -> None:
    module = importlib.import_module("modal_a100_qualification.rolling_scaling")
    run, resources, _ = scaling_documents()
    original = copy.deepcopy(run)
    schedule = module.scaling_schedule(run, resources)
    derived = module.derived_configs(run)
    assert run == original
    for name, document in derived.items():
        assert document["manifest"] == run["manifest"]
        assert document["training"] == run["training"]
        assert document["batch_datasets"] == run["batch_datasets"]
        if name.startswith("rolling-w"):
            assert document["rolling"]["workers"] == int(name[9])
            assert document["rolling"]["producer_memory_bytes"] == 20 * 2**30
    module.prepare_configs(tmp_path, run, schedule, create=True)
    module.prepare_configs(tmp_path, run, schedule, create=False)
    target = tmp_path / "scaling-configs/rolling-w2-r3.json"
    altered = json.loads(target.read_text())
    altered["rolling"]["workers"] = 1
    target.write_text(json.dumps(altered))
    with pytest.raises(ValueError, match="configuration changed"):
        module.prepare_configs(tmp_path, run, schedule, create=False)


def test_scaling_verdict_keeps_failed_and_unrun_cases(tmp_path: Path) -> None:
    module = importlib.import_module("modal_a100_qualification.rolling_scaling")
    run, resources, _ = scaling_documents()
    schedule = module.scaling_schedule(run, resources)
    folder = tmp_path / "train-rolling-w1-r1"
    folder.mkdir()
    (folder / "report.json").write_text(json.dumps({"status": "FAIL"}))
    result = module.scaling_verdict(tmp_path, run, schedule["config_sha256"])
    assert result["status"] == "ROLLING_SCALING_ONLY"
    assert result["evidence_status"] == "INSUFFICIENT_EVIDENCE"
    assert len(result["cases"]) == 13
    assert [r["training"] for r in result["cases"]].count("NOT_RUN") == 12
    assert next(r for r in result["cases"] if r["name"] == "rolling-w1-r1")["training"] == "FAIL"


def test_all_sixteen_allocated_cores_are_an_explicit_admitted_candidate() -> None:
    module = importlib.import_module("modal_a100_qualification.rolling_scaling")
    run, resources, _ = scaling_documents()
    run["rolling_scaling"]["workers"] = [1, 2, 4, 8, 16]
    run["rolling_scaling"]["producer_memory_budget_bytes"] = 272 * 2**30
    run["rolling_scaling"]["producer_memory_bytes"] = 17 * 2**30
    resources.update(
        cpu_cores=16,
        memory_mib=320 * 1024,
        workspace_bytes=96 * 2**30,
        cpu_seconds=6000,
        gpu_seconds=36000,
    )
    schedule = module.scaling_schedule(run, resources)
    assert len(schedule["cases"]) == 19
    assert len(schedule["phases"]["cpu"]["stage_seconds"]) == 19
    assert schedule["phases"]["cpu"]["required_seconds"] == 5850
    assert schedule["phases"]["gpu"]["required_seconds"] == 34950
    assert schedule["inventory_reservation_bytes"] == 84 * 2**30
    assert sum(case["workers"] == 16 for case in schedule["cases"]) == 3


def test_scaling_measured_requires_all_repeats_and_bound_config(tmp_path: Path) -> None:
    module = importlib.import_module("modal_a100_qualification.rolling_scaling")
    run, resources, _ = scaling_documents()
    schedule = module.scaling_schedule(run, resources)
    for case in schedule["cases"]:
        folder = tmp_path / f"train-{case['name']}"
        folder.mkdir()
        (folder / "report.json").write_text(json.dumps({"status": "PASS"}))
        (folder / "prepared-supply.json").write_text(
            json.dumps(
                {
                    "status": "MEASURED",
                    "measured_updates": 8,
                    "seconds": 60,
                    "config_sha256": schedule["config_sha256"][case["name"]],
                }
            )
        )
    assert (
        module.scaling_verdict(tmp_path, run, schedule["config_sha256"])["evidence_status"]
        == "MEASURED"
    )
    path = tmp_path / "train-rolling-w4-r3/prepared-supply.json"
    document = json.loads(path.read_text())
    document["seconds"] = 59.9
    path.write_text(json.dumps(document))
    assert (
        module.scaling_verdict(tmp_path, run, schedule["config_sha256"])["evidence_status"]
        == "INSUFFICIENT_EVIDENCE"
    )
    document["config_sha256"] = "foreign"
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="configuration differs"):
        module.scaling_verdict(tmp_path, run, schedule["config_sha256"])


def test_cpu_host_memory_provider_ceiling_is_admitted_offline() -> None:
    module = importlib.import_module("modal_a100_qualification.rolling_scaling")
    run, resources, _ = scaling_documents()
    resources["memory_mib"] = 337 * 1024
    with pytest.raises(ValueError, match="336 GiB"):
        module.scaling_schedule(run, resources)


def test_failed_attempt_without_training_report_is_not_labeled_unrun(tmp_path: Path) -> None:
    module = importlib.import_module("modal_a100_qualification.rolling_scaling")
    run, resources, _ = scaling_documents()
    schedule = module.scaling_schedule(run, resources)
    result = module.scaling_verdict(
        tmp_path,
        run,
        schedule["config_sha256"],
        [{"name": "train-rolling-w2-r1", "status": "FAILED", "error": "worker timeout"}],
    )
    case = next(row for row in result["cases"] if row["name"] == "rolling-w2-r1")
    assert case["training"] == "FAILED"
    assert case["error"] == "worker timeout"


@pytest.mark.parametrize("tamper", [False, True])
def test_runtime_uses_reserved_caps_and_checks_derived_configs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tamper: bool
) -> None:
    import shutil

    from test_modal_a100_packet import write_valid_packet

    module = importlib.import_module("modal_a100_qualification.runtime")
    planning = importlib.import_module("modal_a100_qualification.plan")
    write_valid_packet(tmp_path)
    valid = json.loads((tmp_path / "run.json").read_text())
    run, resources, prices = scaling_documents()
    run["manifest"] = valid["manifest"]
    run["training"]["model"] = valid["training"]["model"]
    plan = planning.validate_documents(run, resources, prices)
    plan["source_revision"] = tmp_path.name
    plan["protocol_sha256"] = planning.digest(plan)
    packet = {"plan": plan, "run": run, "resources": resources, "prices": prices}
    workspace = Path("/tmp/r0-a100-qualification") / plan["protocol_sha256"]
    assert not workspace.exists()
    deadlines: list[float] = []

    def empty(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return {}

    def no_op(*_args: Any, **_kwargs: Any) -> None:
        return None

    def zero(*_args: Any) -> int:
        return 0

    monkeypatch.setattr(module, "verify_source", empty)
    monkeypatch.setattr(module, "hardware", empty)
    monkeypatch.setattr(module.time, "monotonic", lambda: 1000.0)
    monkeypatch.setattr(module, "snapshot", empty)
    monkeypatch.setattr(module, "verify_snapshot", no_op)
    monkeypatch.setattr(module, "tree_bytes", zero)

    def command(args: list[str], **kwargs: Any) -> dict[str, Any]:
        deadlines.append(kwargs["deadline"])
        if "--out" in args:
            out = Path(args[args.index("--out") + 1])
            out.write_text(json.dumps({"status": "AUDITED", "verified_datasets": 20}))
        if tamper:
            path = workspace / "scaling-configs/rolling-w1-r1.json"
            document = json.loads(path.read_text())
            document["rolling"]["workers"] = 2
            path.write_text(json.dumps(document))
        return {"exit_code": 0}

    monkeypatch.setattr(module, "run_command", command)
    try:
        result = module.execute_phase(
            packet, "cpu", source=tmp_path, volume=tmp_path / "volume", commit=lambda: None
        )
        assert deadlines[0] == 2830.0
        if tamper:
            assert result["status"] == "FAILED"
            assert "configuration changed" in result["error"]
            assert len(deadlines) == 1
        else:
            assert result["status"] == "PREPARED"
            import hashlib

            assert (
                result["cpu_audit_sha256"]
                == hashlib.sha256((workspace / "inventory-audit.json").read_bytes()).hexdigest()
            )
            assert len(deadlines) == 13
            assert deadlines[-1] == 1150.0
    finally:
        if workspace.exists():
            shutil.rmtree(workspace)


def test_declared_worker_memory_covers_public_construction_and_codec_reserve() -> None:
    module = importlib.import_module("modal_a100_qualification.rolling_scaling")
    from r0.modules.delivery import Manifest, rolling_producer_memory_requirement

    run, resources, _ = scaling_documents()
    minimum = rolling_producer_memory_requirement(
        Manifest.from_document(run["manifest"]), run["rolling"]["dataset_bytes_upper"]
    )
    run["rolling_scaling"]["producer_memory_bytes"] = minimum - 1
    with pytest.raises(ValueError, match="construction and codec"):
        module.scaling_schedule(run, resources)
    run["rolling_scaling"]["producer_memory_bytes"] = minimum
    assert module.scaling_schedule(run, resources)["minimum_producer_memory_bytes"] == minimum


def test_generation_segment_excludes_cpu_clock_and_keeps_parallel_worker_spans(
    tmp_path: Path,
) -> None:
    module = importlib.import_module("prepared_training_measurement")
    journal = tmp_path / "events.jsonl"
    rows = [
        {"event": "opened", "time_ns": 1},
        {
            "event": "produced",
            "index": 0,
            "pid": 1,
            "worker_started": 9999,
            "worker_finished": 10000,
        },
        {"event": "opened", "time_ns": 2},
        {"event": "produced", "index": 8, "pid": 2, "worker_started": 100, "worker_finished": 102},
        {"event": "produced", "index": 9, "pid": 3, "worker_started": 100, "worker_finished": 103},
    ]
    journal.write_text("".join(json.dumps(row) + "\n" for row in rows))
    result = module.rolling_generation_segment(journal, relative_to=tmp_path / "run")
    assert result["rolling_current_open_event_index"] == 2
    assert result["rolling_opened_time_ns"] == 2
    assert result["rolling_events"] == "../events.jsonl"
    assert [row["index"] for row in result["rolling_generation_events"]] == [8, 9]
    assert [row["worker_started"] for row in result["rolling_generation_events"]] == [100, 100]


def test_compare_batching_reserves_both_schedules_and_separate_inventories(tmp_path: Path) -> None:
    plan = importlib.import_module("modal_a100_qualification.plan")
    scaling = importlib.import_module("modal_a100_qualification.rolling_scaling")
    run, resources, prices = scaling_documents()
    run["rolling_scaling"]["compare_batching"] = True
    with pytest.raises(ValueError, match="inventory caps"):
        plan.validate_documents(run, resources, prices)
    resources.update(workspace_bytes=128 * 2**30, retained_bytes=256 * 2**30)
    with pytest.raises(ValueError, match="phase"):
        plan.validate_documents(run, resources, prices)
    resources.update(cpu_seconds=7000, gpu_seconds=42000)
    schedule = plan.validate_documents(run, resources, prices)["stage_schedule"]
    assert len(schedule["cases"]) == 22
    assert len(schedule["phases"]["cpu"]["stage_seconds"]) == 22
    assert schedule["inventory_reservation_bytes"] == 96 * 2**30
    configs = scaling.derived_configs(run)
    assert len(configs) == 22
    for repeat in (1, 2, 3):
        for workers in (1, 2, 4):
            pair = [
                case
                for case in schedule["cases"]
                if case["repeat"] == repeat and case["workers"] == workers
            ]
            assert {case["batching"] for case in pair} == {"ordered", "ready-first"}
            a, b = (configs[case["name"]] for case in pair)
            assert {a["rolling"].pop("batching"), b["rolling"].pop("batching")} == {
                "ordered",
                "ready-first",
            }
            assert a == b
    run["rolling_scaling"].pop("compare_batching")
    run["rolling"]["batching"] = "ready-first"
    assert (
        plan.validate_documents(run, resources, prices)["stage_schedule"]["cases"][2]["batching"]
        == "ready-first"
    )
    run["rolling"]["batching"] = "unknown"
    with pytest.raises(ValueError, match="batching"):
        plan.validate_documents(run, resources, prices)


def test_paired_results_validate_order_and_measure_only_the_training_window(tmp_path: Path) -> None:
    scaling = importlib.import_module("modal_a100_qualification.rolling_scaling")
    run, _, prices = scaling_documents()
    run["rolling_scaling"]["compare_batching"] = True
    case = next(c for c in scaling.cases(run) if c.get("batching") == "ready-first")
    name = case["name"]
    folder = tmp_path / f"train-{name}"
    folder.mkdir()
    (tmp_path / "prices.json").write_text(json.dumps(prices))
    (tmp_path / "gpu-samples.csv").write_text(
        "2026/01/01 00:00:00.000,0,A,B,C,81920,4,0\n2026/01/01 00:00:02.000,0,A,B,C,81920,4,80\n"
    )
    (folder / "report.json").write_text(json.dumps({"status": "PASS"}))
    order = [0, 2, 1, *range(3, 20)]
    supply = dict(
        config_sha256="hash",
        status="MEASURED",
        seconds=60,
        measured_updates=8,
        datasets_per_second=2,
        data_wait_fraction=0.25,
        batching="ready-first",
        delivery_order=order,
        measurement_started_unix=1767225601,
        measurement_finished_unix=1767225661,
    )

    def result() -> dict[str, Any]:
        (folder / "prepared-supply.json").write_text(json.dumps(supply))
        return scaling.scaling_verdict(tmp_path, run, {name: "hash"})

    row = next(r for r in result()["cases"] if r["name"] == name)
    assert row["batch_metrics"]["gpu_utilization_median_percent"] == 80
    assert row["batch_metrics"]["gpu_allocation_cost_per_million"] == pytest.approx(4e6 / 7200)
    assert row["batch_metrics"]["out_of_order_batches"] == 2
    order[2] = 2
    with pytest.raises(ValueError, match="order"):
        result()
