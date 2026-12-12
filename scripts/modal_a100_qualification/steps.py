"""Compose existing commands; preserve each command's raw metrics and audits."""

from pathlib import Path
from typing import Any

from modal_a100_qualification.rolling_scaling import cases
from modal_a100_qualification.stage_budget import qualification_schedule


def phase_steps(
    phase: str, root: Path, resources: dict[str, Any], run: dict[str, Any]
) -> list[dict[str, Any]]:
    config = str(root / "run.json")
    steps: list[dict[str, Any]] = []
    schedule = qualification_schedule(run, resources)

    def add(name: str, script: str, *args: str, report: str | None = None) -> None:
        cap = (
            schedule["phases"][phase]["stage_seconds"][name]
            if schedule is not None
            else resources["step_seconds"]
        )
        steps.append(
            {"name": name, "script": script, "args": list(args), "report": report, "seconds": cap}
        )

    if phase == "cpu":
        add(
            "prepare-replay",
            "prepared_training.py",
            "prepare",
            config,
            "--inventory",
            str(root / "replay"),
        )
        add(
            "audit-inventory",
            "prepared_training.py",
            "audit",
            config,
            "--inventory",
            str(root / "replay"),
            "--out",
            str(root / "inventory-audit.json"),
            report="inventory-audit.json",
        )
        add(
            "check-dimensions",
            "modal_a100_qualification/check_inventory.py",
            "--config",
            config,
            "--inventory",
            str(root / "replay"),
            "--out",
            str(root / "dimensions.json"),
            report="dimensions.json",
        )
        add(
            "export-compact",
            "prepared_training.py",
            "compact",
            config,
            "--replay",
            str(root / "replay"),
            "--inventory",
            str(root / "compact"),
        )
        if "rolling_scaling" in run:
            for case in cases(run):
                if case["workers"]:
                    add(
                        f"prepare-{case['name']}",
                        "prepared_training.py",
                        "rolling-prepare",
                        str(root / "scaling-configs" / f"{case['name']}.json"),
                        "--inventory",
                        str(root / f"rolling-{case['name']}"),
                        "--out",
                        str(root / f"prepare-{case['name']}.json"),
                        report=f"prepare-{case['name']}.json",
                    )
            return steps
        add(
            "prepare-rolling",
            "prepared_training.py",
            "rolling-prepare",
            config,
            "--inventory",
            str(root / "rolling"),
        )
        return steps
    if phase != "gpu":
        raise ValueError("unknown qualification phase")
    if "rolling_scaling" in run:
        for case in cases(run):
            inventory = f"rolling-{case['name']}" if case["workers"] else case["transport"]
            add(
                f"train-{case['name']}",
                "prepared_training.py",
                "rolling-train" if case["workers"] else "train",
                str(root / "scaling-configs" / f"{case['name']}.json"),
                "--inventory",
                str(root / inventory),
                "--out",
                str(root / f"train-{case['name']}"),
                report=f"train-{case['name']}/report.json",
            )
        return steps
    if resources["mode"] == "sustained":
        assert schedule is not None
        add(
            "supply",
            "supply_benchmark.py",
            "--target-run",
            config,
            "--device",
            "cuda",
            "--seconds",
            str(schedule["benchmark_plans"]["supply"]["required_seconds"]),
            "--repetitions",
            str(resources["repetitions"]),
            "--batch-sizes",
            str(run["batch_datasets"]),
            "--min-datasets",
            str(resources["minimum_datasets"]),
            "--out",
            str(root / "supply"),
            report="supply/report.json",
        )
        add("supply-audit", "audit_supply_packet.py", str(root / "supply"))
        add(
            "delivery",
            "delivery_benchmark.py",
            "--target-run",
            config,
            "--device",
            "cuda",
            "--seconds",
            str(schedule["benchmark_plans"]["delivery"]["required_seconds"]),
            "--repetitions",
            str(resources["repetitions"]),
            "--out",
            str(root / "delivery"),
            report="delivery/report.json",
        )
        add("delivery-audit", "audit_delivery_packet.py", str(root / "delivery"))
        add(
            "delivery-cost",
            "report_delivery_cost.py",
            str(root / "delivery"),
            "--pricing",
            str(root / "delivery-pricing.json"),
            "--out",
            str(root / "delivery-cost.json"),
            report="delivery-cost.json",
        )
    for mode in ("replay", "compact", "rolling"):
        add(
            f"train-{mode}",
            "prepared_training.py",
            "rolling-train" if mode == "rolling" else "train",
            config,
            "--inventory",
            str(root / mode),
            "--out",
            str(root / f"train-{mode}"),
            report=f"train-{mode}/report.json",
        )
    return steps


def prepared_verdict(root: Path, *, mode: str) -> dict[str, Any]:
    import json

    cases: dict[str, dict[str, Any]] = {}
    for transport in ("replay", "compact", "rolling"):
        folder = root / f"train-{transport}"
        training = json.loads((folder / "report.json").read_text())
        supply = json.loads((folder / "prepared-supply.json").read_text())
        if training.get("status") != "PASS":
            raise ValueError(f"{transport} training did not pass")
        enough = (
            supply.get("status") == "MEASURED"
            and supply.get("measured_updates", 0) >= 8
            and supply.get("seconds", 0) >= 60
        )
        cases[transport] = {
            "training": "PASS",
            "sustained_evidence": "MEASURED" if enough else "INSUFFICIENT_EVIDENCE",
            "measured_updates": supply.get("measured_updates", 0),
            "seconds": supply.get("seconds", 0),
        }
    return {
        "status": "SMOKE_ONLY"
        if mode == "smoke"
        else (
            "MEASURED"
            if all(case["sustained_evidence"] == "MEASURED" for case in cases.values())
            else "INSUFFICIENT_EVIDENCE"
        ),
        "transports": cases,
        "gpu_busy_time": "See separate sampled GPU telemetry",
        "storage_recommendation": "NOT_MEASURED",
        "scope": (
            "Actual frozen paths only; no maximum occupancy, cold-disk or learning-quality claim."
        ),
    }
