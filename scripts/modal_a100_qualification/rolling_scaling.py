"""Opt-in, fully reserved rolling worker comparisons with frozen per-case configs."""

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, cast

from modal_a100_qualification.batch_metrics import batch_metrics

VERSION = "rolling-scaling-v1"
BASE_CPU = ("prepare-replay", "audit-inventory", "check-dimensions", "export-compact")


def _hash(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _positive(value: Any, name: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"rolling scaling {name} must be a positive integer")
    return value


def cases(run: dict[str, Any]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = [
        {"name": "replay-diagnostic", "transport": "replay", "workers": 0, "repeat": None}
    ]
    scaling = run["rolling_scaling"]
    compare = scaling.get("compare_batching", False)
    policy = run["rolling"].get("batching", "ordered")
    conditions = [("compact", 0)]
    conditions.extend((f"rolling-w{w}", w) for w in scaling["workers"])
    for repeat in range(3):
        for condition, workers in conditions[repeat:] + conditions[:repeat]:
            policies = [policy]
            if workers and compare:
                policies = ["ordered", "ready-first"]
                if repeat % 2:
                    policies.reverse()
            for batching in policies:
                suffix = f"-{batching}" if workers and compare else ""
                case: dict[str, Any] = dict(
                    name=f"{condition}{suffix}-r{repeat + 1}",
                    transport="rolling" if workers else "compact",
                    workers=workers,
                    repeat=repeat + 1,
                )
                if workers and (compare or "batching" in run["rolling"]):
                    case["batching"] = batching
                result.append(case)
    return result


def derived_configs(run: dict[str, Any]) -> dict[str, dict[str, Any]]:
    scaling = run["rolling_scaling"]
    documents: dict[str, dict[str, Any]] = {}
    for case in cases(run):
        document = copy.deepcopy(run)
        document.pop("rolling_scaling")
        if case["workers"]:
            if "batching" in case:
                document["rolling"]["batching"] = case["batching"]
            document["rolling"].update(
                workers=case["workers"],
                producer_memory_bytes=scaling["producer_memory_bytes"],
                producer_memory_budget_bytes=scaling["producer_memory_budget_bytes"],
            )
        documents[case["name"]] = document
    return documents


def scaling_schedule(run: dict[str, Any], resources: dict[str, Any]) -> dict[str, Any] | None:
    if "rolling_scaling" not in run:
        return None
    scaling = cast(dict[str, Any], run["rolling_scaling"])
    keys = {
        "version",
        "workers",
        "repetitions",
        "producer_memory_bytes",
        "producer_memory_budget_bytes",
        "host_headroom_bytes",
        "evidence_reserve_bytes",
        "budgets",
    }
    if (
        type(scaling) is not dict
        or set(scaling) - {"compare_batching"} != keys
        or scaling["version"] != VERSION
    ):
        raise ValueError("rolling_scaling requires the explicit rolling-scaling-v1 fields")
    if type(scaling.get("compare_batching", False)) is not bool or (
        scaling.get("compare_batching") and "batching" in run["rolling"]
    ):
        raise ValueError("rolling compare_batching requires a boolean and no fixed batching policy")
    if resources["mode"] != "smoke" or run.get("qualification_stop_after", "gpu") != "gpu":
        raise ValueError("rolling scaling is a separate smoke-mode GPU protocol")
    workers = cast(list[int], scaling["workers"])
    if (
        type(workers) is not list
        or not workers
        or any(type(w) is not int or not 1 <= w <= 16 for w in workers)
        or workers != sorted(set(workers))
        or type(scaling["repetitions"]) is not int
        or scaling["repetitions"] != 3
    ):
        raise ValueError(
            "rolling scaling requires sorted unique workers in 1..16 and three repeats"
        )
    if run["training"]["max_steps"] < 10:
        raise ValueError("rolling scaling requires two warmup and at least eight measured updates")
    for name in (
        "producer_memory_bytes",
        "producer_memory_budget_bytes",
        "host_headroom_bytes",
        "evidence_reserve_bytes",
    ):
        _positive(scaling[name], name)
    from r0.modules.delivery import Manifest, rolling_producer_memory_requirement

    minimum = rolling_producer_memory_requirement(
        Manifest.from_document(run["manifest"]), run["rolling"]["dataset_bytes_upper"]
    )
    if scaling["producer_memory_bytes"] < minimum:
        raise ValueError("rolling producer memory is below construction and codec reservation")
    if resources["memory_mib"] > 336 * 1024:
        raise ValueError("rolling scaling CPU preparation host exceeds 336 GiB provider ceiling")
    if resources["cpu_cores"] < max(workers):
        raise ValueError("rolling worker count exceeds allocated CPU cores")
    if (
        max(workers) * scaling["producer_memory_bytes"] > scaling["producer_memory_budget_bytes"]
        or scaling["producer_memory_budget_bytes"] + scaling["host_headroom_bytes"]
        > resources["memory_mib"] * 1024**2
    ):
        raise ValueError("rolling producer budgets plus explicit headroom exceed host allocation")
    inventories = 2 + sum(bool(case["workers"]) for case in cases(run))
    storage = inventories * run["storage_bytes"] + scaling["evidence_reserve_bytes"]
    if storage > resources["workspace_bytes"]:
        raise ValueError(
            "rolling scaling requires all per-case inventory caps plus evidence reserve"
        )
    budgets = cast(dict[str, Any], scaling["budgets"])
    if type(budgets) is not dict or set(budgets) != {
        "cpu_steps",
        "prefill_seconds",
        "step_overhead_seconds",
        "phase_overhead_seconds",
    }:
        raise ValueError("rolling scaling requires explicit CPU, prefill, step and phase budgets")
    cpu = cast(dict[str, Any], budgets["cpu_steps"])
    if type(cpu) is not dict or set(cpu) != set(BASE_CPU):
        raise ValueError("rolling scaling CPU budgets must cover all four base stages")
    overhead = _positive(budgets["step_overhead_seconds"], "step overhead")
    margin = _positive(budgets["phase_overhead_seconds"], "phase overhead")
    if margin < 10:
        raise ValueError("rolling scaling phase overhead must include cleanup")
    cpu_caps = {name: _positive(cpu[name], name) + overhead for name in BASE_CPU}
    for case in cases(run):
        if case["workers"]:
            cpu_caps[f"prepare-{case['name']}"] = (
                _positive(budgets["prefill_seconds"], "prefill") + overhead
            )
    gpu_caps = {
        f"train-{case['name']}": run["training"]["max_wall_seconds"] + overhead
        for case in cases(run)
    }
    phases = {}
    for phase, caps in (("cpu", cpu_caps), ("gpu", gpu_caps)):
        if any(cap > resources["step_seconds"] for cap in caps.values()):
            raise ValueError("rolling scaling stage exceeds step_seconds")
        required = sum(caps.values()) + margin
        if required > resources[f"{phase}_seconds"]:
            raise ValueError(f"rolling scaling full {phase} schedule exceeds phase allocation")
        phases[phase] = {"stage_seconds": caps, "required_seconds": required}
    return {
        "version": VERSION,
        "cases": cases(run),
        "phases": phases,
        "config_sha256": {name: _hash(document) for name, document in derived_configs(run).items()},
        "inventory_reservation_bytes": storage,
        "scope": "ROLLING_SCALING_ONLY",
        "producer_memory_bytes": scaling["producer_memory_bytes"],
        "minimum_producer_memory_bytes": minimum,
        "producer_memory_budget_bytes": scaling["producer_memory_budget_bytes"],
        "host_headroom_bytes": scaling["host_headroom_bytes"],
    }


def prepare_configs(
    root: Path, run: dict[str, Any], schedule: dict[str, Any], *, create: bool
) -> None:
    directory = root / "scaling-configs"
    if create:
        directory.mkdir(exist_ok=False)
        for name, document in derived_configs(run).items():
            with (directory / f"{name}.json").open("x") as handle:
                handle.write(json.dumps(document, indent=2) + "\n")
    for name, expected in schedule["config_sha256"].items():
        if _hash(json.loads((directory / f"{name}.json").read_text())) != expected:
            raise ValueError(f"rolling scaling derived configuration changed: {name}")


def scaling_verdict(
    root: Path,
    run: dict[str, Any],
    expected_hashes: dict[str, str],
    attempts: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for case in cases(run):
        folder = root / f"train-{case['name']}"
        row: dict[str, Any] = {**case, "training": "NOT_RUN", "evidence": "INSUFFICIENT_EVIDENCE"}
        attempted = next(
            (attempt for attempt in (attempts or []) if attempt["name"] == f"train-{case['name']}"),
            None,
        )
        if (folder / "report.json").exists():
            training = json.loads((folder / "report.json").read_text())
            row["training"] = training.get("status", "UNKNOWN")
        if attempted is not None and attempted["status"] in ("FAILED", "STARTED"):
            row.update(training="FAILED", error=attempted.get("error", "incomplete attempt"))
        if (folder / "prepared-supply.json").exists():
            supply = json.loads((folder / "prepared-supply.json").read_text())
            if supply.get("config_sha256") != expected_hashes[case["name"]]:
                raise ValueError(f"scaling result configuration differs: {case['name']}")
            row.update(
                measured_updates=supply.get("measured_updates", 0),
                seconds=supply.get("seconds", 0),
                supply=supply,
            )
            if row["training"] == "PASS" and "batching" in case:
                row["batch_metrics"] = batch_metrics(root, run, case["batching"], supply)
            if (
                row["training"] == "PASS"
                and supply.get("status") == "MEASURED"
                and row["measured_updates"] >= 8
                and row["seconds"] >= 60
            ):
                row["evidence"] = "MEASURED"
        rows.append(row)
    compared = [row for row in rows if row["repeat"] is not None]
    return {
        "status": "ROLLING_SCALING_ONLY",
        "evidence_status": "MEASURED"
        if all(row["evidence"] == "MEASURED" for row in compared)
        else "INSUFFICIENT_EVIDENCE",
        "cases": rows,
        "storage_recommendation": "NOT_MEASURED",
        "scope": (
            "Three rotated repeats at the frozen schedule; replay is diagnostic only. "
            "Not full qualification or proof of maximum GPU utilization."
        ),
    }
