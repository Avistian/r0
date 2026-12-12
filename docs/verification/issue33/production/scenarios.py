"""Generate offline follow-up receipts and sensitivity scenarios from the two downloads."""

import csv
import hashlib
import json
import sys
from pathlib import Path
from statistics import median

from supply import run, write_csv


def read(p):
    return json.loads(p.read_bytes())


def review(p, source):
    cpu, gpu = (read(p / f"{role}-result.json") for role in ("cpu", "gpu"))
    assert cpu["source_revision"] == gpu["source_revision"] == source
    assert cpu["protocol_sha256"] == gpu["protocol_sha256"] == p.name
    assert (cpu["status"], gpu["status"]) == ("PREPARED", "COMPLETED")
    assert gpu["qualification"]["status"] == "ROLLING_SCALING_ONLY"
    for role, result in (("cpu", cpu), ("gpu", gpu)):
        root = (p / f"{role}-snapshot").resolve()
        total = 0
        for name, digest in result["snapshot"]["sha256"].items():
            file = (root / name).resolve()
            assert file.is_relative_to(root)
            with file.open("rb") as f:
                assert hashlib.file_digest(f, "sha256").hexdigest() == digest
            total += file.stat().st_size
        assert total == result["snapshot"]["bytes"]
        print(source[:8], role, len(result["snapshot"]["sha256"]), total)
    for case in gpu["qualification"]["cases"]:
        assert (case["evidence"], case["training"]) == ("MEASURED", "PASS")
        assert case["measured_updates"] == 22
        assert case["supply"]["datasets"] == 88
    return cpu, gpu


def project(p, cpu, gpu):
    rates = read(p / "../../pricing.json")
    inventory = read(p / "gpu-snapshot/compact/inventory.json")
    assert inventory["datasets"] == 96
    with open("medians.csv", newline="") as f:
        rolling = [r for r in csv.DictReader(f) if r["policy"] == "ready-first"]
    prep = sum(
        step["seconds"]
        for step in cpu["steps"]
        if step["name"]
        in {"prepare-replay", "audit-inventory", "check-dimensions", "export-compact"}
    )
    compact = [
        case for case in gpu["qualification"]["cases"] if case["name"].startswith("compact-r")
    ]
    reference = median(c["supply"]["datasets_per_second"] for c in compact)
    startup = median(
        step["seconds"] for step in gpu["steps"] if step["name"].startswith("train-compact-r")
    ) - median(c["supply"]["seconds"] for c in compact)
    rows = []
    for n in (100_000, 1_000_000):

        def add(mode, files, disk, cpu_s, gpu_s, n=n):
            cpu_cost = cpu_s * rates["cpu_allocation_cost_per_hour"] / 3600
            gpu_cost = gpu_s * rates["gpu_allocation_cost_per_hour"] / 3600
            hours = gpu_s / 3600 + rates["retention_hours"]
            storage = disk / 2**30 * hours * rates["storage_cost_per_gib_hour"]
            fixed = rates["transfer_cost"] + rates["image_build_cost_allowance"]
            rows.append(
                dict(
                    tasks=n,
                    mode=mode,
                    upfront=files,
                    disk_gib=disk / 2**30,
                    cpu_prepare_h=cpu_s / 3600,
                    gpu_h=gpu_s / 3600,
                    elapsed_h=(cpu_s + gpu_s) / 3600,
                    cpu_usd=cpu_cost,
                    gpu_usd=gpu_cost,
                    storage_usd=storage,
                    fixed_allowance_usd=fixed,
                    modeled_usd=cpu_cost + gpu_cost + storage + fixed,
                )
            )

        add("all-compact", n, n * inventory["bytes"] / 96, prep * n / 96, startup + n / reference)
        for r in rolling:
            assert int(r["total_bytes"]) == inventory["bytes"]
            speed = min(float(r["active_rate"]), float(r["measured_rate"]))
            gpu_s = float(r["gpu_train_s"]) - float(r["measured_s"]) + (n - 8) / speed
            add(
                "ready-w" + r["workers"],
                8,
                int(r["peak_rolling_bytes"]),
                float(r["cpu_prepare_s"]),
                gpu_s,
            )
    write_csv("scenarios", rows)


def main(calibration, batching):
    _, original = review(calibration, "5a604d719ffe1c727011d13a2bdc847775ac9a5b")
    cpu, gpu = review(batching, "f946270ab5b8ee4f5152349a32f78c7a7fe803d4")
    rows = []
    for label, result in (("scaling", original), ("batching", gpu)):
        for case in result["qualification"]["cases"]:
            if case["repeat"] is None:
                continue
            s = case["supply"]
            metrics = case.get("batch_metrics", {})
            rows.append(
                dict(
                    packet=label,
                    workers=case["workers"],
                    repeat=case["repeat"],
                    policy=s.get("batching", "ordered") if case["workers"] else "compact",
                    datasets_s=s["datasets_per_second"],
                    wait_pct=100 * s["data_wait_fraction"],
                    changed_batches=metrics.get("out_of_order_batches"),
                    peak_family_gap=metrics.get("max_family_count_difference_at_batch_boundary"),
                )
            )
    assert len(rows) == 33
    write_csv("training", rows)
    run(batching)
    project(batching, cpu, gpu)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    main(*[Path(name).resolve() for name in sys.argv[1:]])
