"""Per-case diagnostics for finite rolling schedules on the same GPU host."""

import csv
import json
import statistics
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def _utilization(root: Path, supply: dict[str, Any]) -> list[float]:
    samples: list[float] = []
    path = root / "gpu-samples.csv"
    if not path.exists() or "measurement_started_unix" not in supply:
        return samples
    for row in csv.reader(path.read_text().splitlines()):
        if len(row) != 8:
            continue
        try:
            stamp = datetime.strptime(row[0].strip(), "%Y/%m/%d %H:%M:%S.%f")
            when = stamp.replace(tzinfo=UTC).timestamp()
            percent = float(row[7])
        except ValueError:
            continue
        if (
            supply["measurement_started_unix"] <= when < supply["measurement_finished_unix"]
            and 0 <= percent <= 100
        ):
            samples.append(percent)
    return samples


def batch_metrics(
    root: Path, run: dict[str, Any], policy: str, supply: dict[str, Any]
) -> dict[str, Any]:
    tasks = run["manifest"]["tasks"]
    order: list[int] = supply["delivery_order"]
    if (
        supply["batching"] != policy
        or any(type(i) is not int for i in order)
        or sorted(order) != list(range(len(tasks)))
        or (policy == "ordered" and order != sorted(order))
    ):
        raise ValueError("invalid rolling delivery order or policy")
    batch = run["batch_datasets"]
    changed = 0
    delta: Counter[str] = Counter()
    skew = 0
    for start in range(0, len(order), batch):
        indices = order[start : start + batch]
        scheduled = range(start, start + batch)
        changed += indices != list(scheduled)
        delta.update(tasks[i]["stratum"] for i in indices)
        delta.subtract(tasks[i]["stratum"] for i in scheduled)
        skew = max(skew, max(abs(value) for value in delta.values()))
    samples = _utilization(root, supply)
    prices = json.loads((root / "prices.json").read_text())
    rate = supply.get("datasets_per_second")
    cost = prices["gpu_allocation_cost_per_hour"] * 1_000_000 / (3600 * rate) if rate else None
    return dict(
        out_of_order_batches=changed,
        max_family_count_difference_at_batch_boundary=skew,
        gpu_utilization_samples=len(samples),
        gpu_utilization_median_percent=statistics.median(samples) if samples else None,
        gpu_allocation_cost_per_million=cost,
        currency=prices["currency"],
        scope="Order covers every update. GPU samples and projected allocation cost use the "
        "post-warmup window only. Excludes CPU preparation, storage, startup and transfer.",
    )
