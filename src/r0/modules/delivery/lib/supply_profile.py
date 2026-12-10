"""Measured-cohort generator costs and non-overlapping consumer wall-time stages."""

import statistics
from typing import Any

COST_COLUMNS = (
    ("generation_seconds", "Generate"),
    ("validation_seconds", "Validate"),
    ("hash_seconds", "Hash"),
    ("serialization_seconds", "Serialize"),
    ("cpu_seconds", "Worker CPU"),
)


def summarize_profiles(
    events: list[dict[str, Any]], measured: list[dict[str, Any]], seconds: float | None
) -> dict[str, Any]:
    config = next(e for e in events if e["event"] == "supply_started")
    given = {e["episode_id"]: e for e in events if e["event"] == "delivered"}
    generated = {e["index"]: e for e in events if e["event"] == "generated"}
    strata: dict[str, dict[str, Any]] = {}
    if config["mode"] == "stream":
        for update in measured:
            for task_id in update["task_ids"]:
                item = generated.get(given[task_id]["index"])
                if item is None or "stratum" not in item:
                    continue
                row = strata.setdefault(
                    item["stratum"],
                    dict(
                        datasets=0,
                        targets=0,
                        wall_samples=[],
                        receive_delay_seconds=0.0,
                        **{key: 0.0 for key, _label in COST_COLUMNS},
                    ),
                )
                row["datasets"] += 1
                row["targets"] += item["targets"]
                row["wall_samples"].append(item["finished"] - item["started"])
                row["receive_delay_seconds"] += max(0.0, item["received"] - item["finished"])
                for key, _label in COST_COLUMNS:
                    row[key] += item[key]
    for row in strata.values():
        samples = row.pop("wall_samples")
        row["worker_wall_seconds"] = sum(samples)
        row["median_worker_wall_seconds"] = statistics.median(samples)
        row["max_worker_wall_seconds"] = max(samples)
    pipeline: dict[str, float] = {
        key: sum(u.get("stages", {}).get(key, 0.0) for u in measured)
        for key in (
            "retrieval_seconds",
            "deserialization_seconds",
            "episode_seconds",
            "scheduling_logging_seconds",
        )
    }
    pipeline["learner_wall_seconds"] = sum(u["finished"] - u["ready"] for u in measured)
    pipeline["loop_overhead_seconds"] = max(0.0, (seconds or 0.0) - sum(pipeline.values()))
    return dict(
        generator_profile=dict(
            scope="Generation costs for datasets consumed in measured updates, including "
            "prefetched "
            "production before measurement. Summed worker times can overlap; receive delay "
            "includes IPC and parent scheduling. Resident pool reuse has no measured "
            "generation cohort.",
            strata=strata,
        ),
        pipeline_profile=pipeline,
    )


def profile_markdown(attempts: list[dict[str, Any]]) -> str:
    lines = [
        "## Pipeline timing",
        "",
        "Percentages use summed measured wall time across completed repeats. Learner wall time "
        "includes preprocessing, transfer and training; it is not GPU busy time.",
        "",
        "| Condition | Retrieval % | Decode % | Episode preparation % | "
        "Scheduling/logging % | Learner wall % |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    groups: dict[str, list[dict[str, Any]]] = {}
    for attempt in attempts:
        if (
            attempt["status"] == "COMPLETED"
            and attempt.get("report", {}).get("status") == "COMPLETED"
        ):
            groups.setdefault(attempt["condition"], []).append(attempt["report"])
    for name, reports in groups.items():
        seconds = sum(r["measured_seconds"] for r in reports)
        values = [
            100 * sum(r["pipeline_profile"][key] for r in reports) / seconds
            for key in (
                "retrieval_seconds",
                "deserialization_seconds",
                "episode_seconds",
                "scheduling_logging_seconds",
                "learner_wall_seconds",
            )
        ]
        lines.append(f"| {name} | " + " | ".join(f"{v:.2f}" for v in values) + " |")
    lines.extend(
        [
            "",
            "## Per-generator cost",
            "",
            "Measured-consumption cohort, including prefetch before measurement. Times are per "
            "dataset and include contention. Worker wall and CPU totals overlap across producers, "
            "so do not sum them into elapsed run time.",
            "",
            "| Condition | Stratum | Datasets | "
            + " | ".join(f"{label} ms/dataset" for _key, label in COST_COLUMNS)
            + " |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for name, reports in groups.items():
        names = {name for r in reports for name in r["generator_profile"]["strata"]}
        for stratum in sorted(names):
            rows = [
                r["generator_profile"]["strata"][stratum]
                for r in reports
                if stratum in r["generator_profile"]["strata"]
            ]
            count = sum(row["datasets"] for row in rows)
            values = [1000 * sum(row[key] for row in rows) / count for key, _label in COST_COLUMNS]
            lines.append(
                f"| {name} | {stratum} | {count} | " + " | ".join(f"{v:.2f}" for v in values) + " |"
            )
    return "\n".join(lines) + "\n"
