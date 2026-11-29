"""Exact version-specific observation receipt fields, including optional stages."""

from typing import Any


def observation_fields(record: dict[str, Any]) -> set[str]:
    versions = tuple(f"r0-missing-observation-v{i}" for i in range(1, 12))
    if record.get("version") not in versions:
        raise ValueError("unsupported observation record version")
    version = versions.index(record["version"]) + 1
    fields = {
        "version",
        "plan",
        "seed",
        "binding",
        "initial",
        "final",
        "limits",
        "source_task_id",
        "episode_id",
        "driver_provenance",
    }
    stages = (
        (2, "measurement"),
        (3, "encoding"),
        (4, "quantile"),
        (5, "target_noise"),
        (6, "target_transform"),
        (7, "moments"),
        (8, "imputation"),
        (9, "query_shift"),
        (10, "confounding"),
        (11, "sampling"),
    )
    for introduced, field in stages:
        if version == introduced or (version > introduced and field in record):
            fields.add(field)
    return fields
