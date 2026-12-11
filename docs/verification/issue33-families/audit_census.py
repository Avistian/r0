"""Recompute fingerprint parity and finite timing summaries from retained case receipts."""

import csv
import json
import statistics
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).parent
rows = [json.loads(p.read_text()) for p in sorted((ROOT / "census").glob("case-*.json"))]
assert len(rows) == 163
counts = {variant: Counter() for variant in ("before", "after")}
matched = 0
matrix = []
ratios = []
for case_index, row in enumerate(rows):
    name = row["name"]
    for variant in counts:
        counts[variant][row[variant]["measurement_status"]] += 1
    for left, right in zip(row["before"]["samples"], row["after"]["samples"], strict=True):
        assert left["task_id"] == right["task_id"]
        if left["status"] == right["status"] == "PASS":
            assert left["task_hash"] == right["task_hash"], name
            assert left["episode_hash"] == right["episode_hash"], name
            matched += 1
        else:
            assert (left["status"], left.get("error_type"), left.get("error")) == (
                right["status"],
                right.get("error_type"),
                right.get("error"),
            ), name
    entry = dict(
        case_index=case_index,
        name=name,
        status=row["after"]["measurement_status"],
        shape=row["configured_shape"],
    )
    if entry["status"] == "PASS":
        stages = ("generate", "validate", "hash", "episode")
        medians = {
            v: {k: statistics.median(s[k] for s in row[v]["samples"]) for k in stages}
            for v in counts
        }
        entry["stage_speedup"] = {k: medians["before"][k] / medians["after"][k] for k in stages}
        # Includes the redundant caller replay on BOTH sides: this is not delivery latency.
        entry["census_total_ratio"] = statistics.median(
            sum(s[k] for k in stages) for s in row["before"]["samples"]
        ) / statistics.median(sum(s[k] for k in stages) for s in row["after"]["samples"])
        entry["before_generate_ms"] = 1000 * medians["before"]["generate"]
        entry["after_stage_ms"] = {k: 1000 * medians["after"][k] for k in stages}
        ratios.append(entry["census_total_ratio"])
    matrix.append(entry)

blocks = []
for block in range(5):
    before = json.loads((ROOT / "delivery-blocks" / f"{block}-before.json").read_text())
    after = json.loads((ROOT / "delivery-blocks" / f"{block}-after.json").read_text())
    result = {}
    for left, right in zip(before, after, strict=True):
        assert left["stratum"] == right["stratum"]
        for a, b in zip(left["samples"], right["samples"], strict=True):
            assert a["task_hash"] == b["task_hash"]
            assert a["episode_hash"] == b["episode_hash"]
        result[left["stratum"]] = statistics.median(s["total"] for s in left["samples"]) / (
            statistics.median(s["total"] for s in right["samples"])
        )
    blocks.append(result)
summary = dict(
    status="PASS",
    cases=len(rows),
    measurement_statuses=counts,
    matched_task_and_episode_samples=matched,
    median_census_total_ratio=statistics.median(ratios),
    delivery_probe_speedups={
        name: dict(
            median=statistics.median(b[name] for b in blocks),
            minimum=min(b[name] for b in blocks),
            maximum=max(b[name] for b in blocks),
        )
        for name in blocks[0]
    },
)
print(json.dumps(summary, indent=2))
for part in range(2):
    lines = [
        "# Finite CPU census, part " + str(part + 1),
        "",
        "Times are milliseconds per dataset on the local CPU; "
        "shapes are configured rows × features.",
        "`generate` includes producer provenance validation; `validate` is an additional",
        "caller replay. All four stages are present on both sides. Ratios above 1 are",
        "faster; these three-task medians are descriptive, not significance tests.",
        "",
        "| Case | Rows × features | Generate before ms | Generate after ms | "
        "Replay ms | Hash ms | Episode ms | Total before/after |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for entry in matrix[part * 82 : (part + 1) * 82]:
        shape = f"{entry['shape']['rows']} × {entry['shape']['features']}"
        if entry["status"] != "PASS":
            lines.append(f"| {entry['name']} | {shape} | REFUSED | REFUSED | — | — | — | — |")
        else:
            values = " | ".join(f"{v:.3f}" for v in entry["after_stage_ms"].values())
            lines.append(
                f"| {entry['name']} | {shape} | {entry['before_generate_ms']:.3f} | {values} | "
                f"{entry['census_total_ratio']:.2f} |"
            )
    (ROOT / f"matrix-{part + 1}.md").write_text("\n".join(lines) + "\n")

with (ROOT / "generation-times.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(
        [
            "case",
            "configured_rows",
            "configured_features",
            "measurement_status",
            "generation_before_ms",
            "generation_after_ms",
            "generation_before_over_after",
        ]
    )
    for entry in matrix:
        measured = entry["status"] == "PASS"
        writer.writerow(
            [
                entry["name"],
                entry["shape"]["rows"],
                entry["shape"]["features"],
                entry["status"],
                f"{entry['before_generate_ms']:.3f}" if measured else "",
                f"{entry['after_stage_ms']['generate']:.3f}" if measured else "",
                f"{entry['stage_speedup']['generate']:.3f}" if measured else "",
            ]
        )
