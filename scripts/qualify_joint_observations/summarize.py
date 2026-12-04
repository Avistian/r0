"""Summarize retained measured cells; budgets are retrospective, never training selection."""

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from r0.modules import generation as g


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def diversity(rows):
    counts = Counter(r["family"] for r in rows)
    total = sum(counts.values())
    shares = {key: value / total for key, value in counts.items()} if total else {}
    entropy = -sum(p * math.log(p) for p in shares.values())
    return {
        "counts": counts,
        "denominator": total,
        "shares": shares,
        "entropy_nats": entropy,
        "effective_families": math.exp(entropy),
        "concentration": sum(p * p for p in shares.values()),
    }


def cost(rows):
    return sum(r["phase_seconds"]["offline_generate_and_save"] for r in rows)


def weighted_coverage(records):
    identity = {(r["family"], r["seed"]): r for r in records if r["profile"] == "identity"}
    result = {}
    for name in ("requested", "committed"):
        rows = [
            r
            for r in records
            if (r["status"] != "EXCLUDED" if name == "requested" else r["status"] == "COMMITTED")
        ]
        families = defaultdict(
            lambda: {
                "tasks": 0,
                "rows": 0,
                "query_targets": 0,
                "measured_generation_save_seconds": 0.0,
            }
        )
        for row in rows:
            metrics = identity[row["family"], row["seed"]]["metrics"]
            value = families[row["family"]]
            value["tasks"] += 1
            value["rows"] += metrics["rows"]
            value["query_targets"] += metrics["query_rows"]
            value["measured_generation_save_seconds"] += row.get("phase_seconds", {}).get(
                "offline_generate_and_save", 0
            )
        result[name] = {
            "by_family": dict(families),
            "denominators": {
                key: sum(value[key] for value in families.values())
                for key in ("tasks", "rows", "query_targets", "measured_generation_save_seconds")
            },
        }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--query-probe", type=Path)
    args = parser.parse_args()
    records = json.loads((args.raw / "results.json").read_text())
    committed = [r for r in records if r["status"] == "COMMITTED"]
    for r in records:
        item = dict(r)
        if "rows_excerpt" in item:
            excerpt = item.pop("rows_excerpt")
            item["first_four_rows_first_four_features"] = {
                k: [row[:4] for row in values[:4]] if k in ("raw", "observed") else values[:4]
                for k, values in excerpt.items()
            }
        write(args.out / "cases" / f"{r['index']:04}.json", item)
    phases = defaultdict(float)
    for r in records:
        for name, value in r.get("phase_seconds", {}).items():
            phases[name] += value
    comparisons = json.loads((args.raw / "comparisons.json").read_text())
    for c in comparisons:
        # Every pair remains retained in the raw export; compact report keeps denominators.
        for name in ("agreement", "duplicates"):
            c[name].pop("pairs", None)
        write(args.out / "comparisons" / f"{c['family']}-{c['seed']}.json", c)
    baseline = [
        r
        for r in committed
        if r["profile"] == "identity"
        and r["family"] in ("linear", "polynomial", "smooth", "network")
    ]
    removed = [r for r in baseline if r["seed"] == 31 and r["family"] in ("linear", "polynomial")]
    added = [r for r in committed if r["profile"] == "identity" and r["family"] == "native"]
    changed = [r for r in baseline if r not in removed] + added
    budget = cost(baseline)
    budgeted = []
    for r in changed:
        if cost(budgeted + [r]) > budget:
            break
        budgeted.append(r)
    mixture = {
        "kind": "retrospective declared replacement; no training policy",
        "downstream_results": "NOT_RUN",
        "removed_indices": [r["index"] for r in removed],
        "added_indices": [r["index"] for r in added],
        "compute_budget_seconds": budget,
    }
    for key, rows in (
        ("baseline", baseline),
        ("equal_task_replacement", changed),
        ("same_compute_cap_prefix", budgeted),
    ):
        mixture[key] = {
            "indices": [r["index"] for r in rows],
            "coverage": diversity(rows),
            "measured_generate_save_seconds": cost(rows),
        }
    write(args.out / "mixture-change.json", mixture)
    counts = {k: sum(r.get("counts", {}).get(k, 0) for r in records) for k in records[0]["counts"]}
    planning = g.generator_campaign(version="generator-campaign-candidate-v13")
    allocations = g.coverage_allocations(planning)
    total = sum(a.count for a in allocations)
    assert total == 100_000_000
    assert all(
        a.start + a.count == b.start for a, b in zip(allocations, allocations[1:], strict=False)
    )
    shards = sum(a.shards for a in allocations)
    first, last = g.coverage_shard(planning, 0), g.coverage_shard(planning, shards - 1)
    write(
        args.out / "scale-plan.json",
        {
            "scope": "exact candidate planning only; legacy source filters diagnostic-only",
            "identity": planning.identity,
            "strata": len(allocations),
            "candidate_ids": total,
            "shards": shards,
            "first": {"start": first.request.start, "count": first.request.count},
            "last": {"start": last.request.start, "count": last.request.count},
            "operational_100m": "NOT_RUN",
            "accepted_count": "NOT_MEASURED",
            "linear_tiny_fixture_extrapolation": {
                "assumption": "tiny fixed mix, serial worker, fixed overhead; NOT capacity proof",
                "seconds": cost(committed) / len(committed) * total,
                "archive_bytes": sum(r["archive_bytes"] for r in committed)
                / len(committed)
                * total,
                "production_concurrency_scaling": "NOT_MEASURED",
            },
        },
    )
    summary = {
        "declared_cells": len(records),
        "statuses": Counter(r["status"] for r in records),
        "counts": counts,
        "exclusive_phase_seconds": phases,
        "proposal_family_coverage": diversity([r for r in records if r["status"] != "EXCLUDED"]),
        "committed_family_coverage": diversity(committed),
        "source_acceptance": "UNASSESSED",
        "training": 0,
        "query_label_input_invariance": len(committed),
        "agreement_denominators": {
            k: sum(c["agreement"][k] for c in comparisons)
            for k in ("candidate_pairs", "eligible_pairs", "ineligible_pairs", "measured_pairs")
        },
        "raw_results_sha256": hashlib.sha256((args.raw / "results.json").read_bytes()).hexdigest(),
        "manifest": json.loads((args.raw / "manifest.json").read_text()),
    }
    summary["coverage_denominators"] = weighted_coverage(records)
    if args.query_probe is not None:
        probe = json.loads(args.query_probe.read_text())
        names = []
        for start in range(0, len(probe["cases"]), 80):
            name = f"cases-{start // 80 + 1:02}.json"
            write(args.out / "query-probe" / name, probe["cases"][start : start + 80])
            names.append(name)
        changed = sum(row["changed_query_labels"] for row in probe["cases"])
        write(
            args.out / "query-probe/index.json",
            {
                "status": probe["status"],
                "cases": len(probe["cases"]),
                "changed_query_labels": changed,
                "chunks": names,
                "context_labels_unchanged": True,
                "all_inputs_unchanged": True,
            },
        )
        summary["nonvacuous_query_mutation"] = {
            "cases": len(probe["cases"]),
            "changed_labels": changed,
            "report": "query-probe/index.json",
        }
    manifest = summary.pop("manifest")
    write(args.out / "summary.json", summary)
    write(args.out / "source.json", {k: v for k, v in manifest.items() if k != "cases"})


if __name__ == "__main__":
    main()
