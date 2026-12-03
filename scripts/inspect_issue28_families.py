"""Retain finite across-seed family evidence without selecting or training on datasets."""

import argparse
import csv
import hashlib
import json
import platform
import resource
import subprocess
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from issue28_family_census.candidates import (
    FAMILIES,
    build,
    parents,
    plan,
    saturated_control,
    zero_control,
)
from issue28_family_census.metrics import structure, summarize

from r0.modules import explorer as e
from r0.modules import generation as g
from r0.modules import priors as p


def encoded(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def digest(value: Any) -> str:
    return hashlib.sha256(encoded(value)).hexdigest()


def write(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def retain(recipe: Any, case: dict[str, Any], directory: Path, result: dict[str, Any]) -> None:
    phase = "generation"
    started = time.perf_counter()
    costs = result["phase_seconds"]
    try:
        task = p.generate_task(recipe, seed=case["seed"], task_id=case["task_id"])
        costs[phase] = time.perf_counter() - started
        phase, started = "save", time.perf_counter()
        receipt = g.save_group(
            directory / "task.zip", [(case["task_id"], task)], max_bytes=32 * 1024**2
        )
        costs[phase] = time.perf_counter() - started
        phase, started = "load", time.perf_counter()
        reopened = next(g.load_group(directory / "task.zip"))
        costs[phase] = time.perf_counter() - started
        phase, started = "replay", time.perf_counter()
        record = json.loads(reopened.recipe_json)
        replayed = p.generate_task(
            p.recipe_from_dict(record["recipe"]), seed=record["seed"], task_id=record["task_id"]
        )
        assert replayed.recipe_json == task.recipe_json == reopened.recipe_json
        for field in ("inputs", "targets", "scores", "context_indices", "query_indices"):
            assert torch.equal(getattr(task, field), getattr(reopened, field)), field
            assert torch.equal(getattr(task, field), getattr(replayed, field)), field
        assert all(bool(torch.isfinite(t).all()) for t in (task.inputs, task.targets, task.scores))
        costs[phase] = time.perf_counter() - started
        phase, started = "inspection", time.perf_counter()
        graph = parents(recipe)
        card = json.loads(task.mechanism_json)
        flags = sorted(set(card.get("flags", [])))
        std = float(task.scores.to(torch.float64).std(dim=0, unbiased=False).max())
        # Report-only view; every task above stays saved. No target labels enter it.
        included = std > 1e-8 and not any("saturat" in f or "disconnected" in f for f in flags)
        result.update(
            status="PASS",
            reason="",
            **structure(graph),
            flags=flags,
            score_std=std,
            inspection_included=included,
            source_task_id=task.source_task_id,
            mechanism_sha256=hashlib.sha256(task.mechanism_json.encode()).hexdigest(),
            structure_sha256=digest(graph),
            archive_sha256=receipt.sha256,
            archive_bytes=receipt.size_bytes,
            recipe_sha256=hashlib.sha256(task.recipe_json.encode()).hexdigest(),
        )
        if case["index"] == 0:
            write(directory / "trace.json", p.explain_generation(task, [0, 7]))
            if isinstance(recipe, p.NetworkRecipe):
                write(
                    directory / "response-slice.json",
                    e.inspect_curve(task, feature=0, points=17, bounds=(-2.0, 2.0)),
                )
        if result["kind"] == "zero-mechanism-control":
            assert bool((task.scores == 0).all()), "literal zero mechanism oracle"
            assert not included, "zero control must be excluded only from the report view"
        if result["kind"] == "saturated-control":
            assert bool((task.scores == 1).all()), "literal tanh(100) mechanism oracle"
            assert any("saturat" in f for f in flags), "saturated control must expose diagnostics"
            assert not included
        costs[phase] = time.perf_counter() - started
    except Exception:
        costs[phase] = time.perf_counter() - started
        result["failure_phase"] = phase
        raise


def run(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    selected = plan()
    write(output / "selected.json", selected)
    scripts = [
        Path(__file__),
        *sorted(Path(__file__).with_name("issue28_family_census").glob("*.py")),
    ]
    write(
        output / "identity.json",
        {
            "head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "source_diff": subprocess.check_output(["git", "diff", "HEAD", "--", "src"], text=True),
            "scripts": {str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in scripts},
            "selected_sha256": hashlib.sha256((output / "selected.json").read_bytes()).hexdigest(),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "torch_threads": torch.get_num_threads(),
            "cuda_available": torch.cuda.is_available(),
            "scope": "finite authored exploration; no paper mixture/source-law reproduction",
        },
    )
    records: list[dict[str, Any]] = []
    for case in selected:
        directory = output / f"case-{case['task_id']:04d}"
        directory.mkdir()
        result: dict[str, Any] = {
            **case,
            "kind": "sampled",
            "status": "STARTED",
            "phase_seconds": {},
        }
        write(directory / "request.json", case)
        started = time.perf_counter()
        recipe = None
        try:
            recipe, controls = build(case)
            result["phase_seconds"]["construction"] = time.perf_counter() - started
            write(directory / "construction-controls.json", controls)
            retain(recipe, case, directory, result)
        except Exception as error:
            if recipe is None:
                result["phase_seconds"]["construction"] = time.perf_counter() - started
                result["failure_phase"] = "construction"
            result.update(status="FAIL", reason=f"{type(error).__name__}: {error}")
        records.append(result)
        write(directory / "result.json", result)
        if case["index"] == 0 and recipe is not None:
            for kind in ("zero-mechanism-control", "saturated-control", "declared-budget-refusal"):
                folder = directory / kind
                folder.mkdir()
                control: dict[str, Any] = {
                    **case,
                    "kind": kind,
                    "status": "STARTED",
                    "phase_seconds": {},
                }
                started = time.perf_counter()
                try:
                    if kind in ("zero-mechanism-control", "saturated-control"):
                        changed = (
                            zero_control if kind == "zero-mechanism-control" else saturated_control
                        )(recipe)
                        control["phase_seconds"]["construction"] = time.perf_counter() - started
                        retain(changed, case, folder, control)
                    else:
                        limits = replace(p.CausalLimits(), working_bytes=1)
                        try:
                            p.recipe_from_dict(asdict(recipe), limits=limits)
                        except ValueError as error:
                            control.update(status="EXPECTED_REFUSAL", reason=str(error))
                        else:
                            raise AssertionError("caller budget was silently raised")
                        control["phase_seconds"]["admission"] = time.perf_counter() - started
                except Exception as error:
                    control.update(status="FAIL", reason=f"{type(error).__name__}: {error}")
                    control["phase_seconds"].setdefault(
                        "failed_control", time.perf_counter() - started
                    )
                write(folder / "result.json", control)
                records.append(control)
        # An interrupted run still exposes every finished candidate without hiding failures.
        write(output / "records.json", records)
    summary = {
        "families": summarize(records, FAMILIES),
        "control_outcomes": [
            {k: r[k] for k in ("family", "kind", "status", "reason")}
            for r in records
            if r["kind"] != "sampled"
        ],
        "accounting": {
            "attempted": len(selected),
            "saved": sum(r["kind"] == "sampled" and r["status"] == "PASS" for r in records),
            "source_acceptance": "UNASSESSED",
            "yielded": "NOT_MEASURED",
            "acknowledged": "NOT_MEASURED",
            "skipped": 0,
            "trained": 0,
        },
        "filter": {
            "kind": "report-only inspection view",
            "rule": (
                "max score-channel population std >1e-8 and no "
                "saturation/disconnected diagnostic flag"
            ),
            "discarded_archives": 0,
            "production_selection": False,
        },
        "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "timing_qualification": (
            "Per-phase monotonic readings on a shared host; "
            "no throughput benchmark. Peak is whole process, not per-case."
        ),
        "scientific_benefit": "NOT_MEASURED",
        "gpu_agreement": "NOT_RUN",
    }
    write(output / "summary.json", summary)
    columns = [
        "family",
        "kind",
        "seed",
        "task_id",
        "task_type",
        "status",
        "reason",
        "nodes",
        "edges",
        "depth",
        "components",
        "score_std",
        "inspection_included",
        "flags",
        "archive_bytes",
        "source_task_id",
        "recipe_sha256",
        "archive_sha256",
        "phase_seconds",
    ]
    with (output / "cases.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in records:
            writer.writerow(
                {
                    **row,
                    "flags": json.dumps(row.get("flags", [])),
                    "phase_seconds": json.dumps(row["phase_seconds"], sort_keys=True),
                }
            )
    print(
        f"Retained {len(selected)} sampled candidates and "
        f"{len(records) - len(selected)} controls; no rerolls",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
