"""Predeclared fresh candidate learning curves; no outcome-based filtering or retries."""

import argparse
import hashlib
import json
import platform
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import sklearn
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from scripts.fresh_candidate_screen.recipes import FAMILIES, TASKS, recipe_for


def write(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n")


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=False)
    (out / "tasks").mkdir()
    (out / "curves").mkdir()
    (out / "recipes").mkdir()
    protocol = g.LearningCurveProtocol(
        train_sizes=(8, 32, 128), validation_rows=64, repeats=3, seed=2800099
    )
    entries = [
        dict(
            family=family,
            task_type=kind,
            seed=3000000 + fi * 10000 + ti * 1000 + ri * 100 + i,
            task_id=3000000 + fi * 10000 + ti * 1000 + ri * 100 + i,
            features=3,
            depth=4,
            hidden_width=16,
            regime=regime,
        )
        for fi, family in enumerate(FAMILIES)
        for ti, kind in enumerate(TASKS)
        for ri, regime in enumerate(
            ("source-sampled",)
            if family == "tabicl-mlp-reference"
            else ("low-noise", "higher-noise")
        )
        for i in range(12)
    ]
    files = [
        Path(__file__),
        Path(__file__).with_name("recipes.py"),
        Path(g.probe_learning_curve.__code__.co_filename),
    ]
    manifest = dict(
        version="fresh-candidate-screen-r0-v1",
        entries=entries,
        protocol=asdict(protocol),
        source_revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        source_files={str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
        environment=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            sklearn=sklearn.__version__,
            torch=torch.__version__,
        ),
        qualifications=[
            "Common 3 features; 256 rows, 192 context; "
            "namespaces distinct from controls/old corpus",
            "TabICL reference: noncausal MLP, fixed class count, cat_prob0; "
            "not complete causal/70-30 prior",
            "Authored finite profiles are not whole-source/paper reproduction",
            "No training/GPU/query-label filtering; all failures/unavailable curves retained",
        ],
    )
    write(out / "manifest.json", manifest)
    outcomes = [
        dict(index=i, **entry, status="pending", phase="construction")
        for i, entry in enumerate(entries)
    ]
    write(out / "outcomes.json", outcomes)
    start = time.monotonic()
    for index, entry in enumerate(entries):
        stem = f"{index:03d}"
        outcome = outcomes[index]
        write(out / "outcomes.json", outcomes)
        try:
            recipe, metadata = recipe_for(entry)
            write(out / "recipes" / f"{stem}.json", dict(recipe=asdict(recipe), metadata=metadata))
            outcome["phase"] = "generation"
            task = p.generate_task(recipe, seed=entry["seed"], task_id=entry["task_id"])
            assert task.inputs.shape == (256, 3)
            assert len(task.context_indices) == 192
            assert task.task_type == entry["task_type"]
            outcome["phase"] = "archive"
            g.save_group(
                out / "tasks" / f"{stem}.zip", [(entry["task_id"], task)], max_bytes=32 * 1024**2
            )
            loaded = next(g.load_group(out / "tasks" / f"{stem}.zip"))
            assert torch.equal(loaded.targets, task.targets)
            assert torch.equal(loaded.inputs, task.inputs)
            outcome["phase"] = "probe"
            report = g.probe_learning_curve(loaded, protocol)
            write(out / "curves" / f"{stem}.json", report)
            outcome.update(
                status="reported",
                phase="complete",
                report_status=report["status"],
                source_task_id=task.source_task_id,
            )
        except Exception as exc:
            outcome.update(status="failed", error_type=type(exc).__name__, reason=str(exc))
        write(out / "outcomes.json", outcomes)
        if (index + 1) % 12 == 0:
            print(
                json.dumps(
                    dict(
                        completed=index + 1,
                        total=len(entries),
                        reported=sum(r["status"] == "reported" for r in outcomes),
                        failed=sum(r["status"] == "failed" for r in outcomes),
                    )
                ),
                flush=True,
            )
    assert len(outcomes) == len(entries)
    summary = dict(
        requested=len(entries),
        reported=sum(r["status"] == "reported" for r in outcomes),
        failed=sum(r["status"] == "failed" for r in outcomes),
        pending=sum(r["status"] == "pending" for r in outcomes),
        elapsed_seconds=time.monotonic() - start,
        timing_scope="contended local CPU, not throughput benchmark",
    )
    write(out / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
