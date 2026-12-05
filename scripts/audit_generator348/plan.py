"""Freeze diagnostic schedules and working-tree identity before sampling."""

import hashlib
import json
import platform
import subprocess
import sys
import tarfile
from dataclasses import asdict
from pathlib import Path

from r0.modules import generation as g
from r0.modules import priors as p


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=False)
    catalog = g.dataset_family_components()
    jobs = []

    def add(
        family, kinds, rows=16, features=3, seed=173, observation=False, repeat=False, refuse=False
    ):
        mechanism = json.loads(json.dumps(catalog[family]["mechanism"]))
        if observation:
            mechanism["observation"] = asdict(
                g.ObservationRequest(p.MissingnessPlan("mcar", (0,), probability=0.2))
            )
        tasks = []
        for index, kind in enumerate(kinds):
            task = p.LinearRecipe(
                task_type=kind, classes={"regression": 0, "binary": 2, "multiclass": 3}[kind]
            )
            request = g.dataset_family_request(
                task=task,
                shape=p.TabICLShapeOptions(
                    min_features=features,
                    max_features=features,
                    max_seq_len=rows,
                    min_train_size=0.5,
                    max_train_size=0.5,
                ),
                mechanism=mechanism,
                seed=seed,
                count=1,
                start=index,
                max_seconds=15,
                max_bytes=8 * 1024**2,
                causal_limits=p.CausalLimits(working_bytes=1) if refuse else None,
            )
            tasks.append(
                dict(
                    task_id=index,
                    request=asdict(request),
                    rows=rows,
                    features=features,
                    task_type=kind,
                    inspect=(
                        family in ("analytic/linear", "network/dense", "tree/soft") and index == 0
                    ),
                    replay=repeat and index == 0,
                )
            )
        jobs.append(
            dict(
                id=f"{len(jobs):03d}",
                family=family,
                observation=observation,
                expected_refusal=refuse,
                tasks=tasks,
            )
        )

    # Full starting-control census; same seed panel and task types, no source bounds changed.
    for family in catalog:
        add(family, ["regression", "binary", "multiclass"])
    # Repeated addresses with different task IDs: warm timings and within-family diversity.
    selected = [
        "analytic/linear",
        "analytic/quadratic",
        "analytic/rff",
        "causal/forward",
        "graph/lin",
        "network/dense",
        "tree/soft",
        "tree/ensemble",
        "fitted-tree/dt",
        "tree/direct-forest",
    ]
    for family in selected:
        add(family, ["regression"] * 3, rows=64, features=8, seed=271, repeat=True)
    for family in ["analytic/linear", "network/dense", "tree/soft"]:
        add(family, ["regression", "binary", "multiclass"], rows=256, features=32, seed=389)
    for family in ["analytic/linear", "network/dense", "tree/soft"]:
        add(family, ["regression", "multiclass"], rows=64, features=8, seed=419, observation=True)
    add("graph/lin", ["regression", "regression"], seed=173, refuse=True)
    manifest = dict(
        version="issue348-audit-v1",
        platform=platform.platform(),
        head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        limits={
            "whole_run_seconds": 900,
            "job_wall_seconds": 30,
            "address_space_bytes": 6 * 1024**3,
            "output_admission_bytes": 512 * 1024**2,
            "workers": 1,
            "numeric_threads": 1,
        },
        jobs=jobs,
        mixtures={"reference": ["analytic/linear"], "broad": list(catalog), "targeted": selected},
        policy=(
            "Equal quotas within census; explicit diagnostic schedules, not paper "
            "prior weights; no quality filter/retry. All outcomes retained. No "
            "training consumption."
        ),
        law_probe={
            "family": "linear-v1 weights",
            "samples": 128,
            "features": 4,
            "checks": (
                "unit L2 weights and exact scalar prediction; "
                "Gaussian-normalized exchangeable squared-weight means"
            ),
            "preregistered_diagnostic_tolerance": 0.1,
            "claim": "diagnostic support/moment check, not distribution equivalence",
        },
        adaptation=(
            "Only task type and fixed shape envelope vary. Explicit MCAR wrapper "
            "and 1-byte causal refusal witness separately labeled."
        ),
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (out / "catalog.json").write_text(json.dumps(catalog, indent=2) + "\n")
    paths = sorted(
        {
            *Path("src").rglob("*.py"),
            *Path("src").rglob("*.js"),
            *Path("src").rglob("*.html"),
            *Path("scripts/audit_generator348").glob("*.py"),
            Path("pyproject.toml"),
            Path("uv.lock"),
        }
    )
    hashes = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    (out / "source-hashes.json").write_text(json.dumps(hashes, indent=2) + "\n")
    (out / "working-tree.diff").write_bytes(subprocess.check_output(["git", "diff", "--binary"]))
    (out / "git-status.txt").write_bytes(subprocess.check_output(["git", "status", "--short"]))
    with tarfile.open(out / "source-snapshot.tar.gz", "w:gz") as archive:
        for path in paths:
            archive.add(path, arcname=str(path))
    for job in jobs:
        folder = out / "jobs" / job["id"]
        folder.mkdir(parents=True)
        (folder / "job.json").write_text(json.dumps(job, indent=2))
    print(
        json.dumps(
            {
                "jobs": len(jobs),
                "requested": sum(len(j["tasks"]) for j in jobs),
                "manifest_sha256": hashlib.sha256((out / "manifest.json").read_bytes()).hexdigest(),
            }
        )
    )


if __name__ == "__main__":
    main()
