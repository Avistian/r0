"""Finite law moments and archive/online witness for global geometry proposals."""

import argparse
import csv
import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path
from statistics import mean

import torch

from r0.modules import generation as g
from r0.modules import priors as p


def parameter(family: str, values: tuple[float, ...], conversion: str) -> g.GeometryParameter:
    return g.GeometryParameter((g.GeometryScalarLaw(family, values, conversion),), (1,))


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=False)
    specifications = (
        ("normal", (96.0, 8.0), 96.0, 64.0),
        ("uniform", (64.0, 128.0), 96.0, 64.0**2 / 12),
        ("beta", (2.0, 3.0, 64.0, 128.0), 64.0 + 64.0 * 2 / 5, 64.0**2 * 2 * 3 / (5**2 * 6)),
    )
    plans = tuple(
        g.DatasetGeometryPlan(
            parameter(family, values, "floor"),
            parameter("uniform", (2.0, 9.0), "floor"),
            parameter("beta", (2.0, 3.0, 0.5, 0.9), "identity"),
            16,
            8,
            "all-features-active",
        )
        for family, values, _, _ in specifications
    )
    (out / "manifest.json").write_text(
        json.dumps(dict(seed=71, ids=list(range(64)), plans=[asdict(p) for p in plans]), indent=2)
        + "\n"
    )
    moments = []
    records = []
    lifecycle_matches = 0
    for controls, (family, _, analytic_mean, variance) in zip(plans, specifications, strict=True):
        raw = []
        for task_id in range(64):
            sample = g.sample_dataset_geometry(p.LinearRecipe(), controls, seed=71, task_id=task_id)
            raw.append(sample.draws[0].raw)
            records.append(
                dict(
                    family=family,
                    task_id=task_id,
                    status=sample.status,
                    row_raw=sample.draws[0].raw,
                    rows=sample.draws[0].value,
                    width=sample.draws[1].value,
                    fraction=sample.draws[2].value,
                )
            )
            assert sample.status == "ready"
        stderr = math.sqrt(variance / len(raw))
        observed = mean(raw)
        assert abs(observed - analytic_mean) <= 6 * stderr
        moments.append(
            dict(
                family=family,
                draws=len(raw),
                observed_mean=observed,
                analytic_mean=analytic_mean,
                mean_standard_error=stderr,
                deviation_in_standard_errors=(observed - analytic_mean) / stderr,
            )
        )
        for kind, classes in (("regression", 0), ("binary", 2), ("multiclass", 3)):
            task = p.LinearRecipe(task_type=kind, classes=classes)
            sample = g.sample_dataset_geometry(task, controls, seed=71, task_id=4)
            folder = out / f"{family}-{kind}"
            folder.mkdir()
            (folder / "geometry.json").write_text(json.dumps(asdict(sample), indent=2) + "\n")
            template = g.RunRequest(
                task,
                seed=0,
                count=1,
                max_seconds=30,
                max_bytes=8 * 1024**2,
                sampling=g.RecipeSampling("polynomial"),
            )
            request = g.dataset_geometry_request(template, sample)
            assert g.run_generation(request, folder / "run").completed == 1
            stored = next(g.load_group(next(folder.rglob("data-*.zip"))))
            with g.OnlineDatasetStream(request) as stream:
                item = next(stream)
                assert torch.equal(item.task.inputs, stored.inputs)
                assert torch.equal(item.task.targets, stored.targets)
                stream.acknowledge(item.task_id, used_for_training=False)
            lifecycle_matches += 1
    with (out / "draws.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    refused_plan = g.DatasetGeometryPlan(
        parameter("normal", (-100.0, 0.001), "floor"),
        plans[0].features,
        plans[0].context_fraction,
        16,
        8,
        "all-features-active",
    )
    refused = g.sample_dataset_geometry(p.LinearRecipe(), refused_plan, seed=3, task_id=2)
    assert refused.status == "refused"
    (out / "refused.json").write_text(json.dumps(asdict(refused), indent=2) + "\n")
    summary = dict(
        requested_law_draws=len(records),
        ready=len(records),
        retained_refused=1,
        moments=moments,
        lifecycle_matches=lifecycle_matches,
        trained=0,
        production_sha256=hashlib.sha256(
            Path("src/r0/modules/generation/lib/dataset_geometry.py").read_bytes()
        ).hexdigest(),
        driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
