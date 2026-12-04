"""Retain real shared-curve inputs and independently reconstruct mixture arithmetic."""

import argparse
import hashlib
import inspect
import json
import math
import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.episodes import TaskType


def write(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=False)
    specifications: tuple[tuple[TaskType, int, float, float, int, int], ...] = (
        ("regression", 0, 0.0, 1.0, 128, 96),
        ("regression", 0, 0.5, 1.0, 128, 96),
        ("regression", 0, 5.0, 1.0, 128, 96),
        ("binary", 2, 0.0, 0.0, 128, 96),
        ("binary", 2, 0.0, 4.0, 128, 96),
        ("multiclass", 3, 0.0, 1.0, 128, 96),
        ("regression", 0, 0.0, 1.0, 16, 8),
    )
    recipes = tuple(
        p.LinearRecipe(
            task_type=kind,
            classes=classes,
            noise_ratio=noise,
            separation=separation,
            rows=rows,
            context_rows=context,
            features=4,
            signal_features=4,
            active_features=4,
        )
        for kind, classes, noise, separation, rows, context in specifications
    )
    protocol = g.LearningCurveProtocol(
        train_sizes=(16, 32),
        validation_rows=16,
        repeats=2,
        max_rows=128,
        forest_trees=8,
        forest_depth=4,
    )
    plan = g.SolvabilitySelectionPlan(
        protocol, "forest", 32, (0.1, 0.5), (-0.2, 0.0, 0.2), (0.2, 0.3, 0.4), 12
    )
    identities = tuple(f"candidate-{i}" for i in range(len(recipes)))
    write(
        out / "manifest.json",
        [
            dict(id=i, identity=name, seed=29, recipe=asdict(recipe))
            for i, (name, recipe) in enumerate(zip(identities, recipes, strict=True))
        ],
    )
    write(out / "plan.json", asdict(plan))
    reports: list[dict[str, Any]] = []
    for i, recipe in enumerate(recipes):
        task = p.generate_task(recipe, seed=29, task_id=i)
        g.save_group(out / f"candidate-{i}.zip", [(i, task)], max_bytes=4 * 1024**2)
        loaded = next(g.load_group(out / f"candidate-{i}.zip"))
        assert torch.equal(task.inputs, loaded.inputs)
        assert torch.equal(task.targets, loaded.targets)
        report = g.probe_learning_curve(loaded, protocol)
        reports.append(report)
        write(out / f"curve-{i}.json", report)
    receipt = g.select_solvability_reports(tuple(reports), identities, plan, seed=19)
    write(out / "receipt.json", asdict(receipt))
    assert (
        g.solvability_selection_from_dict(
            json.loads((out / "receipt.json").read_text()), tuple(reports), identities
        )
        == receipt
    )
    # Separate scalar softmax and literal ratio calculation from retained fold losses.
    maximum = max(receipt.logits)
    unnormalized = [math.exp(v - maximum) for v in receipt.logits]
    probabilities = tuple(v / math.fsum(unnormalized) for v in unnormalized)
    logits = np.random.default_rng(np.random.SeedSequence([19, 0x534F4C])).normal(
        plan.logit_means, plan.logit_scales
    )
    weights_match = tuple(map(float, logits)) == receipt.logits and all(
        math.isclose(a, b, abs_tol=1e-14)
        for a, b in zip(probabilities, receipt.probabilities, strict=True)
    )
    scores: list[bool] = []
    for item in receipt.probes:
        if item.status == "available":
            assert item.skill is not None
            baseline = sum(v for fold in item.folds for v in fold.constant_losses)
            model = sum(v for fold in item.folds for v in fold.model_losses)
            scores.append(math.isclose(1 - model / baseline, item.skill, abs_tol=1e-14))
    with g.OnlineDatasetStream(
        g.RunRequest(recipes[0], seed=29, start=0, count=1, max_seconds=30, max_bytes=4 * 1024**2),
        workers=1,
    ) as stream:
        item = next(stream)
        online_matches = g.probe_learning_curve(item.task, protocol) == reports[0]
        stream.acknowledge(item.task_id, used_for_training=False)
    summary = dict(
        requested_candidates=len(reports),
        available=sum(p.status == "available" for p in receipt.probes),
        unavailable=sum(p.status == "unavailable" for p in receipt.probes),
        requested_draws=len(receipt.draws),
        selected=len(receipt.selected_indices),
        unfilled=sum(d.status == "unfilled-category" for d in receipt.draws),
        categories=[p.category for p in receipt.probes],
        reasons=[p.reason for p in receipt.probes],
        weights_oracle=weights_match,
        skill_oracle=all(scores),
        saved_online_curve_equal=online_matches,
        source_equivalence="UNKNOWN_THRESHOLDS_AND_GAUSSIAN_LAWS_R0_ADAPTATION",
        source="https://arxiv.org/html/2509.03505v1#S4.SS2",
        driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        source_baseline=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        report_parser_sha256=hashlib.sha256(
            Path(inspect.getfile(g.select_solvability_reports))
            .with_name("solvability_probe_reports.py")
            .read_bytes()
        ).hexdigest(),
        implementation_sha256={
            Path(inspect.getfile(obj)).name: hashlib.sha256(
                Path(inspect.getfile(obj)).read_bytes()
            ).hexdigest()
            for obj in (
                g.SolvabilitySelectionPlan,
                g.select_solvability_reports,
                g.probe_learning_curve,
            )
        },
    )
    write(out / "summary.json", summary)
    write(
        out / "hashes.json",
        {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in out.iterdir()},
    )
    print(json.dumps(summary))
    if not (weights_match and all(scores) and online_matches):
        raise SystemExit("solvability evidence differs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
