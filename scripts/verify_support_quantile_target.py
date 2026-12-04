"""Scalar interpolation oracle plus generated archive/online target-custody witness."""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import torch

from r0.modules import generation as g
from r0.modules import priors as p


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=False)
    plan = p.SupportQuantileTargetPlan("continuous", "authored-linear-score")
    controls = p.LinearRecipe(
        rows=32, context_rows=16, features=2, signal_features=2, active_features=2
    )
    observation = g.OrderedObservationRequest.from_sequence(
        p.ObservationSequence((p.TargetTransformObservationStage(plan),))
    )
    request = g.RunRequest(
        controls,
        seed=31,
        count=1,
        group_size=1,
        max_seconds=60,
        max_bytes=8_000_000,
        observation=observation,
    )
    (out / "request.json").write_text(json.dumps(asdict(request), indent=2) + "\n")
    run = g.run_generation(request, out / "run")
    assert run.completed == 1
    task = next(g.load_group(next((out / "run").rglob("data-*.zip"))))
    original = p.restore_observation_source(task)
    calibration = sorted(float(original.targets[i]) for i in original.context_indices)
    assert len(set(calibration)) == len(calibration)
    # Independent linear interpolation through ordered midrank knots; explicit tails.
    oracle = []
    for value in map(float, original.targets):
        if value < calibration[0]:
            mapped = 0.0
        elif value > calibration[-1]:
            mapped = 1.0
        elif value == calibration[-1]:
            mapped = (len(calibration) - 0.5) / len(calibration)
        else:
            index = next(
                i
                for i in range(len(calibration) - 1)
                if calibration[i] <= value < calibration[i + 1]
            )
            fraction = (value - calibration[index]) / (calibration[index + 1] - calibration[index])
            mapped = (index + 0.5 + fraction) / len(calibration)
        oracle.append(mapped)
    error = max(abs(float(a) - b) for a, b in zip(task.targets, oracle, strict=True))
    assert error < 1e-14
    with g.OnlineDatasetStream(request) as stream:
        item = next(stream)
        assert torch.equal(item.task.targets, task.targets)
        stream.acknowledge(item.task_id, used_for_training=False)
    refused = []
    for domain in ("discrete", "unknown"):
        try:
            p.apply_support_quantile_target(
                p.SupportQuantileTargetPlan(domain, "authored-domain"),
                original.targets,
                original.context_indices,
                task_type="regression",
            )
        except ValueError as exc:
            refused.append(dict(domain=domain, reason=str(exc)))
    assert len(refused) == 2
    summary = dict(
        requested=1,
        completed=run.completed,
        oracle_max_error=error,
        saved_online_equal=True,
        original_targets_retained=True,
        refused_domains=refused,
        trained=0,
        production_sha256=hashlib.sha256(
            Path("src/r0/modules/priors/lib/support_quantile_target.py").read_bytes()
        ).hexdigest(),
        driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
