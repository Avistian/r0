"""Independent finite support-map and ordinal composition witness."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from statistics import NormalDist

import numpy as np
import torch

from r0.modules import generation as g
from r0.modules import priors as p


def sequence(mode):
    exp = p.MeasurementObservationStage((p.MeasurementStage("exp", (0,), ()),))
    if mode == "skew-normal":
        stages = (exp, p.QuantileObservationStage((p.QuantileColumnSpec(0, "quantile-normal"),)))
    else:
        if mode == "quantile-ordinal":
            transform = p.QuantileObservationStage((p.QuantileColumnSpec(0, "quantile-uniform"),))
            cuts = (0.25, 0.5, 0.75)
        else:
            transform = p.MomentObservationStage((p.SupportMomentSpec(0, clip_sigma=2.0),))
            cuts = (-1.0, 0.0, 1.0)
        stages = (
            exp,
            transform,
            p.EncodingObservationStage(
                (
                    p.ColumnEncoding(
                        0, "ordinal", cuts, ("low", "mid-low", "mid-high", "high"), "upper"
                    ),
                )
            ),
        )
    return p.ObservationSequence(
        (
            *stages,
            p.MaskObservationStage(
                p.MissingnessPlan("mcar", (0,), probability=0.0),
            ),
        )
    )


def oracle(raw, context, mode):
    values = np.exp(raw[:, 0])
    sample = values[context]
    if mode == "uniform-ordinal":
        scale = max(float(sample.std(ddof=0)), 1e-8)
        mapped = np.clip((values - sample.mean()) / scale, -2.0, 2.0)
        return np.searchsorted((-1.0, 0.0, 1.0), mapped, side="right")
    knots, counts = np.unique(sample, return_counts=True)
    probabilities = (np.cumsum(counts) - counts / 2) / len(sample)
    uniform = np.interp(values, knots, probabilities, left=0.0, right=1.0)
    if mode == "quantile-ordinal":
        return np.searchsorted((0.25, 0.5, 0.75), uniform, side="right")
    tail = 0.5 / (len(sample) + 1)
    return np.asarray([NormalDist().inv_cdf(float(v)) for v in np.clip(uniform, tail, 1 - tail)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    recipe = p.LinearRecipe(
        rows=32, context_rows=16, features=2, signal_features=2, active_features=2
    )
    cases = []
    for mode in ("skew-normal", "uniform-ordinal", "quantile-ordinal"):
        plan = sequence(mode)
        request = g.RunRequest(
            recipe,
            seed=30,
            count=2,
            group_size=2,
            max_seconds=120,
            max_bytes=16_000_000,
            observation=g.OrderedObservationRequest.from_sequence(plan, seed=42),
        )
        assert g.request_from_dict(asdict(request)) == request
        (args.out / f"{mode}.json").write_text(json.dumps(asdict(request), indent=2) + "\n")
        root = args.out / mode
        result = g.run_generation(request, root)
        assert result.completed == 2
        assert result.failed == 0
        saved = list(g.load_group(next(root.rglob("data-*.zip"))))
        with g.OnlineDatasetStream(request) as stream:
            for task in saved:
                item = next(stream)
                torch.testing.assert_close(task.inputs, item.task.inputs, rtol=0, atol=0)
                torch.testing.assert_close(task.targets, item.task.targets, rtol=0, atol=0)
                assert task.recipe_json == item.task.recipe_json
                base = p.restore_observation_source(task)
                expected = oracle(base.inputs.numpy(), base.context_indices.numpy(), mode)
                np.testing.assert_allclose(task.inputs[:, 0].numpy(), expected, rtol=0, atol=2e-14)
                torch.testing.assert_close(task.targets, base.targets, rtol=0, atol=0)
                # Query-only changes must not change any retained support fit.
                altered = base.inputs.clone()
                altered[base.query_indices, 0] = 4.0
                changed = p.observe_sequence(replace(base, inputs=altered), plan, seed=42)
                assert task.observation_truth is not None
                assert changed.observation_truth is not None
                old_record = json.loads(task.observation_truth.record_json)
                new_record = json.loads(changed.observation_truth.record_json)
                assert old_record["stages"][1]["fit"] == new_record["stages"][1]["fit"]
                p.validate_observation_sequence(task)
                cases.append(
                    {
                        "mode": mode,
                        "task_id": item.task_id,
                        "max_absolute_error": float(
                            np.max(np.abs(task.inputs[:, 0].numpy() - expected))
                        ),
                        "query_independent_fit": "PASS",
                        "saved_online": "PASS",
                        "unchanged_targets": "PASS",
                    }
                )
                stream.acknowledge(item.task_id, used_for_training=False)
        assert g.run_generation(request, root).attempted == 0
    report = {
        "cases": cases,
        "source_algorithm_equivalence": "NOT_VERIFIED",
        "fit_scope": "context-only",
        "training": "NOT_RUN",
        "scope": "authored support normal-map and equal-width/quantile ordinal compositions",
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Six support-map/ordinal tasks passed independent oracles, fit isolation and delivery")


if __name__ == "__main__":
    main()
