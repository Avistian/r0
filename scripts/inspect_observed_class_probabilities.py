"""Retain literal class-law evidence through public observation and archive inspection."""

import argparse
import json
import math
import tempfile
from pathlib import Path

import numpy as np

from r0.modules import generation as g
from r0.modules import priors as p


def native_recipe(*, amplified: bool = False) -> p.NativeCausalRecipe:
    return p.NativeCausalRecipe(
        p.LinearRecipe(
            rows=16,
            context_rows=8,
            features=1,
            signal_features=1,
            active_features=1,
            task_type="binary",
            classes=2,
        ),
        (
            p.NativeCausalNode(
                p.FunctionalCausalNode(
                    (),
                    p.FrozenLinearFunction(((1e-16 if amplified else 1.0,),)),
                    p.JointRootBase("gaussian", 1),
                )
            ),
            p.NativeCausalNode(
                p.FunctionalCausalNode(
                    (0,), p.FrozenLinearFunction(((0.0,), (1e16 if amplified else 2.0,)))
                ),
                p.FrequencyVariableDomain(
                    "binary", ("no", "yes"), "softmax", temperature=2.0, frequencies=(0.25, 0.75)
                ),
            ),
        ),
        ((0, 0),),
        (1, 0),
    )


def inspect_case(kind: str, root: Path) -> dict[str, object]:
    recipe = (
        native_recipe(amplified=kind == "amplified")
        if kind in ("native", "amplified")
        else p.LinearRecipe(
            rows=16,
            context_rows=8,
            features=2,
            signal_features=1,
            active_features=1,
            task_type="binary",
            classes=2,
        )
    )
    source = p.generate_task(recipe, seed=3, task_id=7)
    if kind not in ("native", "amplified"):
        assert json.loads(source.mechanism_json)["weights"] == [[-1.0]]
    scale, shift = (-2.0, 3.0) if kind not in ("collapsed", "amplified") else (1e-300, 1.0)
    task = p.observe_sequence(
        source,
        p.ObservationSequence(
            (
                p.MeasurementObservationStage(
                    (p.MeasurementStage("affine", (0,), (("scale", scale), ("shift", shift))),)
                ),
                p.ColumnProjectionObservationStage(p.ColumnProjectionPlan((0,))),
            )
        ),
        seed=4,
    )
    rows = source.query_indices[:4].tolist()
    report = p.explain_generation(task, rows)["observed_class_probabilities"]
    expected: list[list[float]] = []
    error: float | None = None
    if kind in ("collapsed", "amplified"):
        assert report["status"] == "UNAVAILABLE"
        assert report["reason"] == (
            "affine-logit-error-bound" if kind == "amplified" else "affine-roundtrip-loss"
        )
    else:
        for row in rows:
            x = (float(task.inputs[row, 0]) - shift) / scale
            positive = (
                (3 * math.exp(x) / (1 + 3 * math.exp(x)))
                if kind == "native"
                else (1 / (1 + math.exp(x)))
            )
            expected.append([1 - positive, positive])
        assert report["status"] == "EXACT_FROZEN_MECHANISM"
        error = float(np.max(np.abs(np.asarray(report["probabilities"]) - expected)))
        assert error < 1e-14
    path = root / f"{kind}.zip"
    g.save_group(path, [(7, task)], max_bytes=1_000_000)
    loaded = next(g.load_group(path))
    assert p.explain_generation(loaded, rows)["observed_class_probabilities"] == report
    assert loaded.recipe_json == task.recipe_json
    assert loaded.probabilities is None
    return {
        "case": kind,
        "source_task_id": source.source_task_id,
        "observed_task_id": task.source_task_id,
        "rows": rows,
        "observed_values": task.inputs[rows].tolist(),
        "inspection": report,
        "literal_expected": expected or None,
        "maximum_absolute_error": error,
        "archive_report_exact": True,
        "archived_probabilities": None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="r0-observed-class-laws-") as temporary:
        cases = [
            inspect_case(kind, Path(temporary))
            for kind in ("linear", "native", "collapsed", "amplified")
        ]
    result = {
        "version": "observed-class-law-witness-v1",
        "cases": cases,
        "scope": "frozen mechanism conditional law; not Bayesian parameter inference",
        "quality_v3": "UNAVAILABLE: existing public inspection custody refusal retained",
        "trained": 0,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(f"PASS: {len(cases)} retained cases; exact archive inspection; zero training")


if __name__ == "__main__":
    main()
