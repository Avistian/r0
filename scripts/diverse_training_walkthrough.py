"""Bounded CPU generation/replay/probe example; performs no model training."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from r0.modules import generation as g
from r0.modules import priors as p


def build_request() -> g.RunRequest:
    components = []
    for key, weight, family, width, kind, classes, noise, separation in (
        ("polynomial-low-noise", 3, "polynomial", 4, "regression", 0, 0.1, 1.0),
        ("polynomial-noisy", 2, "polynomial", 8, "regression", 0, 2.0, 1.0),
        ("periodic-binary", 2, "periodic", 4, "binary", 2, 0.0, 2.0),
        ("polynomial-multiclass", 2, "polynomial", 8, "multiclass", 3, 0.0, 1.0),
    ):
        recipe = p.LinearRecipe(
            rows=128,
            context_rows=96,
            features=width,
            signal_features=width,
            active_features=width,
            task_type=kind,
            classes=classes,
            noise_ratio=noise,
            separation=separation,
        )
        template = g.RunRequest(
            recipe,
            seed=7,
            count=1,
            max_seconds=30,
            max_bytes=8 * 1024**2,
            sampling=g.RecipeSampling(family),
        )
        components.append((key, weight, template))
    components.append(
        (
            "direct-forest",
            1,
            g.RunRequest(
                p.DirectForestRecipe(rows=128, context_rows=96),
                seed=7,
                count=1,
                max_seconds=30,
                max_bytes=8 * 1024**2,
            ),
        )
    )
    return g.categorical_source_request(
        tuple(components),
        seed=41,
        selector_seed=13,
        count=12,
        group_size=4,
        max_seconds=120,
        max_bytes=32 * 1024**2,
        require_fresh=True,
    )


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=False)
    request = build_request()
    (out / "request.json").write_text(json.dumps(asdict(request), indent=2) + "\n")
    first = g.run_generation(request, out / "saved")
    resumed = g.run_generation(request, out / "saved")
    assert first.completed == request.count
    assert first.failed == first.pending == 0
    assert resumed.attempted == 0
    assert resumed.completed == request.count
    saved = {}
    for archive in sorted((out / "saved").rglob("data-*.zip")):
        for task in g.load_group(archive):
            assert task.source_task_id not in saved
            saved[task.source_task_id] = task
    assert len(saved) == request.count
    protocol = g.LearningCurveProtocol(
        train_sizes=(16, 32),
        validation_rows=16,
        repeats=2,
        max_rows=128,
        forest_trees=8,
        forest_depth=4,
    )
    # First item is intentionally unacknowledged, simulating interruption.
    with g.OnlineDatasetStream(request, workers=1) as stream:
        first_item = next(stream)
        state = stream.state_dict()
    replayed = []
    with g.OnlineDatasetStream(
        request, workers=2, state=g.OnlineStreamState.from_dict(state)
    ) as stream:
        for item in stream:
            if not replayed:
                assert item.task_id == first_item.task_id
                online_curve = g.probe_learning_curve(item.task, protocol)
                saved_curve = g.probe_learning_curve(saved[item.task.source_task_id], protocol)
                assert online_curve == saved_curve
                (out / "curve.json").write_text(json.dumps(saved_curve, indent=2) + "\n")
            stored = saved[item.task.source_task_id]
            assert item.task.source_task_id == stored.source_task_id
            for name in ("inputs", "targets", "context_indices", "query_indices"):
                assert torch.equal(getattr(item.task, name), getattr(stored, name))
            replayed.append(item.task_id)
            # This example inspects datasets; it makes no optimizer update.
            stream.acknowledge(item.task_id, used_for_training=False)
        final_state = stream.state_dict()
    assert len(replayed) == request.count
    assert final_state["trained"] == 0
    (out / "stream-state.json").write_text(json.dumps(final_state, indent=2) + "\n")
    summary = dict(
        first=asdict(first),
        resumed=asdict(resumed),
        offline_online_matches=len(replayed),
        unacknowledged_replayed=True,
        saved_online_curve_equal=True,
        trained=0,
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
