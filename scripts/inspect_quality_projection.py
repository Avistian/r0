"""Retain one fixed v3 projection run, its original truth, archive and online identity."""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import torch

from r0.modules import generation as g


def inspect(config: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    source_paths = (
        "src/r0/modules/priors/lib/column_projection.py",
        "src/r0/modules/priors/lib/observation_sequence_evaluation.py",
        "src/r0/modules/priors/lib/observation_sequence_output.py",
        "src/r0/modules/generation/lib/quality_retry.py",
        "scripts/inspect_quality_projection.py",
    )
    hashes = {name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in source_paths}
    request = g.request_from_dict(json.loads(config.read_text()))
    (output / "request.json").write_text(
        json.dumps(asdict(request), sort_keys=True, indent=2) + "\n"
    )
    (output / "selected.json").write_text(json.dumps([request.start]) + "\n")
    result = g.run_generation(request, output / "saved")
    if result.completed != 1 or result.failed != 0:
        raise ValueError("projection run failed; retained output is not acceptance")
    archive = next(output.rglob("*.zip"))
    task = next(g.load_group(archive))
    assert task.observation_truth is not None
    truth = task.observation_truth
    assert truth.source_targets is not None
    if task.inputs.shape != (32, 1) or truth.raw_inputs.shape != (32, 2):
        raise ValueError("projection geometry differs")
    if not torch.equal(task.targets, 1 - truth.source_targets) or task.probabilities is not None:
        raise ValueError("relabel-before-projection or posterior clearing differs")
    with g.OnlineDatasetStream(request, workers=1) as stream:
        item = next(stream)
        if item.task.recipe_json != task.recipe_json or not torch.equal(
            item.task.inputs, task.inputs
        ):
            raise ValueError("online projection differs")
        stream.acknowledge(item.task_id, used_for_training=False)
        if stream.state_dict()["trained"] != 0:
            raise ValueError("projection inspection must not train")
    if g.run_generation(request, output / "saved").attempted != 0:
        raise ValueError("projection resume repeated generation")
    receipt = {
        "version": "quality-projection-observation-v1",
        "source_hashes": hashes,
        "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
        "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "original_shape": list(truth.raw_inputs.shape),
        "visible_shape": list(task.inputs.shape),
        "projection": json.loads(truth.record_json)["stages"][-1]["fit"],
        "quality": json.loads(task.recipe_json)["quality_retry"]["accepted"],
        "target_counts": torch.bincount(task.targets).tolist(),
        "targets_equal_original_flip": True,
        "exposed_probabilities": None,
        "saved_online_equal": True,
        "resume_attempts": 0,
        "trained": 0,
        "scientific_benefit": "NOT_MEASURED",
    }
    (output / "receipt.json").write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
    print("32x2 original → 32x1 projected; targets preserved; saved/online/resume PASS", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/generation/quality-projected-converted-cpu.json"),
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inspect(args.config, args.output)
