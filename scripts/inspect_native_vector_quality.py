"""Retain one fixed native-vector saved/online quality episode without training."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from r0.modules import generation as g


def inspect(config: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    files = (
        "src/r0/modules/priors/lib/native_vector_frozen_custody.py",
        "src/r0/modules/priors/lib/native_vector_sampling.py",
        "src/r0/modules/generation/lib/quality_sources.py",
        "scripts/inspect_native_vector_quality.py",
    )
    hashes = {f: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files}
    request = g.request_from_dict(json.loads(config.read_text()))
    (output / "selected.json").write_text(json.dumps([request.start]) + "\n")
    result = g.run_generation(request, output / "saved")
    if result.failed or result.completed != 1:
        raise ValueError("native control failed; retained output is not acceptance")
    archive = next(output.rglob("*.zip"))
    task = next(g.load_group(archive))
    with g.OnlineDatasetStream(request, workers=1) as stream:
        item = next(stream)
        if (
            task.recipe_json != item.task.recipe_json
            or not torch.equal(task.inputs, item.task.inputs)
            or not torch.equal(task.targets, item.task.targets)
        ):
            raise ValueError("native saved/online mismatch")
        state = g.OnlineStreamState.from_dict(stream.state_dict())
    with g.OnlineDatasetStream(request, workers=1, state=state) as stream:
        replayed = next(stream)
        if replayed.task.recipe_json != task.recipe_json:
            raise ValueError("native vector cursor replay mismatch")
        stream.acknowledge(replayed.task_id, used_for_training=False)
        if stream.state_dict()["trained"] != 0:
            raise ValueError("native inspection must not train")
    if g.run_generation(request, output / "saved").attempted:
        raise ValueError("native resume repeated generation")
    receipt = json.loads(task.recipe_json)["quality_retry"]
    summary = {
        "version": "native-vector-quality-observation-v1",
        "source_hashes": hashes,
        "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
        "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "shape": list(task.inputs.shape),
        "classes": task.classes,
        "target_counts": torch.bincount(task.targets).tolist(),
        "accepted": receipt["accepted"],
        "exhausted": receipt["exhausted"],
        "attempts": [
            {
                "reason": a["reason"],
                "raw_draws": len(a["source"]["recipe"]["raw"]),
                "seed": a["source"]["seed"],
            }
            for a in receipt["attempts"]
        ],
        "saved_online_equal": True,
        "resume_attempts": 0,
        "unacknowledged_cursor_replay_equal": True,
        "trained": 0,
        "scientific_benefit": "NOT_MEASURED",
    }
    (output / "receipt.json").write_text(json.dumps(summary, sort_keys=True, indent=2) + "\n")
    print(
        f"native vector: accepted={receipt['accepted']} exhausted={receipt['exhausted']}; "
        "saved/online/resume PASS",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/generation/quality-native-vector-cpu.json")
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inspect(args.config, args.output)
