"""Reproduce the six fixed source-quality controls through saved and online APIs."""

import argparse
import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import torch

from r0.modules import generation as g


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def requests(root: Path):
    for key, name, changes in (
        ("kumo-stage1", "kumo-quality-cpu", {}),
        ("kumo-stage2", "kumo-quality-cpu", {"stage": 2}),
        ("kumo-stage3", "kumo-quality-cpu", {"stage": 3}),
        ("a1-noise", "a1-quality-cpu", {}),
        ("op-active", "op-quality-cpu", {}),
        ("op-rejected", "op-quality-cpu", {"minimum_active_features": 2}),
    ):
        request = g.request_from_dict(json.loads((root / (name + ".json")).read_text()))
        assert request.construction is not None
        controls = json.loads(request.construction.controls_json)
        controls["policy"].update(changes)
        yield (
            key,
            replace(
                request,
                construction=g.GraphConstruction(canonical(controls), request.construction.seed),
            ),
        )


def inspect(root: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=False)
    selected = list(requests(root))
    (out / "selected.json").write_text(json.dumps([key for key, _ in selected]) + "\n")
    rows: list[dict[str, Any]] = []
    for key, request in selected:
        config = out / (key + ".json")
        config.write_text(json.dumps(asdict(request), sort_keys=True, indent=2) + "\n")
        folder = out / key
        result = g.run_generation(request, folder)
        if result.completed != 1 or result.failed != 0:
            raise RuntimeError(f"{key}: generation failed; inspect retained run")
        archive = next(folder.rglob("*.zip"))
        task = next(g.load_group(archive))
        with g.OnlineDatasetStream(request, workers=1) as stream:
            item = next(stream)
            if task.recipe_json != item.task.recipe_json or not all(
                torch.equal(getattr(task, name), getattr(item.task, name))
                for name in ("inputs", "targets", "scores", "context_indices", "query_indices")
            ):
                raise ValueError(f"{key}: saved/online mismatch")
            stream.acknowledge(item.task_id, used_for_training=False)
            if stream.state_dict()["trained"] != 0:
                raise ValueError("inspection must not train")
        if g.run_generation(request, folder).attempted != 0:
            raise ValueError(f"{key}: resume repeated generation")
        receipt = json.loads(task.recipe_json)["quality_retry"]
        attempts: list[dict[str, Any]] = []
        for index, attempt in enumerate(receipt["attempts"]):
            stats = None if attempt["filter"] is None else attempt["filter"]["statistics"]
            attempts.append(
                {
                    "index": index,
                    "seed": attempt["source"]["seed"],
                    "coin": attempt["coin"],
                    "reason": attempt["reason"],
                    "columns": attempt["columns"],
                    "baseline_mse": None if stats is None else stats["baseline_mse"],
                    "forest_mse": None if stats is None else stats["forest_mse"],
                    "pvalue": None if stats is None else stats["pvalue"],
                }
            )
        rows.append(
            {
                "key": key,
                "accepted": receipt["accepted"],
                "exhausted": receipt["exhausted"],
                "attempts": attempts,
                "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
                "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
                "saved_online_equal": True,
                "trained": 0,
                "resume_attempts": 0,
            }
        )
        (out / "receipt.json").write_text(
            json.dumps(
                {"version": "source-quality-observations-v1", "rows": rows},
                sort_keys=True,
                indent=2,
            )
            + "\n"
        )
        print(f"{key}: accepted={receipt['accepted']} attempts={len(attempts)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", type=Path, default=Path("configs/generation"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inspect(args.configs, args.output)
