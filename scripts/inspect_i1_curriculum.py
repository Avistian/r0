"""Freeze a finite source-schedule sample, inspect shape laws, and retain delivery outcomes."""

import argparse
import hashlib
import json
import math
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.generation.lib.tabicl_source_construction import source_controls

SELECTED = (0, 1, 51_200_000, 51_200_001, 52_224_000, 52_249_599)


def write(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/generation/tabicl-paper-row-curriculum.json")
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError("use a fresh evidence directory")
    plan = g.curriculum_plan_from_json(args.config.read_text())
    counts = [100_000 * 512, 2_000 * 512, 50 * 512]
    starts = [0, counts[0], counts[0] + counts[1]]
    assert [phase.plan.total for phase in plan.phases] == counts
    assert [g.curriculum_phase_plan(plan, i).start for i in range(3)] == starts
    assert sum(counts) == 52_249_600
    assert g.curriculum_plan_from_json(plan.to_json()) == plan
    args.out.mkdir(parents=True)
    manifest = {
        "source": "https://arxiv.org/html/2502.05564v1#A4.SS1",
        "inventory_id": "I1.boundary.02",
        "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "curriculum_id": plan.identity,
        "selected_ids": SELECTED,
        "phase_steps": [100000, 2000, 50],
        "datasets_per_step": 512,
        "phase_dataset_counts": counts,
        "phase_starts": starts,
        "microbatch_sizes": [4, 1, 1],
        "stage3_optimizer_scope": "ICL transformer only; NOT_EXECUTED",
        "training_consumption": "NOT_MEASURED",
        "qualification": (
            "Exact paper phase counts/row intervals; r0 addressed streams, integer endpoint "
            "conventions, feature cap4 and context fraction0.5. No training or full "
            "paper-mixture equivalence claim."
        ),
    }
    write(args.out / "selected-manifest.json", manifest)
    observations: list[dict[str, Any]] = []
    for index in SELECTED:
        shard = g.curriculum_shard(plan, index)
        run = replace(shard.request, max_seconds=180)
        assert run.construction is not None
        specification = source_controls(run.construction, p.CausalLimits())
        shape = p.sample_tabicl_shape(
            specification.shape_options,
            specification.addressing.address(index, episode_seed=run.seed),
        )
        raw: dict[str, Any] = asdict(shape.sequence)
        draws = raw["raw"]
        by_name = {d["role"]: d for d in draws}
        if shard.phase_index == 0:
            expected = 1024
        elif shard.phase_index == 1:
            u = by_name["base-rows-log-u"]["values"][0]
            expected = int(math.exp(math.log(1000) + u * math.log(40)))
        else:
            expected = 40000 + int(by_name["base-rows-integer"]["values"][0])
        assert shape.rows == expected
        observation: dict[str, Any] = {
            "task_id": index,
            "phase": shard.phase_key,
            "rows": shape.rows,
            "expected_rows": expected,
            "shape": asdict(shape),
        }
        directory = args.out / f"task-{index}"
        try:
            result = g.run_generation(run, directory)
            observation["result"] = asdict(result)
            if result.completed:
                saved = [
                    task
                    for archive in directory.rglob("data-*.zip")
                    for task in g.load_group(archive)
                ]
                assert len(saved) == 1
                with g.OnlineDatasetStream(run, workers=1) as stream:
                    item = next(stream)
                    assert torch.equal(item.task.inputs, saved[0].inputs)
                    assert torch.equal(item.task.targets, saved[0].targets)
                    assert item.task.recipe_json == saved[0].recipe_json
                    stream.acknowledge(item.task_id, used_for_training=False)
                    observation["trained"] = stream.state_dict()["trained"]
                observation["resume_attempted"] = g.run_generation(run, directory).attempted
                observation["archives"] = {
                    path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in directory.rglob("data-*.zip")
                }
        except (ValueError, RuntimeError) as error:
            observation["refusal"] = {"type": type(error).__name__, "message": str(error)}
        observations.append(observation)
        write(args.out / "observations.json", observations)
    write(
        args.out / "summary.json",
        {
            "manifest": manifest,
            "cases": [{k: v for k, v in item.items() if k != "shape"} for item in observations],
        },
    )


if __name__ == "__main__":
    main()
