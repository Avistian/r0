"""Replay literal environment quotas and selected source rows through real task delivery."""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import torch
from reweighted_environment_walkthrough import recipe_for

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.episodes import TaskType


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=False)
    records = []
    types: tuple[TaskType, ...] = ("regression", "binary", "multiclass")
    for task_type in types:
        base = recipe_for(task_type, "label").source
        alternatives = {
            "reweighting": tuple(
                p.EnvironmentWeightPlan(method=m, pool_rows=128, seed=31)
                for m in ("label", "covariate", "conditional")
            ),
            "interventions": (
                p.CausalInterventionRecipe(
                    base, (p.HardIntervention(0, channels=(0,), values=(2.0,)),), mode="population"
                ),
                p.CausalInterventionRecipe(
                    base,
                    (
                        p.SoftIntervention(
                            0, function=p.FrozenLinearFunction(((2.0, 0.0), (0.0, 2.0)))
                        ),
                    ),
                    mode="population",
                ),
            ),
        }
        for name, members in alternatives.items():
            recipe = p.EnvironmentAssemblyRecipe(base, members)
            folder = out / f"{task_type}-{name}"
            folder.mkdir()
            config = folder / "config.json"
            config.write_text(
                json.dumps(
                    {
                        "recipe": asdict(recipe),
                        "seed": 47,
                        "count": 1,
                        "max_seconds": 30,
                        "max_bytes": 16_000_000,
                    },
                    indent=2,
                )
                + "\n"
            )
            request = g.load_request(config)
            result = g.run_generation(request, folder / "saved")
            assert result.completed == 1
            assert result.failed == 0
            archive = next((folder / "saved").rglob("data-*.zip"))
            task = next(g.load_group(archive))
            card = json.loads(task.mechanism_json)
            expected_counts = [4, 4, 4, 4] if name == "reweighting" else [6, 5, 5]
            assert card["support_counts"] == expected_counts
            assert card["query_counts"] == expected_counts
            for i, member_seed in enumerate(card["environment_seeds"]):
                source = base
                if i:
                    member = members[i - 1]
                    source = (
                        p.ReweightedEnvironmentRecipe(base, member)
                        if isinstance(member, p.EnvironmentWeightPlan)
                        else member
                    )
                original = p.generate_task(source, seed=member_seed, task_id=0)
                for output, (owner, row) in enumerate(card["row_sources"]):
                    if owner == i:
                        assert torch.equal(task.inputs[output], original.inputs[row])
                        assert torch.equal(task.targets[output], original.targets[row])
                support_rows = [
                    row
                    for output, (owner, row) in enumerate(card["row_sources"])
                    if owner == i and output < 16
                ]
                query_rows = [
                    row
                    for output, (owner, row) in enumerate(card["row_sources"])
                    if owner == i and output >= 16
                ]
                assert set(support_rows) <= set(original.context_indices.tolist())
                assert set(query_rows) <= set(original.query_indices.tolist())
                assert set(support_rows).isdisjoint(query_rows)
            trace = p.explain_generation(task, (0, 15, 16, 31))
            assert trace["target_max_error"] == 0
            with g.OnlineDatasetStream(request, workers=1) as stream:
                item = next(stream)
                assert item.task.recipe_json == task.recipe_json
                assert torch.equal(item.task.inputs, task.inputs)
                assert torch.equal(item.task.targets, task.targets)
                stream.acknowledge(item.task_id, used_for_training=False)
                assert stream.state_dict()["trained"] == 0
            assert g.run_generation(request, folder / "saved").attempted == 0
            records.append(
                {
                    "task_type": task_type,
                    "members": name,
                    "counts_per_split": expected_counts,
                    "member_rows_generated": card["member_rows_generated"],
                    "selected_source_rows": "PASS",
                    "saved_online": "PASS",
                    "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
                    "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
                }
            )
    root = Path(__file__).resolve().parents[1]
    files = [
        Path(__file__),
        root / "src/r0/modules/priors/lib/environment_assembly.py",
        root / "src/r0/modules/priors/lib/environment_inspection.py",
    ]
    report = {
        "inventory_ids": ["TA.boundary.05"],
        "tasks": records,
        "trained_tasks": 0,
        "resume_new_tasks": 0,
        "files": {
            str(f.relative_to(root)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files
        },
    }
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
