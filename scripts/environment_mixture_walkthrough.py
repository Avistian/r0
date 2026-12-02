"""Exercise every count/operator with fixed task IDs; retain the complete finite draw population."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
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
    counts: set[int] = set()
    operators: set[int] = set()
    for task_type in types:
        base = recipe_for(task_type, "label").source
        hard = p.CausalInterventionRecipe(
            base, (p.HardIntervention(0, channels=(0,), values=(2.0,)),), mode="population"
        )
        soft = p.CausalInterventionRecipe(
            base,
            (p.SoftIntervention(0, function=p.FrozenLinearFunction(((2.0, 0.0), (0.0, 2.0)))),),
            mode="population",
        )
        plans = tuple(
            p.EnvironmentWeightPlan(method=m, pool_rows=128, seed=31)
            for m in ("label", "covariate", "conditional")
        ) + (hard, soft)
        recipe = p.EnvironmentMixtureRecipe(base, plans)
        request = g.RunRequest(recipe, seed=7, count=8, max_seconds=60, max_bytes=32_000_000)
        folder = out / task_type
        result = g.run_generation(request, folder)
        assert result.completed == 8
        assert result.failed == 0
        with g.OnlineDatasetStream(request, workers=1) as stream:
            for path in sorted(folder.rglob("data-*.zip")):
                for saved in g.load_group(path):
                    item = next(stream)
                    rng = np.random.default_rng(
                        np.random.SeedSequence([7, item.task_id, 0x54414646, 1])
                    )
                    n = 1 if rng.random() < 0.5 else int(rng.integers(2, 5))
                    choices = [] if n == 1 else list(map(int, rng.integers(5, size=n - 1)))
                    card = json.loads(saved.mechanism_json)
                    assert card["environment_count"] == n
                    assert card["operator_indices"] == choices
                    assert torch.equal(saved.inputs, item.task.inputs)
                    assert torch.equal(saved.targets, item.task.targets)
                    assert saved.recipe_json == item.task.recipe_json
                    assert p.explain_generation(saved, (0, 1))["environment_count"] == n
                    stream.acknowledge(item.task_id, used_for_training=False)
                    counts.add(n)
                    operators.update(choices)
                    records.append(
                        {
                            "task_type": task_type,
                            "task_id": item.task_id,
                            "environment_count": n,
                            "operator_indices": choices,
                            "independent_discrete_draws": "PASS",
                            "saved_online": "PASS",
                        }
                    )
            assert stream.state_dict()["trained"] == 0
        assert g.run_generation(request, folder).attempted == 0
    assert counts == {1, 2, 3, 4}
    assert operators == {0, 1, 2, 3, 4}
    root = Path(__file__).resolve().parents[1]
    files = [
        Path(__file__),
        root / "src/r0/modules/priors/lib/environment_mixture.py",
        root / "src/r0/modules/priors/lib/environment_mixture_inspection.py",
    ]
    (out / "report.json").write_text(
        json.dumps(
            {
                "inventory_ids": ["TA.boundary.05"],
                "tasks": records,
                "counts_seen": sorted(counts),
                "operators_seen": sorted(operators),
                "trained_tasks": 0,
                "resume_new_tasks": 0,
                "scope": "discrete mixture; authored operators and frozen base",
                "files": {
                    str(f.relative_to(root)): hashlib.sha256(f.read_bytes()).hexdigest()
                    for f in files
                },
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
