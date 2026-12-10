"""Temporary cross-process Fourier diagnosis; no production behavior changes."""

import json
import math
import tempfile
from pathlib import Path

import pytest
import torch

from r0.modules.generation import load_group, load_request, run_guarded
from r0.modules.priors import (
    FourierRecipe,
    LinearRecipe,
    generate_fourier,
    generate_task,
    recipe_from_dict,
)

with tempfile.TemporaryDirectory(prefix="r0-rff-replay-") as temporary:
    root = Path(temporary)
    config = root / "request.toml"
    config.write_text("""[recipe]
version="fourier-v1"
family="rff"
terms=4
[recipe.task]
task_type="binary"
classes=2
class_offsets=[0.5]
[run]
seed=27
count=100
group_size=100
max_seconds=90
max_bytes=16777216
""")
    result = run_guarded(load_request(config), root / "run", workers=2)
    assert result.returncode == 0, result.stderr
    worst, saved_error, replay_error = 0.0, 0.0, 0.0
    for path in (root / "run").glob("groups/*/*/data-*.zip"):
        for saved in load_group(path):
            record = json.loads(saved.recipe_json)
            card = json.loads(saved.mechanism_json)
            replay = generate_task(
                recipe_from_dict(record["recipe"]), seed=27, task_id=record["task_id"]
            )
            worst = max(worst, float((saved.scores - replay.scores).abs().max()))
            for i, row in enumerate(saved.inputs.tolist()):
                terms = [
                    math.cos(math.fsum(x * w for x, w in zip(row, weights, strict=False)) + phase)
                    for weights, phase in zip(card["frequencies"], card["phases"], strict=True)
                ]
                expected = (
                    math.fsum(v * w[0] for v, w in zip(terms, card["coefficients"], strict=True))
                    - card["center"][0]
                ) / card["scale"][0]
                saved_error = max(saved_error, abs(float(saved.scores[i, 0]) - expected))
                replay_error = max(replay_error, abs(float(replay.scores[i, 0]) - expected))
    print(
        json.dumps(
            {
                "tasks": 100,
                "worker_parent": worst,
                "worker_oracle": saved_error,
                "parent_oracle": replay_error,
                "torch": str(torch.__version__),
                "threads": torch.get_num_threads(),
            }
        ),
        flush=True,
    )
    assert worst < 1e-10

recipe = FourierRecipe(
    task=LinearRecipe(task_type="binary", classes=2, class_offsets=(0.5,)), terms=4
)
baseline = generate_fourier(recipe, seed=27, task_id=0)


class OrderProbe:
    def pytest_collection_modifyitems(self, items):
        files = {
            "tests/cli/test_train_v2.py",
            "tests/diagnostics/test_diagnostics.py",
            "tests/explorer/test_functional_session.py",
            "tests/explorer/test_observed_record_generation.py",
            "tests/explorer/test_pipeline_workbench.py",
            "tests/explorer/test_sampled_population_workbench.py",
            "tests/explorer/test_seed_diversity.py",
            "tests/explorer/test_typed_parent_topology_workbench.py",
            "tests/generation/test_direct_forest_campaign.py",
            "tests/generation/test_failure_categories.py",
            "tests/generation/test_family_runs.py",
        }
        items[:] = sorted(
            [item for item in items if item.nodeid.split("::")[0] in files],
            key=lambda item: item.nodeid,
        )

    def pytest_runtest_teardown(self, item):
        actual = generate_fourier(recipe, seed=27, task_id=0)
        error = float((actual.scores - baseline.scores).abs().max())
        assert error < 1e-10, f"Fourier score drift after {item.nodeid}: {error}"


raise SystemExit(pytest.main(["-x", "-q"], plugins=[OrderProbe()]))
