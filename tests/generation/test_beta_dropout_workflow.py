"""Public authored Beta dropout configuration reaches fresh tasks and saved replay."""

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.generation.lib.coverage import fresh_source_request
from r0.modules.generation.lib.requests import generate_requested
from r0.modules.generation.lib.task_construction import resolve_task_construction


def test_per_task_beta_dropout_public_config_generation_archive_and_cli(tmp_path: Path) -> None:
    path = Path("configs/generation/network-beta-dropout-cpu.json")
    request = g.load_request(path)
    assert fresh_source_request(request)
    plan = g.CoveragePlan((g.CoverageStratum("beta-dropout", replace(request, count=1)),), total=2)
    assert plan.require_fresh
    assert request.construction is not None
    fixed, _ = resolve_task_construction(request.construction, episode_seed=request.seed, task_id=0)
    assert not fresh_source_request(replace(request, construction=fixed))
    direct = [generate_requested(request, i) for i in range(2)]
    recipes = [p.recipe_from_dict(json.loads(t.recipe_json)["recipe"]) for t in direct]
    assert all(isinstance(r, p.NetworkRecipe) for r in recipes)
    first, second = recipes
    assert isinstance(first, p.NetworkRecipe)
    assert isinstance(second, p.NetworkRecipe)
    assert isinstance(first.network, p.SampledHyperpriorNetwork)
    assert isinstance(second.network, p.SampledHyperpriorNetwork)
    assert isinstance(first.network.profile, p.NetworkDropoutHyperpriorRequest)
    assert first.network.request.dropout != second.network.request.dropout
    command = [
        sys.executable,
        "-c",
        "from r0.cli import main; main()",
        "generate",
        "--config",
        str(path),
        "--out",
        str(tmp_path),
    ]
    completed = subprocess.run(command, text=True, capture_output=True, timeout=60)
    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout)["completed"] == 2
    saved = list(g.load_group(next(tmp_path.rglob("data-*.zip"))))
    assert len(saved) == 2
    for original, restored in zip(direct, saved, strict=True):
        assert original.recipe_json == restored.recipe_json
        assert torch.equal(original.scores, restored.scores)
    resumed = subprocess.run(command, text=True, capture_output=True, timeout=60)
    assert resumed.returncode == 0, resumed.stderr
    assert json.loads(resumed.stdout)["attempted"] == 0


def test_new_profile_survives_observation_source_admission(tmp_path: Path) -> None:
    request = replace(
        g.load_request(Path("configs/generation/network-beta-dropout-cpu.json")),
        count=1,
        observation=g.ObservationRequest(p.MissingnessPlan("mcar", (0,), probability=0.2)),
    )
    result = g.run_generation(request, tmp_path)
    assert result.completed == 1
    task = next(iter(g.load_group(next(tmp_path.rglob("data-*.zip")))))
    assert task.missing_mask is not None
    record = json.loads(task.recipe_json)
    restored = p.recipe_from_dict(record["recipe"])
    assert isinstance(restored, p.NetworkRecipe)
    assert isinstance(restored.network, p.SampledHyperpriorNetwork)
    assert isinstance(restored.network.profile, p.NetworkDropoutHyperpriorRequest)
    assert g.run_generation(request, tmp_path).attempted == 0
