"""Configured families reach the guarded process and persist replayable cards."""

import json
import zipfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

from r0.modules.generation import load_group, load_request, run_guarded
from r0.modules.priors import FourierRecipe, LinearRecipe, generate_task, recipe_from_dict


@pytest.mark.parametrize(
    "family_fields",
    [
        'version = "fourier-v1"\nfamily = "rff"\nterms = 4',
        'version = "fourier-v1"\nfamily = "periodic"\nterms = 4',
        'version = "quadratic-v1"\nrank = 4',
        'version = "grouped-linear-v1"\ngroup_size = 2',
        'version = "smooth-v1"\nfamily = "radial"\nprojection = "ridge"\nterms = 4',
        'version = "exact-gp-v1"\ncalibration_rows = 32',
        'version = "exact-gp-v1"\ncalibration_rows = 32\n'
        '[[recipe.kernels]]\nkind = "gibbs"\nlength_slopes = [0.2, -0.3, 0.4, -0.5]\n'
        "amplitude_slopes = [0.3, 0.2, 0.1, 0.0]",
        'version = "exact-gp-v1"\ncalibration_rows = 32\n'
        '[[recipe.kernels]]\nkind = "rational_quadratic"\nalpha = 0.2',
        'version = "exact-gp-v1"\ncalibration_rows = 32\n'
        '[[recipe.kernels]]\nkind = "spectral"\nfrequencies = [0.2, 0.3, 0.4, 0.5]\n'
        '[[recipe.kernels]]\nkind = "spectral"\nfrequencies = [1.2, 1.3, 1.4, 1.5]',
        'version = "composite-v1"\ncalibration_rows = 256\n'
        'expression = {operation = "product", children = [0, 1]}\n'
        "[[recipe.components]]\n"
        '[recipe.components.recipe]\nversion = "polynomial-v1"\ndegree = 1\n'
        "calibration_rows = 256\n"
        "[recipe.components.recipe.task]\nrows = 16\ncontext_rows = 8\n"
        'task_type = "binary"\nclasses = 2\n'
        "[[recipe.components]]\n"
        '[recipe.components.recipe]\nversion = "smooth-v1"\nterms = 4\ncalibration_rows = 256\n'
        "[recipe.components.recipe.task]\nrows = 16\ncontext_rows = 8\n"
        'task_type = "binary"\nclasses = 2',
    ],
)
def test_configured_run_saves_exact_recipe_and_resumes(tmp_path: Path, family_fields: str) -> None:
    config = tmp_path / "request.toml"
    config.write_text(f"""
[recipe]
{family_fields}
[recipe.task]
task_type = "binary"
classes = 2
class_offsets = [0.5]
[run]
seed = 27
count = 2
group_size = 2
max_seconds = 30
max_bytes = 1048576
""")
    request = load_request(config)
    first = run_guarded(request, tmp_path / "run", workers=2)
    assert first.returncode == 0, first.stderr
    archive = next((tmp_path / "run").glob("groups/*/*/data-*.zip"))
    with zipfile.ZipFile(archive) as group:
        card = json.loads(group.read("0/card.json"))
    assert card["recipe"]["recipe"] == json.loads(json.dumps(asdict(request.recipe)))
    replay = generate_task(recipe_from_dict(card["recipe"]["recipe"]), seed=27, task_id=0)
    regenerated = json.loads(replay.mechanism_json)
    archived = dict(card["mechanism"])
    if regenerated.get("family") == "ridge_radial":
        # CPU exp kernels can differ in their last bits between worker and parent.
        # Only recomputed normalization is approximate; the archived frozen card,
        # sampled directions/weights, recipe and split/label assignments stay exact.
        for field in ("center", "scale"):
            np.testing.assert_allclose(
                regenerated.pop(field), archived.pop(field), rtol=1e-10, atol=1e-12
            )
    assert regenerated == archived
    saved = next(load_group(archive))
    assert json.loads(saved.mechanism_json) == card["mechanism"]
    assert torch.equal(saved.inputs, replay.inputs)
    assert torch.equal(saved.targets, replay.targets)
    assert torch.equal(saved.context_indices, replay.context_indices)
    assert torch.equal(saved.query_indices, replay.query_indices)
    torch.testing.assert_close(
        saved.scores,
        replay.scores,
        rtol=1e-10,
        atol=1e-12,
        msg=lambda error: (
            f"{error}\n"
            f"Worker execution: {card['recipe']['execution']}\n"
            f"Replay execution: {json.loads(replay.recipe_json)['execution']}\n"
            f"Recorded mechanism: {card['mechanism']}\n"
            f"Inputs: {_rows(saved.inputs)}\n"
            f"Worker scores: {_rows(saved.scores)}\n"
            f"Replay scores: {_rows(replay.scores)}"
        ),
    )
    resumed = run_guarded(request, tmp_path / "run", workers=1)
    assert resumed.returncode == 0, resumed.stderr
    assert resumed.summary is not None
    assert resumed.summary["generated"] == 0
    assert resumed.summary["completed"] == 2


def test_decoder_preserves_input_and_rejects_unknown_versions() -> None:
    original = json.loads(json.dumps(asdict(FourierRecipe(task=LinearRecipe()))))
    snapshot = json.dumps(original, sort_keys=True)
    recipe_from_dict(original)
    assert json.dumps(original, sort_keys=True) == snapshot
    with pytest.raises(ValueError, match="version"):
        recipe_from_dict({"version": "unknown"})


def _rows(tensor: torch.Tensor) -> list[list[float]]:
    return [[float(value) for value in row] for row in tensor]
