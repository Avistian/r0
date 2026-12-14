"""Public family admission, chunk boundaries and complete recipe replay."""

import json

import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p

VERSION = "linear-row-chunked-v1"


def _request(family: str, version: str, rows: int = 2051, width: int = 8) -> g.RunRequest:
    entry = g.production_family_components()[family]
    return g.dataset_family_request(
        task=p.LinearRecipe(version=version, task_type="multiclass", classes=3),
        shape=p.TabICLShapeOptions(
            min_features=width,
            max_features=width,
            max_seq_len=rows,
            min_train_size=0.5,
            max_train_size=0.5,
            version="tabicl-9530bd6-shape-large-rows-v1"
            if rows > 20_000
            else "tabicl-9530bd6-shape-options-v1",
        ),
        mechanism=entry["mechanism"],
        seed=173,
        count=1,
        causal_limits=p.CausalLimits(**entry["causal_limits"]),
    )


@pytest.mark.parametrize(
    "family",
    [
        "analytic/linear",
        "analytic/grouped",
        "analytic/rff",
        "analytic/periodic",
        "analytic/radial",
        "analytic/sinusoidal",
        "analytic/composition",
        "analytic/polynomial",
        "analytic/quadratic",
        "causal/forward",
        "causal/layered",
        "causal/redirection",
        "network/dense",
        "network/gated",
        "network/hyperprior",
    ],
)
def test_chunked_generation_preserves_seeded_draw_and_replays(family: str) -> None:
    original = g.generate_requested_task(_request(family, "linear-v1"), 0).task
    request = _request(family, VERSION)
    task = g.generate_requested_task(request, 0).task
    card = json.loads(task.mechanism_json)
    assert card["row_chunk_size"] == (
        256
        if family
        in (
            "analytic/rff",
            "analytic/periodic",
            "analytic/radial",
            "analytic/sinusoidal",
            "analytic/composition",
        )
        else 1024
    )
    control = json.loads(original.mechanism_json)
    for key in ("center", "scale", "calibration", "calibration_rows", "flags"):
        assert card.get(key) == control.get(key)
    if family.startswith("causal/"):
        assert card["activation_diagnostics"] == control["activation_diagnostics"]
    if family.startswith("network/"):
        assert card["node_diagnostics"] == control["node_diagnostics"]
    assert torch.equal(task.inputs, original.inputs)
    assert torch.equal(task.context_indices, original.context_indices)
    assert torch.equal(task.query_indices, original.query_indices)
    assert torch.equal(task.targets, original.targets)
    torch.testing.assert_close(task.scores, original.scores, atol=1e-10, rtol=1e-10)
    restored = p.recipe_from_dict(
        json.loads(task.recipe_json)["recipe"], limits=request.causal_limits
    )
    replay = p.generate_task(restored, seed=173, task_id=0)
    assert torch.equal(replay.inputs, task.inputs)
    assert torch.equal(replay.targets, task.targets)
    assert torch.equal(replay.scores, task.scores)
    assert replay.mechanism_json == task.mechanism_json
    inspection = p.explain_generation(replay, [0, 1023, 1024, 2050], limits=request.causal_limits)
    assert inspection["target_max_error"] < 1e-10


@pytest.mark.parametrize("rows", [25_000, 60_000])
def test_chunked_network_retains_exact_wide_rows(rows: int) -> None:
    generated = g.generate_requested_task(_request("network/dense", VERSION, rows, 512), 0)
    assert generated.training_eligible
    task = generated.task
    assert tuple(task.inputs.shape) == (rows, 512)
    assert tuple(task.scores.shape) == (rows, 3)
    assert len(task.context_indices) == rows // 2
    assert len(task.query_indices) == rows - rows // 2
    assert not torch.equal(task.inputs[:1024], task.inputs[1024:2048])
    assert json.loads(task.mechanism_json)["resource_admission"]["retained_output_bytes"] >= (
        rows * 512 * 8
    )


def test_chunked_network_budgets_final_table_alongside_block_workspace() -> None:
    entry = g.dataset_family_components()["network/dense"]
    source = entry["mechanism"]["construction"]["controls"]["source"]
    source["network_prior"]["limits"]["working_bytes"] = 120 * 2**20
    request = g.dataset_family_request(
        task=p.LinearRecipe(version=VERSION),
        shape=p.TabICLShapeOptions(
            version="tabicl-9530bd6-shape-large-rows-v1",
            min_features=128,
            max_features=128,
            max_seq_len=60_000,
        ),
        mechanism=entry["mechanism"],
        seed=173,
        count=1,
        causal_limits=p.CausalLimits(working_bytes=120 * 2**20),
    )
    with pytest.raises(ValueError, match="retained output and workspace"):
        g.generate_requested_task(request, 0)
