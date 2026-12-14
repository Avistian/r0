"""Public FP32 graph and standalone network generation and replay."""

import json
from pathlib import Path

import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p

VERSION = "linear-fp32-v1"


def _request(family: str, version: str, rows: int = 128, width: int = 8) -> g.RunRequest:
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


@pytest.mark.parametrize("family", ["network/dense", "graph/lin", "graph/source-i2"])
def test_functional_float32_replay(family: str) -> None:
    request = _request(family, VERSION)
    first = g.generate_requested_task(request, 0).task
    assert first.inputs.dtype == first.scores.dtype == torch.float32
    assert first.probabilities is not None
    assert first.probabilities.dtype == torch.float32
    replay = g.generate_requested_task(request, 0).task
    assert torch.equal(first.inputs, replay.inputs)
    assert torch.equal(first.scores, replay.scores)
    assert torch.equal(first.targets, replay.targets)


def test_float32_archive_retains_precision(tmp_path: Path) -> None:
    task = g.generate_requested_task(_request("analytic/linear", VERSION), 0).task
    path = tmp_path / "table.zip"
    g.save_group(path, [(0, task)], max_bytes=8 * 2**20)
    (loaded,) = g.load_group(path)
    assert loaded.inputs.dtype == torch.float32
    assert torch.equal(loaded.inputs, task.inputs)
    assert torch.equal(loaded.targets, task.targets)


@pytest.mark.parametrize(
    ("family", "block"),
    [
        ("analytic/linear", 1024),
        ("analytic/grouped", 1024),
        ("analytic/rff", 256),
        ("analytic/composition", 256),
        ("causal/forward", 1024),
        ("causal/layered", 1024),
        ("causal/redirection", 1024),
        ("network/dense", 1024),
        ("network/gated", 1024),
    ],
)
def test_fp32_blocks_preserve_precision_and_replay_tail(family: str, block: int) -> None:
    request = _request(family, VERSION, rows=2051)
    task = g.generate_requested_task(request, 0).task
    assert json.loads(task.mechanism_json)["row_chunk_size"] == block
    assert task.inputs.shape == (2051, 8)
    assert task.inputs.dtype == task.scores.dtype == torch.float32
    assert task.probabilities is not None
    assert task.probabilities.dtype == torch.float32
    assert task.targets.dtype == torch.long
    replay = g.generate_requested_task(request, 0).task
    assert torch.equal(task.inputs, replay.inputs)
    assert torch.equal(task.scores, replay.scores)
    assert torch.equal(task.targets, replay.targets)


@pytest.mark.parametrize("family", ["network/dense", "network/hyperprior"])
def test_network_draws_record_fp32(family: str) -> None:
    task = g.generate_requested_task(_request(family, VERSION), 0).task
    assert "network-sampling-fp32-v1" in task.recipe_json
    assert "normal-fp32" in task.recipe_json
    network = json.loads(task.recipe_json)["recipe"]["network"]
    draws = network["raw"]
    assert any(draw["distribution"] == "normal-fp32" for draw in draws)
    assert all(draw["dtype"] in ("<f4", "<i8") for draw in draws)


def test_fp32_network_inspection_uses_actual_regression_draws() -> None:
    entry = g.production_family_components()["network/dense"]
    request = g.dataset_family_request(
        task=p.LinearRecipe(version=VERSION, noise_ratio=0.25),
        shape=p.TabICLShapeOptions(
            min_features=8, max_features=8, max_seq_len=1027, min_train_size=0.5, max_train_size=0.5
        ),
        mechanism=entry["mechanism"],
        seed=173,
        count=1,
        causal_limits=p.CausalLimits(**entry["causal_limits"]),
    )
    task = g.generate_requested_task(request, 0).task
    trace = p.explain_generation(task, [0, 1023, 1024, 1026], limits=request.causal_limits)
    nodes = {node["id"]: node for node in trace["nodes"]}
    raw = torch.tensor(nodes["noise-draw"]["values"])
    actual = torch.tensor(nodes["noise"]["values"])
    assert torch.equal(actual, raw * 0.25)
    assert trace["target_max_error"] == 0
