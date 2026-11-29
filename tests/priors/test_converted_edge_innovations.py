"""Category captures and independent embeddings survive explicit noisy edge insertion."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.priors.lib.converted_evaluation import converted_rng, evaluate_converted


def source(classification: bool, aggregation: str = "max") -> p.ConvertedCausalRecipe:
    root_converter = p.PrototypeCategoricalConverter(
        "kind",
        0,
        2,
        ("a", "b"),
        "prototype_embed",
        ((-1.0, 0.0), (1.0, 0.0)),
        embeddings=((10.0, 2.0), (-3.0, 7.0)),
    )
    root = p.ConvertedCausalNode(
        p.FunctionalCausalNode(
            (), p.FrozenLinearFunction(((1.0,), (0.0,))), p.JointRootBase("gaussian", 1)
        ),
        (root_converter,),
    )
    capture = p.PrototypeCategoricalConverter(
        "target",
        0,
        2,
        ("low", "high"),
        "prototype_embed",
        ((0.0, 0.0), (10.0, 10.0)),
        embeddings=((100.0, -100.0), (-20.0, 20.0)),
    )
    node = p.ConvertedCausalNode(
        p.FunctionalCausalNode(
            (0, 1),
            p.FrozenParentFunction(
                (
                    p.FrozenLinearFunction(((1.0, 0.0), (0.0, 1.0))),
                    p.FrozenLinearFunction(((2.0, 0.0), (0.0, -1.0))),
                ),
                aggregation,
            ),
        ),
        (capture,),
    )
    descendant = p.ConvertedCausalNode(
        p.FunctionalCausalNode(
            (2,),
            p.FrozenLinearFunction(((2.0, 3.0),)),
        )
    )
    task = p.LinearRecipe(
        rows=16,
        context_rows=8,
        features=1,
        signal_features=1,
        active_features=1,
        task_type="binary" if classification else "regression",
        classes=2 if classification else 0,
    )
    return p.ConvertedCausalRecipe(
        task,
        (root, root, node, descendant),
        (p.ConvertedReadout(0, capture="kind"),),
        p.ConvertedReadout(2, capture="target")
        if classification
        else p.ConvertedReadout(3, channel=0),
    )


@pytest.mark.parametrize("classification", [False, True])
@pytest.mark.parametrize("aggregation", ["max", "product"])
def test_embedding_edge_oracle_and_category_archive(
    classification: bool, aggregation: str, tmp_path: Path
):
    original = source(classification, aggregation)
    graph = p.sample_edge_innovations(
        original, p.EdgeInnovationPrior(0.2, 0.2, "constant"), rng=np.random.default_rng(3)
    )
    assert isinstance(graph.runtime, p.ConvertedCausalRecipe)
    assert graph.expansion.logical_nodes == (0, 1, 4, 6)
    assert graph.runtime.nodes[4].converters == original.nodes[2].converters
    assert all(not graph.runtime.nodes[i].converters for i in (2, 3, 5, 6))
    result = evaluate_converted(graph.runtime, seed=17, task_id=9, device="cpu")

    def noise(node: int, width: int) -> torch.Tensor:
        return torch.tensor(
            np.column_stack(
                [
                    converted_rng(17, 9, "innovation", node, col).normal(size=16)
                    for col in range(width)
                ]
            ),
            dtype=torch.float64,
        )

    left = result.states[0] + 0.2 * noise(2, 2)
    right = result.states[1] * torch.tensor([2.0, -1.0]) + 0.2 * noise(3, 2)
    torch.testing.assert_close(result.states[2], left)
    torch.testing.assert_close(result.states[3], right)
    combined = torch.maximum(left, right) if aggregation == "max" else left * right
    centers = combined.new_tensor([[0, 0], [10, 10]])
    categories = ((combined[:, None, :] - centers[None, :, :]) ** 2).sum(2).argmin(1)
    assert torch.equal(result.emissions[4, "target"].categories, categories)
    embeddings = combined.new_tensor([[100, -100], [-20, 20]])[categories]
    torch.testing.assert_close(result.states[4], embeddings)
    expected_target = embeddings @ combined.new_tensor([[2.0], [3.0]]) + 0.2 * noise(5, 1)
    torch.testing.assert_close(result.states[6], expected_target)
    task = p.generate_task(graph, seed=17, task_id=9)
    if classification:
        assert torch.equal(task.targets, categories)
    else:
        torch.testing.assert_close(task.scores, expected_target)
    path = tmp_path / "categorical-edges.zip"
    g.save_group(path, [(9, task)], max_bytes=20_000_000)
    loaded = next(g.load_group(path))
    restored = p.recipe_from_dict(json.loads(loaded.recipe_json)["recipe"])
    assert restored == graph
    assert torch.equal(p.generate_task(restored, seed=17, task_id=9).targets, loaded.targets)
    assert p.explain_generation(loaded, [15, 0, 15])["rows"] == [15, 0, 15]
    changed = asdict(graph)
    changed["expansion"]["runtime"]["nodes"][4]["converters"] = ()
    with pytest.raises(ValueError, match="expansion"):
        p.sampled_edge_innovations_from_dict(changed)


@pytest.mark.parametrize(
    "mode",
    [
        "neighbor_id",
        "neighbor_disc",
        "neighbor_func",
        "neighbor_int",
        "softmax_id",
        "softmax_disc",
        "softmax_int",
    ],
)
def test_existing_converter_modes_keep_capture_and_replay(mode: str):
    from test_typed_intervention_policy import converted_graph

    original = converted_graph(mode)
    graph = p.sample_edge_innovations(
        original, p.EdgeInnovationPrior(), rng=np.random.default_rng(3)
    )
    assert isinstance(graph.runtime, p.ConvertedCausalRecipe)
    assert graph.runtime.nodes[0].converters == original.nodes[0].converters
    assert graph.expansion.logical_nodes == (0, 2)
    assert p.recipe_from_dict(asdict(graph)) == graph
    task = p.generate_task(graph, seed=17, task_id=9)
    assert p.explain_generation(task, [15, 0])["rows"] == [15, 0]
