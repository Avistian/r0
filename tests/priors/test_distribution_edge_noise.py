"""Feature-relative edge innovations use a separate fixed source population."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from r0.modules import priors as p


def source(scale: float = 1.0):
    task = p.LinearRecipe(rows=16, context_rows=8, features=1, signal_features=1, active_features=1)
    root = p.FunctionalCausalNode(
        (), p.FrozenLinearFunction(((1.0,),)), root=p.JointRootBase("gaussian", 1)
    )
    child = p.FunctionalCausalNode((0,), p.FrozenLinearFunction(((scale,),)))
    return p.FunctionalCausalRecipe(task, (root, child), ((0, 0),), ((1, 0),))


def test_noise_scale_tracks_edge_feature_distribution_and_not_episode_population():
    recipe = p.DistributionScaledEdgeRecipe(
        source(),
        p.EdgeInnovationPrior(0.2, 0.2, "constant"),
        calibration_rows=32,
        calibration_seed=17,
    )
    generated = p.generate_task(recipe, seed=7, task_id=2)
    other = p.generate_task(replace(recipe, source=source(3.0)), seed=7, task_id=2)
    card = json.loads(generated.mechanism_json)
    scaled = json.loads(other.mechanism_json)
    assert scaled["scales"][1][0][0] == pytest.approx(3 * card["scales"][1][0][0])
    assert card["scales"][1][0][0] == pytest.approx(0.2 * card["standard_deviations"][1][0][0])
    another_episode = p.generate_task(recipe, seed=999, task_id=19)
    assert (
        json.loads(another_episode.mechanism_json)["standard_deviations"]
        == card["standard_deviations"]
    )
    assert not torch.equal(generated.inputs, another_episode.inputs)


def test_constant_edge_stays_zero_and_roundtrip_inspection_checks_retained_scales():
    from dataclasses import asdict

    recipe = p.DistributionScaledEdgeRecipe(
        source(0.0), p.EdgeInnovationPrior(0.2, 0.2, "constant"), calibration_rows=16
    )
    task = p.generate_task(recipe, seed=3, task_id=1)
    assert json.loads(task.mechanism_json)["scales"] == [[], [[0.0]]]
    decoded = p.recipe_from_dict(json.loads(json.dumps(asdict(recipe))))
    assert torch.equal(p.generate_task(decoded, seed=3, task_id=1).targets, task.targets)
    trace = p.explain_generation(task, (0, 3))
    assert trace["target_max_error"] == 0
    card = json.loads(task.mechanism_json)
    card["standard_deviations"][1][0][0] = 2.0
    with pytest.raises(ValueError, match="replay"):
        p.explain_generation(replace(task, mechanism_json=json.dumps(card)), (0,))


def test_converted_feature_population_saved_online_and_resume(tmp_path: Path):
    from r0.modules import generation as g

    base = source()
    converter = p.CategoricalConverter(
        "kind", 0, 1, ("low", "high"), "neighbor_int", ((-1.0,), (1.0,))
    )
    converted = p.ConvertedCausalRecipe(
        base.task,
        (p.ConvertedCausalNode(base.nodes[0], (converter,)), p.ConvertedCausalNode(base.nodes[1])),
        (p.ConvertedReadout(0, capture="kind"),),
        p.ConvertedReadout(1, channel=0),
    )
    recipe = p.DistributionScaledEdgeRecipe(
        converted, p.EdgeInnovationPrior(0.2, 0.2, "constant"), calibration_rows=16
    )
    request = g.RunRequest(recipe, seed=3, count=2, max_seconds=30, max_bytes=8_000_000)
    assert g.run_generation(request, tmp_path).completed == 2
    with g.OnlineDatasetStream(request, workers=1) as stream:
        for path in sorted(tmp_path.rglob("data-*.zip")):
            for saved in g.load_group(path):
                item = next(stream)
                assert torch.equal(saved.inputs, item.task.inputs)
                assert torch.equal(saved.targets, item.task.targets)
                assert saved.feature_schema[0].vocabulary == ("low", "high")
                card = json.loads(saved.mechanism_json)
                population = card["calibration_edge_outputs"][1][0]
                assert set(row[0] for row in population) <= {0.0, 1.0}
                p.explain_generation(saved, (0, 1))
                stream.acknowledge(item.task_id, used_for_training=False)
        assert stream.state_dict()["trained"] == 0
    assert g.run_generation(request, tmp_path).attempted == 0


def test_distribution_calibration_refuses_aggregate_budget_before_population():
    with pytest.raises(ValueError, match="metadata|limit"):
        p.DistributionScaledEdgeRecipe(
            replace(source(), limits=p.CausalLimits(parameters=500)), calibration_rows=1024
        )
