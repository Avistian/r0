"""Different row seeds cannot qualify a fixed edge law as fresh source sampling."""

import json
from dataclasses import asdict

import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p
from r0.modules.generation.lib.requests import generate_requested


def request(
    law: str,
    high: float,
    *,
    edges: bool = True,
    observed_edge: bool = True,
    converted: bool = False,
) -> g.RunRequest:
    task = p.LinearRecipe(rows=16, context_rows=8, features=1, signal_features=1, active_features=1)
    root = p.FunctionalCausalNode(
        (), p.FrozenLinearFunction(((1.0, 0.0), (0.0, 1.0))), p.JointRootBase("gaussian", 2)
    )
    child = p.FunctionalCausalNode((0,), p.FrozenLinearFunction(((2.0, -1.0),)))
    recipe: p.FunctionalCausalRecipe | p.ConvertedCausalRecipe = p.FunctionalCausalRecipe(
        task,
        (root, child) if edges else (root,),
        ((0, 0),),
        ((1, 0),) if edges and observed_edge else ((0, 1),),
    )
    if converted:
        converter = p.CategoricalConverter(
            "kind", 0, 1, ("a", "b"), "neighbor_id", ((-1.0,), (1.0,))
        )
        recipe = p.ConvertedCausalRecipe(
            task,
            tuple(
                p.ConvertedCausalNode(node, (converter,) if i == 0 else ())
                for i, node in enumerate(recipe.nodes)
            ),
            (p.ConvertedReadout(0, capture="kind"),),
            p.ConvertedReadout(recipe.target[0][0], channel=recipe.target[0][1]),
        )
    source = g.GraphConstruction(
        json.dumps(
            {
                "topology": "edge-innovations",
                "source": asdict(recipe),
                "prior": asdict(p.EdgeInnovationPrior(0.2, high, law)),
            }
        ),
        73,
    )
    return g.RunRequest(task, 30, 1, 60, 20_000_000, construction=g.per_task_construction(source))


@pytest.mark.parametrize("converted", [False, True])
@pytest.mark.parametrize(
    ("law", "high", "edges", "observed_edge"),
    [
        ("constant", 0.2, True, True),
        ("uniform", 0.2, True, True),
        ("log_uniform", 0.2, True, True),
        ("uniform", 1.0, False, True),
        ("log_uniform", 1.0, False, True),
        ("uniform", 1.0, True, False),
    ],
)
def test_fixed_or_unused_edge_parameters_do_not_qualify_for_fresh_campaign(
    law: str, high: float, edges: bool, observed_edge: bool, converted: bool
) -> None:
    base = request(law, high, edges=edges, observed_edge=observed_edge, converted=converted)
    stratum = g.CoverageStratum("edge", base)
    with pytest.raises(ValueError, match="independent-source"):
        g.CoveragePlan((stratum,), total=100_000_000)
    # Fixed mechanisms remain usable when the plan explicitly requests row episodes.
    plan = g.CoveragePlan((stratum,), total=2, require_fresh=False)
    assert g.coverage_plan_from_json(plan.to_json()) == plan


def test_constant_edge_rows_change_while_the_actual_mechanism_stays_fixed() -> None:
    base = request("constant", 0.2)
    tasks = [generate_requested(base, i) for i in (0, 1)]
    graphs = [p.recipe_from_dict(json.loads(task.recipe_json)["recipe"]) for task in tasks]
    assert isinstance(graphs[0], p.SampledEdgeInnovations)
    assert isinstance(graphs[1], p.SampledEdgeInnovations)
    assert graphs[0].runtime == graphs[1].runtime
    assert graphs[0].raw == graphs[1].raw == ()
    assert not torch.equal(tasks[0].inputs, tasks[1].inputs)
    assert not torch.equal(tasks[0].targets, tasks[1].targets)


@pytest.mark.parametrize("converted", [False, True])
@pytest.mark.parametrize("law", ["uniform", "log_uniform"])
def test_nonconstant_edge_parameters_are_fresh_and_replay(law: str, converted: bool) -> None:
    base = request(law, 1.0, converted=converted)
    plan = g.CoveragePlan((g.CoverageStratum("edge", base),), total=100_000_000)
    assert g.coverage_plan_from_json(plan.to_json()) == plan
    tasks = [generate_requested(base, i) for i in (0, 1)]
    graphs = [p.recipe_from_dict(json.loads(task.recipe_json)["recipe"]) for task in tasks]
    assert isinstance(graphs[0], p.SampledEdgeInnovations)
    assert isinstance(graphs[1], p.SampledEdgeInnovations)
    assert graphs[0].runtime != graphs[1].runtime
    for i, (task, graph) in enumerate(zip(tasks, graphs, strict=True)):
        replay = p.generate_task(graph, seed=30, task_id=i)
        torch.testing.assert_close(task.targets, replay.targets, rtol=0, atol=0)


@pytest.mark.parametrize("converted", [False, True])
def test_edge_variation_in_features_qualifies_even_when_target_is_a_root(converted: bool) -> None:
    from dataclasses import replace

    base = request("uniform", 1.0, observed_edge=False, converted=converted)
    assert base.construction is not None
    controls = json.loads(base.construction.controls_json)
    controls["source"]["source"]["observed"] = (
        [{"node": 1, "channel": 0, "capture": None}] if converted else [[1, 0]]
    )
    base = replace(
        base, construction=g.GraphConstruction(json.dumps(controls), base.construction.seed)
    )
    g.CoveragePlan((g.CoverageStratum("varying-features", base),), total=100_000_000)
    tasks = [generate_requested(base, i) for i in (0, 1)]
    graphs = [p.recipe_from_dict(json.loads(task.recipe_json)["recipe"]) for task in tasks]
    # Use common row randomness to isolate the changed feature mechanism.
    replay = [p.generate_task(graph, seed=11, task_id=0) for graph in graphs]
    torch.testing.assert_close(replay[0].targets, replay[1].targets, rtol=0, atol=0)
    assert not torch.equal(replay[0].inputs, replay[1].inputs)
