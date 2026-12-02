"""Whole-mechanism replacement preserves the causal graph and public replay."""

from dataclasses import asdict
from pathlib import Path

import torch

from r0.modules import priors as p


def graph():
    task = p.LinearRecipe(rows=16, context_rows=8, features=1, active_features=1, signal_features=1)
    nodes = (
        p.FunctionalCausalNode(
            (), p.FrozenLinearFunction(((1.0,),)), p.JointRootBase("gaussian", 1)
        ),
        p.FunctionalCausalNode((0,), p.FrozenLinearFunction(((2.0,),))),
        p.FunctionalCausalNode((1,), p.FrozenLinearFunction(((3.0,),))),
    )
    return p.FunctionalCausalRecipe(task, nodes, ((0, 0),), ((2, 0),))


def test_full_function_hyperprior_preserves_graph_and_archive():
    base = graph()
    prior = p.JointFunctionPrior(functions="lin", matrix=p.JointMatrixPrior(families=("gaussian",)))
    recipe = p.sample_full_hyperprior_intervention(base, (prior, prior), seed=3)
    assert len(recipe.selected) == 1
    assert recipe.selected[0] in (0, 1)
    assert recipe.runtime.base == base
    assert recipe.runtime.mode == "population"
    change = recipe.runtime.interventions[0]
    assert isinstance(change, p.SoftIntervention)
    assert change.function != base.nodes[change.node].function
    assert change.exogenous is None
    assert change.noise_scale is None
    reopened = p.recipe_from_dict(asdict(recipe))
    actual = p.generate_task(recipe, seed=11, task_id=13)
    expected = p.generate_task(reopened, seed=11, task_id=13)
    assert actual.recipe_json == expected.recipe_json
    assert torch.equal(actual.inputs, expected.inputs)
    assert torch.equal(actual.targets, expected.targets)


def test_public_inspection_rejects_tampered_schema():
    from dataclasses import replace

    import pytest

    prior = p.JointFunctionPrior(functions="lin", matrix=p.JointMatrixPrior(families=("gaussian",)))
    recipe = p.sample_full_hyperprior_intervention(graph(), (prior, prior), seed=3)
    task = p.generate_task(recipe, seed=11, task_id=13)
    assert p.explain_generation(task, [15, 0, 15])["rows"] == [15, 0, 15]
    with pytest.raises(ValueError, match="semantic"):
        p.explain_generation(replace(task, feature_schema=(p.TrainingFeature("continuous"),)), [0])


def test_soft_redraw_can_change_architecture_and_activation_not_only_weights():
    from dataclasses import replace

    base = graph()
    base = replace(
        base,
        nodes=tuple(
            replace(node, function=p.FrozenMLPFunction((p.FrozenLinearFunction(((1.0,),)),)))
            if i < 2
            else node
            for i, node in enumerate(base.nodes)
        ),
    )
    prior = p.JointFunctionPrior(
        functions="mlp",
        matrix=p.JointMatrixPrior(families=("gaussian",), simple_families=("gaussian",)),
    )
    shapes: set[tuple[tuple[tuple[int, int], ...], bool, bool]] = set()
    for seed in (0, 1, 2, 3):
        recipe = p.sample_full_hyperprior_intervention(base, (prior, prior), seed=seed)
        changed = recipe.realizations[0].function
        assert isinstance(changed, p.FrozenMLPFunction)
        shapes.add(
            (
                tuple((layer.input_width, layer.output_width) for layer in changed.linears),
                changed.start_activation,
                changed.end_activation,
            )
        )
        assert recipe.runtime.base == base
        assert p.recipe_from_dict(asdict(recipe)) == recipe
    assert len(shapes) > 1
    assert any(shape != (((1, 1),), False, False) for shape in shapes)


def test_fresh_constructor_saved_online_and_resume(tmp_path: Path):
    import json

    from r0.modules import generation as g

    base = graph()
    prior = p.JointFunctionPrior(functions="lin", matrix=p.JointMatrixPrior(families=("gaussian",)))
    construction = g.GraphConstruction(
        json.dumps(
            {
                "topology": "full-hyperprior-intervention",
                "base": asdict(base),
                "priors": [asdict(prior), asdict(prior)],
                "calibration_rows": 16,
            }
        ),
        31,
    )
    request = g.RunRequest(
        base.task, seed=41, count=2, max_seconds=60, max_bytes=8_000_000, construction=construction
    )
    result = g.run_generation(request, tmp_path)
    assert result.completed == 2
    assert result.failed == 0
    saved = [task for path in sorted(tmp_path.rglob("*.zip")) for task in g.load_group(path)]
    assert len(saved) == 2
    with g.OnlineDatasetStream(request) as stream:
        for item, expected in zip(stream, saved, strict=True):
            assert item.task.recipe_json == expected.recipe_json
            assert torch.equal(item.task.inputs, expected.inputs)
            p.explain_generation(item.task, [0])
            stream.acknowledge(item.task_id, used_for_training=False)
    assert (
        json.loads(saved[0].recipe_json)["recipe"]["seed"]
        != json.loads(saved[1].recipe_json)["recipe"]["seed"]
    )
    assert g.run_generation(request, tmp_path).attempted == 0


def test_source_identity_and_population_do_not_depend_on_context_split():
    from dataclasses import replace

    base = graph()
    prior = p.JointFunctionPrior(functions="lin", matrix=p.JointMatrixPrior(families=("gaussian",)))
    first = p.sample_full_hyperprior_intervention(base, (prior, prior), seed=3)
    second = p.sample_full_hyperprior_intervention(
        replace(base, task=replace(base.task, context_rows=5, split=9)), (prior, prior), seed=3
    )
    a = p.generate_task(first, seed=11, task_id=13)
    b = p.generate_task(second, seed=11, task_id=13)
    assert torch.equal(a.inputs, b.inputs)
    assert torch.equal(a.targets, b.targets)
    assert a.source_task_id == b.source_task_id
    assert a.episode_id != b.episode_id


def test_two_selected_hidden_nodes_can_have_different_full_family_priors():
    from dataclasses import replace

    base = graph()
    linear = p.FrozenLinearFunction(((1.0,),))
    mlp = p.FrozenMLPFunction((linear,))
    nodes = tuple(
        p.FunctionalCausalNode((), mlp if i % 2 else linear, p.JointRootBase("gaussian", 1))
        for i in range(21)
    )
    base = replace(base, nodes=(*nodes, p.FunctionalCausalNode((0,), linear)), target=((21, 0),))
    priors = tuple(
        p.JointFunctionPrior(
            functions="mlp" if i % 2 else "lin",
            matrix=p.JointMatrixPrior(families=("gaussian",), simple_families=("gaussian",)),
        )
        for i in range(21)
    )
    recipe = p.sample_full_hyperprior_intervention(base, priors, seed=0)
    assert recipe.selected == (15, 10)
    assert {realization.plan.family for realization in recipe.realizations} == {"mlp", "lin"}
    assert p.recipe_from_dict(asdict(recipe)) == recipe


def test_full_hyperprior_refuses_changed_family_and_forged_receipt():
    import copy

    import pytest

    prior = p.JointFunctionPrior(functions="lin", matrix=p.JointMatrixPrior(families=("gaussian",)))
    with pytest.raises(ValueError, match="family"):
        p.sample_full_hyperprior_intervention(
            graph(), (prior, p.JointFunctionPrior(functions="gp")), seed=3
        )
    recipe = p.sample_full_hyperprior_intervention(graph(), (prior, prior), seed=3)
    for key, value in (("seed", True), ("selected", (2,)), ("calibration_law", "query-derived")):
        raw = copy.deepcopy(asdict(recipe))
        raw[key] = value
        with pytest.raises(ValueError, match="full hyperprior"):
            p.recipe_from_dict(raw)
    raw = copy.deepcopy(asdict(recipe))
    raw["realizations"][0]["function"]["matrix"] = ((999.0,),)
    with pytest.raises(ValueError, match="function|matrix|realization"):
        p.recipe_from_dict(raw)


def test_coherent_replacement_from_another_seed_is_not_valid_custody():
    from dataclasses import replace

    import pytest

    prior = p.JointFunctionPrior(functions="lin", matrix=p.JointMatrixPrior(families=("gaussian",)))
    first = p.sample_full_hyperprior_intervention(graph(), (prior, prior), seed=3)
    other = p.sample_full_hyperprior_intervention(graph(), (prior, prior), seed=4)
    assert first.selected == other.selected
    assert first.realizations[0].plan == other.realizations[0].plan
    with pytest.raises(ValueError, match="raw|primitive"):
        replace(first, realizations=other.realizations, raw=other.raw)


def test_fresh_constructor_keeps_source_identity_when_only_split_changes():
    import json
    from dataclasses import replace

    from r0.modules import generation as g

    base = graph()
    prior = p.JointFunctionPrior(functions="lin", matrix=p.JointMatrixPrior(families=("gaussian",)))
    sources: list[p.TrainingTask] = []
    for context_rows, split in ((8, 0), (5, 9)):
        changed = replace(base, task=replace(base.task, context_rows=context_rows, split=split))
        constructor = g.GraphConstruction(
            json.dumps(
                {
                    "topology": "full-hyperprior-intervention",
                    "base": asdict(changed),
                    "priors": [asdict(prior), asdict(prior)],
                    "calibration_rows": 16,
                }
            ),
            31,
        )
        recipe = constructor.build(p.CausalLimits(), episode_seed=11, task_id=13)
        sources.append(p.generate_task(recipe, seed=11, task_id=13))
    assert sources[0].source_task_id == sources[1].source_task_id
    assert sources[0].episode_id != sources[1].episode_id
    assert torch.equal(sources[0].inputs, sources[1].inputs)
    assert torch.equal(sources[0].targets, sources[1].targets)


def test_full_receipt_budget_refuses_instead_of_shrinking_the_prior():
    from dataclasses import replace

    import pytest

    base = graph()
    limited = replace(base, limits=replace(base.limits, parameters=200))
    prior = p.JointFunctionPrior(functions="lin", matrix=p.JointMatrixPrior(families=("gaussian",)))
    for seed in (0, 1):
        with pytest.raises(ValueError, match="limit|budget|exceeds"):
            p.sample_full_hyperprior_intervention(limited, (prior, prior), seed=seed)


def test_inspection_rejects_dtype_alias_and_accepts_historical_execution():
    import json
    from dataclasses import replace

    import pytest

    prior = p.JointFunctionPrior(functions="lin", matrix=p.JointMatrixPrior(families=("gaussian",)))
    recipe = p.sample_full_hyperprior_intervention(graph(), (prior, prior), seed=3)
    task = p.generate_task(recipe, seed=7, task_id=11)
    with pytest.raises(ValueError, match="semantic|provenance"):
        p.explain_generation(replace(task, context_indices=task.context_indices.double()), [0])
    record = json.loads(task.recipe_json)
    record["execution"]["python"] = "historical-version"
    record["execution"]["cpu_threads"] = 2
    p.explain_generation(replace(task, recipe_json=json.dumps(record)), [0])
