"""Kumo stage-specific argmax is a retained softmax converter construction choice."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from r0.modules import priors as p


@pytest.mark.parametrize("stage", [1, 2, 3])
def test_kumo_gate_matches_retained_uniform_and_stage(stage: int) -> None:
    prior = p.kumo_categorical_converter_prior(
        p.CategoricalConverterPrior(modes=("softmax_id",)), stage=stage
    )
    observed: set[bool] = set()
    for seed in range(24):
        context = p.JointSamplingContext(np.random.default_rng(seed), mode="local")
        plan = p.sample_categorical_converter(
            context, "capture", vocabulary=("a", "b"), calibration_rows=4, prior=prior
        )
        record = context.freeze()
        plan.validate(record)
        gates = [e for e in record.events if e.role == "argmax_gate"]
        active = plan.version == "independent-category-kumo-argmax-plan-v1"
        observed.add(active)
        if stage == 1:
            assert not gates
            assert not active
        else:
            assert len(gates) == 1
            draw = next(
                d
                for d in record.numerical.draws
                if d.request.name == f"kumo_argmax_gate_stage{stage}_v1"
            )
            assert active == (draw.values[0] < 0.15)
        if stage in (2, 3):
            wrong = replace(
                plan,
                version="independent-category-converter-plan-v1"
                if active
                else "independent-category-kumo-argmax-plan-v1",
            )
            with pytest.raises(ValueError, match="retained gate"):
                wrong.validate(record)
    assert observed == ({False} if stage == 1 else {False, True})


@pytest.mark.parametrize("mode", ["softmax_id", "softmax_disc", "softmax_int"])
def test_argmax_converter_literal_scores_probabilities_and_no_uniform(mode: str) -> None:
    converter = p.CategoricalConverter(
        "category",
        0,
        3,
        ("a", "b", "c"),
        mode,
        ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (2.0, 2.0, 2.0)),
        mean=(0.0, 0.0, 0.0),
        scale=(1.0, 1.0, 1.0),
        bias=(0.0, 1.0, -1.0),
        factor=2.0,
        version="categorical-converter-source-argmax-v1",
    )
    values = torch.tensor([[1.0, 0.0, 2.0], [1.0, 0.5, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float64)
    emitted = converter.apply(values)
    expected_scores = 2 * values + values.new_tensor([0.0, 1.0, -1.0])
    wanted = expected_scores.argmax(dim=1)
    assert torch.equal(emitted.categories, wanted)
    assert torch.equal(
        emitted.probabilities, torch.nn.functional.one_hot(wanted, 3).to(values.dtype)
    )
    expected_state = (
        values if mode.endswith("_id") else values.new_tensor(converter.representatives)[wanted]
    )
    if mode.endswith("_int"):
        expected_state = wanted[:, None].expand(-1, 3).to(values.dtype)
    assert torch.equal(emitted.state, expected_state)
    assert not converter.uses_uniforms
    with pytest.raises(ValueError, match="uniform"):
        converter.apply(values, uniforms=torch.zeros(3, dtype=torch.float64))
    with pytest.raises(ValueError, match="softmax"):
        replace(converter, mode="neighbor_id")


@pytest.mark.parametrize("classes", [2, 3])
def test_actual_argmax_target_matches_observed_root_and_archive_online(
    classes: int, tmp_path: Path
) -> None:
    from r0.modules import generation as g

    converter = p.CategoricalConverter(
        "target",
        0,
        classes,
        tuple(str(i) for i in range(classes)),
        "softmax_id",
        tuple(tuple(float(i == j) for j in range(classes)) for i in range(classes)),
        mean=(0.0,) * classes,
        scale=(1.0,) * classes,
        bias=tuple(0.3 * i for i in range(classes)),
        factor=2.0,
        version="categorical-converter-source-argmax-v1",
    )
    root = p.ConvertedCausalNode(
        p.FunctionalCausalNode(
            (),
            p.FrozenLinearFunction(tuple((float(i + 1),) for i in range(classes)) + ((1.0,),)),
            p.JointRootBase("gaussian", 1),
        ),
        (converter,),
    )
    recipe = p.ConvertedCausalRecipe(
        p.LinearRecipe(
            rows=16,
            context_rows=8,
            features=1,
            signal_features=1,
            active_features=1,
            task_type="binary" if classes == 2 else "multiclass",
            classes=classes,
        ),
        (root,),
        (p.ConvertedReadout(0, channel=classes),),
        p.ConvertedReadout(0, capture="target"),
    )
    run = g.RunRequest(recipe, seed=7, count=1, group_size=1, max_seconds=60, max_bytes=10_000_000)
    result = g.run_generation(run, tmp_path)
    assert result.completed == 1
    saved = next(iter(g.load_group(next(tmp_path.rglob("data-*.zip")))))
    x = saved.inputs[:, 0]
    scores = 2 * x[:, None] * torch.arange(1, classes + 1, dtype=x.dtype) + x.new_tensor(
        converter.bias
    )
    assert torch.equal(saved.targets, scores.argmax(dim=1))
    assert saved.probabilities is not None
    assert torch.equal(
        saved.probabilities,
        torch.nn.functional.one_hot(saved.targets.to(torch.int64), classes).to(x.dtype),
    )
    assert p.explain_generation(saved, [0, 15])["family"] == "converted_causal"
    with g.OnlineDatasetStream(run) as stream:
        item = next(stream)
        assert torch.equal(saved.inputs, item.task.inputs)
        assert torch.equal(saved.targets, item.task.targets)
        assert saved.recipe_json == item.task.recipe_json
        stream.acknowledge(item.task_id, used_for_training=False)
    assert g.run_generation(run, tmp_path).attempted == 0


def test_argmax_capture_intervention_has_no_phantom_emission_uniform() -> None:
    converter = p.CategoricalConverter(
        "kind",
        0,
        2,
        ("a", "b"),
        "softmax_disc",
        ((-2.0, -3.0), (4.0, 5.0)),
        mean=(0.0, 0.0),
        scale=(1.0, 1.0),
        bias=(0.0, 0.0),
        version="categorical-converter-source-argmax-v1",
    )
    root = p.ConvertedCausalNode(
        p.FunctionalCausalNode(
            (), p.FrozenLinearFunction(((1.0,), (-1.0,))), p.JointRootBase("gaussian", 1)
        ),
        (converter,),
    )
    child = p.ConvertedCausalNode(
        p.FunctionalCausalNode((0,), p.FrozenLinearFunction(((2.0, 1.0),)))
    )
    recipe = p.ConvertedCausalRecipe(
        p.LinearRecipe(rows=16, context_rows=8, features=1, signal_features=1, active_features=1),
        (root, child),
        (p.ConvertedReadout(0, capture="kind"),),
        p.ConvertedReadout(1, channel=0),
    )
    pair = p.generate_causal_pair(
        recipe, interventions=(p.ConverterHardIntervention(0, "kind", "b"),), seed=23, task_id=5
    )
    assert torch.equal(pair.before.targets, pair.after.targets)
    trace = p.explain_generation(pair.after, [0, 15])
    seen: set[str] = set()
    for node in trace["nodes"]:
        assert set(node["parents"]).issubset(seen)
        seen.add(node["id"])
    assert not any("uniform:" in key for key in seen)
