"""Independent Pareto, structural-count, redundancy and receipt-custody checks."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch

from r0.modules import generation as g
from r0.modules import priors as p


def plan(count: int = 2) -> p.TaskDescriptorPlan:
    return p.TaskDescriptorPlan(
        count,
        ("subgraph-edge-density", "mean-absolute-feature-correlation"),
        ("maximize", "minimize"),
        (2.0, 1.0),
        (1.0, 1.0),
        16,
    )


def candidates() -> tuple[p.FunctionalCausalRecipe, ...]:
    controls = p.LinearRecipe(
        rows=16, context_rows=8, features=2, signal_features=2, active_features=2
    )
    root = p.FunctionalCausalNode(
        (), p.FrozenLinearFunction(((1.0, 0.0), (0.0, 1.0))), p.JointRootBase("gaussian", 2)
    )
    duplicate = p.FunctionalCausalNode((0,), p.FrozenLinearFunction(((1.0, 0.0), (1.0, 0.0))))
    target = p.FunctionalCausalNode((1,), p.FrozenLinearFunction(((1.0, 1.0),)))
    a = p.FunctionalCausalRecipe(controls, (root, duplicate, target), ((1, 0), (1, 1)), ((2, 0),))
    return a, replace(a, observed=((0, 0), (0, 1)))


def test_literal_tradeoff_fronts_weighting_and_stable_duplicates() -> None:
    descriptors = tuple(
        p.TaskDescriptor(str(i) * 64, v)
        for i, v in enumerate(
            (
                (1.0, 0.0, 1.0, 0.0),
                (0.0, 0.0, 0.0, 0.0),
                (0.5, 0.0, 0.5, 0.0),
                (0.2, 0.0, 0.8, 0.0),
                (1.0, 0.0, 1.0, 0.0),
            )
        )
    )
    result = p.select_task_descriptors(descriptors, plan(3))
    assert result.pareto_ranks == (0, 0, 0, 1, 0)
    assert result.weighted_scores == pytest.approx((1.0, 0.0, 0.5, -0.4, 1.0))
    assert result.indices == (0, 4, 2)
    assert result.ordered_indices == (0, 4, 2, 1, 3)
    with pytest.raises(ValueError, match="receipt"):
        replace(result, indices=(2, 0, 4))


def test_independent_graph_counts_and_scalar_redundancy_oracle() -> None:
    result = p.select_descriptor_tasks(candidates(), plan(), seed=71)
    duplicate, separate = result.measurements
    assert duplicate.ancestor_nodes == (0, 1, 2)
    assert duplicate.edge_count == 2
    assert duplicate.longest_path == 2
    assert duplicate.descriptor.values == pytest.approx((2 / 3, 1.0, 1.0, 0.0))
    rows = separate.calibration_features
    left, right = zip(*rows, strict=True)
    lm, rm = sum(left) / len(left), sum(right) / len(right)
    numerator = sum((x - lm) * (y - rm) for x, y in rows)
    denominator = (sum((x - lm) ** 2 for x in left) * sum((y - rm) ** 2 for y in right)) ** 0.5
    assert separate.descriptor.values[2] == pytest.approx(abs(numerator / denominator))
    assert result.selection.indices == (1, 0)
    assert tuple(row[0] for row in duplicate.calibration_features) == tuple(row[0] for row in rows)


def test_calibration_ignores_task_row_budget_and_receipt_detects_changes(tmp_path: Path) -> None:
    sources = candidates()
    result = p.select_descriptor_tasks(sources, plan(), seed=71)
    resized = tuple(replace(c, task=replace(c.task, rows=37)) for c in sources)
    other = p.select_descriptor_tasks(resized, plan(), seed=71)
    assert tuple(m.calibration_features for m in other.measurements) == tuple(
        m.calibration_features for m in result.measurements
    )
    assert other.selection.indices == result.selection.indices
    raw = json.loads(json.dumps(asdict(result)))
    assert p.measured_task_selection_from_dict(raw, sources) == result
    result.validate_replay(sources)
    raw["measurements"][0]["calibration_features"][0][0] += 1
    with pytest.raises(ValueError, match="differs"):
        p.measured_task_selection_from_dict(raw, sources)
    selected = sources[result.selection.indices[0]]
    task = p.generate_task(selected, seed=3, task_id=4)
    archive = tmp_path / "selected.zip"
    g.save_group(archive, [(4, task)], max_bytes=1024**2)
    loaded = next(g.load_group(archive))
    replay = p.generate_task(
        p.recipe_from_dict(json.loads(loaded.recipe_json)["recipe"]), seed=3, task_id=4
    )
    assert torch.equal(task.inputs, replay.inputs)
    assert torch.equal(task.targets, replay.targets)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("count", True),
        ("calibration_rows", 1),
        ("weights", (0.0, 1.0)),
        ("scales", (float("nan"), 1.0)),
        ("directions", ("guess", "minimize")),
    ],
)
def test_invalid_authored_objectives_refuse(field: str, value: object) -> None:
    with pytest.raises(ValueError, match="explicit bounded"):
        replace(plan(), **{field: value})


def test_no_episode_generation_and_aggregate_admission(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("episode/query labels must not enter descriptor selection")

    monkeypatch.setattr(p, "generate_task", forbidden)
    assert p.select_descriptor_tasks(candidates(), plan(), seed=0).selection.indices
    with pytest.raises(ValueError, match="bounded"):
        p.select_descriptor_tasks(candidates(), plan(), seed=True)
    with pytest.raises(ValueError, match="aggregate"):
        p.select_descriptor_tasks(candidates() * 32, replace(plan(), calibration_rows=1024), seed=0)


def test_constant_features_are_explicit_not_claimed_informative() -> None:
    source = candidates()[0]
    zero = p.FunctionalCausalNode((0,), p.FrozenLinearFunction(((0.0, 0.0), (0.0, 0.0))))
    source = replace(source, nodes=(source.nodes[0], zero, source.nodes[2]))
    result = p.select_descriptor_tasks((source,), replace(plan(1)), seed=0)
    measurement = result.measurements[0]
    assert measurement.constant_features == (0, 1)
    assert measurement.descriptor.values[2:] == (0.0, 1.0)
    assert measurement.feature_correlation == ((0.0, 0.0), (0.0, 0.0))


def test_explicit_weights_change_tradeoff_without_erasing_dominated_records() -> None:
    descriptors = (
        p.TaskDescriptor("a" * 64, (1.0, 0.0, 1.0, 0.0)),
        p.TaskDescriptor("b" * 64, (0.0, 0.0, 0.0, 0.0)),
    )
    first = p.select_task_descriptors(descriptors, plan(1))
    second = p.select_task_descriptors(descriptors, replace(plan(1), weights=(1.0, 2.0)))
    assert first.indices == (0,)
    assert second.indices == (1,)
    assert first.pareto_ranks == second.pareto_ranks == (0, 0)
    assert len(second.descriptors) == 2


def test_retained_correlation_and_parameter_caps_precede_evaluation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from r0.modules.priors.lib import task_descriptor_measurement as implementation

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("aggregate resource rejection must happen before calibration")

    width = 256
    matrix = tuple(tuple(float(i == j) for j in range(width)) for i in range(width))
    root = p.FunctionalCausalNode(
        (), p.FrozenLinearFunction(matrix), p.JointRootBase("gaussian", width)
    )
    target = p.FunctionalCausalNode(
        (), p.FrozenLinearFunction(((1.0,),)), p.JointRootBase("gaussian", 1)
    )
    controls = p.LinearRecipe(
        rows=16, context_rows=8, features=width, signal_features=width, active_features=width
    )
    source = p.FunctionalCausalRecipe(
        controls, (root, target), tuple((0, i) for i in range(width)), ((1, 0),)
    )
    monkeypatch.setattr(implementation, "evaluate_functional_prefix", forbidden)
    with pytest.raises(ValueError, match="aggregate"):
        p.select_descriptor_tasks((source,) * 5, replace(plan(), calibration_rows=2), seed=0)
    narrow = replace(
        source,
        task=replace(controls, features=2, signal_features=2, active_features=2),
        observed=((0, 0), (0, 1)),
    )
    with pytest.raises(ValueError, match="aggregate"):
        p.select_descriptor_tasks((narrow,) * 17, replace(plan(), calibration_rows=2), seed=0)
