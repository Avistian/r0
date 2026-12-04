"""Inspection must enforce the replayed semantic feature and task contracts."""

from dataclasses import replace

import pytest

from r0.modules import priors as p


def task() -> p.TrainingTask:
    controls = p.LinearRecipe(
        rows=16,
        context_rows=8,
        features=1,
        signal_features=1,
        active_features=1,
        task_type="binary",
        classes=2,
    )
    root = p.FunctionalCausalNode(
        (), p.FrozenLinearFunction(((0.0,), (1.0,))), root=p.JointRootBase("gaussian", 1)
    )
    source = p.FunctionalCausalRecipe(controls, (root,), ((0, 0),), ((0, 1),))
    return p.generate_task(
        p.ReweightedEnvironmentRecipe(
            source, p.EnvironmentWeightPlan(method="label", pool_rows=64)
        ),
        seed=7,
        task_id=2,
    )


@pytest.mark.parametrize("field", ["schema", "task_type"])
def test_public_inspection_refuses_changed_contract(field: str) -> None:
    original = task()
    p.explain_generation(original, [0])
    modified = (
        replace(original, feature_schema=(p.TrainingFeature("count"),))
        if field == "schema"
        else replace(original, task_type="regression")
    )
    with pytest.raises(ValueError, match="environment record or selected rows differ from replay"):
        p.explain_generation(modified, [0])
