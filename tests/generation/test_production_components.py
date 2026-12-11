"""Production adaptations are explicit and preserve the original research catalog."""

from r0.modules import generation as g
from r0.modules import priors as p


def test_production_hyperprior_has_bounded_draws_and_preserves_catalog() -> None:
    original = g.dataset_family_components()
    production = g.production_family_components()
    assert production.keys() == original.keys()
    for key in original:
        assert production[key]["production_profile"] == "bounded-production-candidate-v2"
    entry = production["network/hyperprior"]
    controls = entry["mechanism"]["construction"]["controls"]["source"]["hyperprior"]
    old = original["network/hyperprior"]["mechanism"]["construction"]["controls"]["source"]
    assert old["hyperprior"]["width"]["family"] == "p1-paper-tnlu-v1"
    assert controls["width"]["family"] == "integer-uniform"
    assert controls["width"]["high"] <= controls["max_hidden_width"]
    request = g.dataset_family_request(
        task=p.LinearRecipe(),
        shape=p.TabICLShapeOptions(
            min_features=3,
            max_features=3,
            max_seq_len=16,
            min_train_size=0.5,
            max_train_size=0.5,
        ),
        mechanism=entry["mechanism"],
        seed=173,
        count=1,
        causal_limits=p.CausalLimits(**entry["causal_limits"]),
    )
    # The original seed/task 0 drew width 70 under a width-32 cap.
    first = g.generate_requested_task(request, 0)
    second = g.generate_requested_task(request, 0)
    assert first.training_eligible
    assert first.task.recipe_json == second.task.recipe_json
    assert first.task.source_task_id == second.task.source_task_id
