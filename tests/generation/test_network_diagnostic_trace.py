"""Literal inactive and saturated channels remain visible in saved-task traces."""

from r0.modules import generation as g
from r0.modules import priors as p


def test_original_rows_disclose_relu_inactivity_and_tanh_saturation() -> None:
    task = p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2)
    function = p.FrozenNetworkFunction(
        2,
        (
            p.NetworkBlock(
                (0,),
                (
                    p.NetworkAffine(
                        ((0.0, 0.0),) * 3, (-1.0, 0.0, 20.0), activation=p.CausalActivation("relu")
                    ),
                ),
            ),
            p.NetworkBlock(
                (1,),
                (
                    p.NetworkAffine(
                        ((0.0, 0.0, 1.0),), (0.0,), activation=p.CausalActivation("tanh")
                    ),
                ),
            ),
        ),
    )
    run = g.RunRequest(
        p.NetworkRecipe(task, function), seed=3, count=1, max_seconds=30, max_bytes=8_000_000
    )
    with g.OnlineDatasetStream(run) as stream:
        generated = next(stream).task
    original = generated.recipe_json
    trace = p.explain_generation(generated, [9, 2, 9])
    nodes = {n["id"]: n for n in trace["nodes"]}
    relu = nodes["network-block-1-expert-0-activation"]["parameters"]["inspection_diagnostics"]
    assert relu["scope"] == "selected original rows only"
    assert relu["activation"]["rows"] == 3
    assert relu["activation"]["boundary_fraction"] == [1.0, 1.0, 0.0]
    assert relu["activation"]["flags"] == ["inactive_relu"]
    tanh = nodes["network-block-2-expert-0-activation"]["parameters"]["inspection_diagnostics"]
    assert tanh["activation"]["boundary_fraction"] == [1.0]
    assert tanh["activation"]["flags"] == ["saturated_activation"]
    assert trace["rows"] == [9, 2, 9]
    assert generated.recipe_json == original


def test_before_affine_diagnostic_uses_activation_input_channels() -> None:
    task = p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2)
    activation = p.CausalActivation("relu", (("input_scale", 0.0), ("input_shift", -1.0)))
    function = p.FrozenNetworkFunction(
        2,
        (
            p.NetworkBlock(
                (0,),
                (
                    p.NetworkAffine(
                        ((1.0, 1.0),), (20.0,), activation=activation, placement="before"
                    ),
                ),
            ),
        ),
    )
    generated = p.generate_task(p.NetworkRecipe(task, function), seed=3, task_id=0)
    trace = p.explain_generation(generated, [9, 2, 9])
    nodes = {n["id"]: n for n in trace["nodes"]}
    diagnostic = nodes["network-block-1-expert-0-activation"]["parameters"][
        "inspection_diagnostics"
    ]
    assert diagnostic["activation"]["boundary_fraction"] == [1.0, 1.0]
    assert diagnostic["activation"]["flags"] == ["constant_activation_transform", "inactive_relu"]
    assert nodes["network-block-1-expert-0-affine"]["values"] == [[20.0]] * 3
