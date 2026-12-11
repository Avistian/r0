"""Shared graph metadata preserves serialized budgets and replayed arrays."""

import cProfile
import hashlib
from dataclasses import replace

import numpy as np
import pytest

from r0.modules import priors as p


def test_shared_function_occurrences_keep_exact_public_admission_budget() -> None:
    function = p.FrozenLinearFunction(((1.0,),))
    graph = p.FunctionalCausalRecipe(
        task=p.LinearRecipe(
            rows=16, context_rows=8, features=1, signal_features=1, active_features=1
        ),
        nodes=(
            p.FunctionalCausalNode((), function, root=p.JointRootBase("gaussian", 1)),
            p.FunctionalCausalNode((0,), function),
        ),
        observed=((0, 0),),
        target=((1, 0),),
    )
    # Retained scalar-walk reference, HEAD 0600a10: aliases are serialized twice.
    assert graph.admit() == {
        "nodes": 2,
        "largest_node_channels": 1,
        "total_channels": 2,
        "parameters": 36,
        "estimated_analysis_bytes": 1024,
        "estimated_working_bytes": 18390,
    }
    copied = replace(
        graph, nodes=(graph.nodes[0], replace(graph.nodes[1], function=replace(function)))
    )
    assert copied.admit() == graph.admit()
    for limits, message in (
        (p.CausalLimits(parameters=1), "function metadata parameter or storage limit exceeded"),
        (p.CausalLimits(working_bytes=1), "function metadata parameter or storage limit exceeded"),
        (p.CausalLimits(parameters=35), "function metadata parameter or storage limit exceeded"),
        (
            p.CausalLimits(working_bytes=18389),
            "estimated functional graph working memory exceeds declared limit",
        ),
    ):
        with pytest.raises(ValueError, match=f"^{message}$"):
            replace(graph, limits=limits)
    assert graph.admit()["parameters"] == 36


def test_geometry_tree_cost_reuse_preserves_scalar_reference_arrays() -> None:
    functions = p.JointFunctionPrior(
        functions="tree", matrix=p.JointMatrixPrior(families=("gaussian",))
    )
    request = p.GeometryGraphRequest(
        topology=p.CauchyGraphPrior(nodes=3, offset=1000.0),
        task=p.LinearRecipe(
            rows=16, context_rows=8, features=2, signal_features=2, active_features=2
        ),
        subsample=False,
        width_prior=p.JointWidthPrior(low=1, high=3),
        calibration_rows=4,
        root_prior=p.JointRootPrior(families=("gaussian",), function=functions),
        function_prior=functions,
    )
    profile = cProfile.Profile()
    with profile:
        recipe = p.sample_geometry_graph(
            request,
            named_rng=np.random.default_rng(114),
            raw_rng=np.random.default_rng(115),
            calibration_rng=np.random.default_rng(116),
            fit_rng=np.random.default_rng(117),
        )
        task = p.generate_task(recipe, seed=19, task_id=7)
    digest = hashlib.sha256(
        task.inputs.numpy().tobytes() + task.targets.numpy().tobytes()
    ).hexdigest()
    # Independently captured with HEAD's original scalar metadata traversal.
    assert digest == "8a10f2c11463e18d118ca4a909b86f9cd7dfad4778671dec1bc23857d57170ea"
    visits = sum(
        stat.callcount
        for stat in profile.getstats()
        if not isinstance(stat.code, str)
        and stat.code.co_filename.endswith("/joint_function_admission.py")
        and stat.code.co_name == "visit"
    )
    assert visits < 200_000


def _typed_i2_request() -> p.I2TypedBatchRequest:
    function = p.JointFunctionPrior(functions="lin")
    proposals = p.I2GraphProposalRequest(
        min_nodes=2,
        max_nodes=2,
        offset=1e100,
        subsample=False,
        filter_unpredictable_graphs=True,
        proposal_limit=3,
    )
    converted = p.ConvertedGraphRequest(
        p.CauchyGraphPrior(2, proposals.offset),
        (("a", "b", "c"), ()),
        ("n", "y"),
        rows=256,
        context_rows=128,
        calibration_rows=256,
        subsample=False,
        width_prior=p.JointWidthPrior(1, 2),
        function_prior=function,
        root_prior=p.JointRootPrior(families=("gaussian",), function=function),
        pipeline_prior=p.JointPipelinePrior(),
        composition=p.ParentCompositionPrior(mode="aggregate", aggregation="sum"),
        converter_prior=p.CategoricalConverterPrior(
            modes=("neighbor_id",),
            function=function,
            embeddings=p.JointRootPrior(families=("gaussian",), function=function),
        ),
    )
    return p.I2TypedBatchRequest(p.I2ConvertedGeometryRequest(proposals, converted))


def _sample_typed_i2(request: p.I2TypedBatchRequest) -> p.SampledI2TypedBatch:
    streams = [np.random.default_rng(s) for s in (8, 2, 5, 6)]
    return p.sample_i2_typed_batch(
        request,
        seed=19,
        task_id=23,
        named_rng=streams[0],
        raw_rng=streams[1],
        calibration_rng=streams[2],
        fit_rng=streams[3],
    )


def test_i2_outer_cost_scope_preserves_custody_arrays_and_budget_failures() -> None:
    from dataclasses import asdict

    profile = cProfile.Profile()
    with profile:
        recipe = _sample_typed_i2(_typed_i2_request())
        task = p.generate_task(recipe, seed=19, task_id=23)
    assert (
        hashlib.sha256(task.inputs.numpy().tobytes() + task.targets.numpy().tobytes()).hexdigest()
        == "0fe36c3669a7121705de3a1950273422bb08090f63db5fa6bd1b4cda38397092"
    )
    archive = asdict(recipe)
    assert p.recipe_from_dict(archive) == recipe
    with pytest.raises(
        ValueError, match="function raw parameter or estimated storage limit exceeded"
    ):
        p.recipe_from_dict(archive, limits=replace(recipe.limits, parameters=1))
    archive["first"]["row_ids"] = ()
    with pytest.raises(ValueError, match="typed I2 frozen construction differs"):
        p.recipe_from_dict(archive)
    visits = sum(
        stat.callcount
        for stat in profile.getstats()
        if not isinstance(stat.code, str)
        and stat.code.co_filename.endswith("/joint_function_admission.py")
        and stat.code.co_name == "visit"
    )
    # Before the I2 outer scopes: 139,275 visits with existing graph cost reuse.
    assert visits < 100_000
