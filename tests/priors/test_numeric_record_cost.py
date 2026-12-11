"""Numeric population provenance retains counts without recursive scalar walks."""

import cProfile

import numpy as np

from r0.modules import priors as p


def test_typed_population_records_avoid_recursive_leaf_work() -> None:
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
    request = p.I2TypedBatchRequest(p.I2ConvertedGeometryRequest(proposals, converted))
    streams = [np.random.default_rng(s) for s in (8, 2, 5, 6)]
    profile = cProfile.Profile()
    with profile:
        recipe = p.sample_i2_typed_batch(
            request,
            seed=19,
            task_id=23,
            named_rng=streams[0],
            raw_rng=streams[1],
            calibration_rng=streams[2],
            fit_rng=streams[3],
        )
        task = p.generate_task(recipe, seed=19, task_id=23)
    visits = sum(
        stat.callcount
        for stat in profile.getstats()
        if not isinstance(stat.code, str)
        and stat.code.co_filename.endswith("/joint_function_admission.py")
        and stat.code.co_name == "visit"
    )
    assert tuple(task.inputs.shape) == (256, 2)
    # Baseline: 300,658 visits. Retain at least a 20% reduction in this mixed record.
    assert visits < 240_000
