"""Metadata field names keep their charges without recursive scalar callbacks."""

import cProfile

from r0.modules import priors as p


def test_graph_field_accounting_retains_scalar_reference_budget() -> None:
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
    profile = cProfile.Profile()
    with profile:
        report = graph.admit()
    assert report == {
        "nodes": 2,
        "largest_node_channels": 1,
        "total_channels": 2,
        "parameters": 36,
        "estimated_analysis_bytes": 1024,
        "estimated_working_bytes": 18390,
    }
    visits = sum(
        stat.callcount
        for stat in profile.getstats()
        if not isinstance(stat.code, str)
        and stat.code.co_filename.endswith("/joint_function_admission.py")
        and stat.code.co_name == "visit"
    )
    # The retained scalar-field implementation used 134 callbacks for this graph.
    assert visits <= 100
