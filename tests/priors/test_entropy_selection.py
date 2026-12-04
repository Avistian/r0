"""Independent tiny spacing oracle for explicit entropy-ranked variable selection."""

import math

import pytest

from r0.modules import priors as p


def test_entropy_ranking_matches_uniform_spacing_and_preserves_constant_candidates():
    # Four unit-spaced points have every first-neighbour radius one. The
    # one-dimensional KL estimate is H_3 + log(2); doubling spacing adds log(2).
    plan = p.EntropySelectionPlan(neighbors=1, scaling="raw", calibration_rows=4)
    selected = p.select_diverse_columns(
        ((0.0, 0.0, 7.0), (1.0, 2.0, 7.0), (2.0, 4.0, 7.0), (3.0, 6.0, 7.0)),
        3,
        plan,
        seed=7,
        kinds=("continuous",) * 3,
    )
    assert selected.indices == (1, 0, 2)
    assert selected.entropies[:2] == pytest.approx((11 / 6 + math.log(2), 11 / 6 + math.log(4)))
    assert selected.entropies[2] is None
    assert selected.zero_radius_counts == (0, 0, 4)


def test_entropy_network_selection_survives_decode_query_change_and_score_tampering():
    from dataclasses import asdict, replace

    from test_diversity_selection import network

    source = network()
    request = p.NetworkObservationRequest(
        source, 2, profile="r0-propagated-block-v1", selection="unrestricted", target="internal"
    )
    graph = p.select_diverse_network_observations(
        request, source.task, p.EntropySelectionPlan(neighbors=2, calibration_rows=16), seed=17
    )
    assert p.recipe_from_dict(asdict(graph)) == graph
    paired = p.paired_recipe(graph, intervention="noise", value=0.2)
    assert isinstance(paired, p.DiverseObservationRecipe)
    assert paired.selection == graph.selection
    assert paired.calibration == graph.calibration
    assert isinstance(graph.selection, p.EntropySelection)
    values = tuple(0.0 if value is None else value + 1 for value in graph.selection.entropies)
    with pytest.raises(ValueError, match="selected channels"):
        replace(graph, selection=replace(graph.selection, entropies=values))
    larger = replace(source, task=replace(source.task, rows=37))
    more_query = p.select_diverse_network_observations(
        replace(request, source=larger), larger.task, graph.plan, seed=17
    )
    assert more_query.calibration == graph.calibration
    assert more_query.selection == graph.selection
    generated = p.generate_task(graph, seed=9, task_id=2)
    trace = p.explain_generation(generated, (0, 2))
    assert trace["selection_calibration"] == "independent-synthetic-fixed"
    assert tuple(trace["diversity_selection"]["indices"]) == graph.selection.indices


@pytest.mark.parametrize("neighbors", [0, 4, True])
def test_entropy_neighbor_count_requires_a_real_admitted_order(neighbors: int):
    with pytest.raises(ValueError, match="entropy"):
        p.EntropySelectionPlan(neighbors=neighbors, calibration_rows=4)


def test_entropy_ties_are_stable_and_native_category_codes_are_refused():
    plan = p.EntropySelectionPlan(neighbors=1, calibration_rows=4)
    values = ((0.0, 0.0), (1.0, 1.0), (2.0, 2.0), (3.0, 3.0))
    assert p.select_diverse_columns(values, 2, plan, seed=3, kinds=("continuous",) * 2).indices == (
        0,
        1,
    )
    with pytest.raises(ValueError, match="categorical"):
        p.select_diverse_columns(values, 1, plan, seed=3, kinds=("continuous", "categorical"))
    with pytest.raises(ValueError, match="entropy distances"):
        p.select_diverse_columns(
            ((-1e308,), (0.0,), (1e308,), (1.0,)), 1, plan, seed=3, kinds=("continuous",)
        )
    with pytest.raises(ValueError, match="entropy scaling"):
        p.select_diverse_columns(
            ((-1e200,), (0.0,), (1e200,), (1.0,)),
            1,
            p.EntropySelectionPlan(neighbors=1, calibration_rows=4, scaling="standardize"),
            seed=3,
            kinds=("continuous",),
        )
