"""Independent tiny geometry oracles for frozen source-variable diversity selection."""

from dataclasses import asdict, replace

import pytest
import torch

from r0.modules import priors as p
from r0.modules.priors.lib import diverse_observation as implementation
from r0.modules.priors.lib.diverse_observation import diverse_observation_with_task


@pytest.mark.parametrize(("method", "expected"), [("farthest-point", (0, 3)), ("kmeans", (0, 2))])
def test_two_cluster_hand_distance_oracle(method: str, expected: tuple[int, ...]):
    # Four points (0,0), (1,0), (9,0), (10,0). Farthest endpoints are 0/3;
    # Lloyd centers are (.5,0)/(9.5,0), nearest representatives tie to 0/2.
    plan = p.DiversitySelectionPlan(
        method=method, scaling="raw", calibration_rows=2, initialization="lowest-first-farthest"
    )
    selected = p.select_diverse_columns(
        ((0.0, 1.0, 9.0, 10.0), (0.0, 0.0, 0.0, 0.0)), 2, plan, seed=7, kinds=("continuous",) * 4
    )
    assert selected.indices == expected
    if method == "kmeans":
        assert selected.centers == ((0.5, 0.0), (9.5, 0.0))
        assert selected.iterations == 2


@pytest.mark.parametrize("method", ["farthest-point", "kmeans"])
def test_empty_cluster_constant_ties_preserve_distinct_indices(method: str):
    plan = p.DiversitySelectionPlan(
        method=method, calibration_rows=2, initialization="lowest-first-farthest"
    )
    selected = p.select_diverse_columns(
        ((2.0, 2.0, 2.0), (2.0, 2.0, 2.0)), 3, plan, seed=0, kinds=("continuous",) * 3
    )
    assert selected.indices == (0, 1, 2)
    assert selected.scales == (1.0, 1.0, 1.0)
    with pytest.raises(ValueError, match="categorical"):
        p.select_diverse_columns(
            ((0.0, 1.0), (1.0, 0.0)), 2, plan, seed=0, kinds=("continuous", "categorical")
        )


def network() -> p.NetworkRecipe:
    task = p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2)
    first = p.NetworkBlock(
        (0,), (p.NetworkAffine(((1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, -1.0)), (0.0,) * 4),)
    )
    last = p.NetworkBlock((1,), (p.NetworkAffine(((1.0, 1.0, 1.0, 1.0),), (0.0,)),))
    return p.NetworkRecipe(task, p.FrozenNetworkFunction(2, (first, last)))


@pytest.mark.parametrize("method", ["farthest-point", "kmeans"])
def test_network_saved_selection_query_invariance_and_inspection(method: str):
    source = network()
    request = p.NetworkObservationRequest(
        source, 2, profile="r0-propagated-block-v1", selection="unrestricted", target="internal"
    )
    graph = p.select_diverse_network_observations(
        request, source.task, p.DiversitySelectionPlan(method=method, calibration_rows=16), seed=17
    )
    assert len(set(graph.selection.indices)) == 3
    assert not set(graph.runtime.observed).intersection(graph.runtime.target)
    reopened = p.recipe_from_dict(asdict(graph))
    assert reopened == graph
    more_query = diverse_observation_with_task(graph, replace(graph.task, rows=37))
    assert more_query.calibration == graph.calibration
    assert more_query.selection == graph.selection
    task = p.generate_task(graph, seed=9, task_id=2)
    replay = p.generate_task(reopened, seed=9, task_id=2)
    assert torch.equal(task.inputs, replay.inputs)
    trace = p.explain_generation(task, (0, 2))
    assert trace["selection_calibration"] == "independent-synthetic-fixed"
    assert tuple(trace["diversity_selection"]["indices"]) == graph.selection.indices
    changed = tuple(tuple(v + 1 for v in row) for row in graph.calibration)
    with pytest.raises(ValueError, match="calibration"):
        replace(graph, calibration=changed)
    assert isinstance(graph.selection, p.DiversitySelection)
    with pytest.raises(ValueError, match="selected channels"):
        replace(
            graph, selection=replace(graph.selection, iterations=float(graph.selection.iterations))
        )  # type: ignore[arg-type]


def test_public_paired_adapter_keeps_selection_and_generation_does_not_select(
    monkeypatch: pytest.MonkeyPatch,
):
    source = network()
    request = p.NetworkObservationRequest(
        source, 2, profile="r0-propagated-block-v1", selection="unrestricted", target="internal"
    )
    graph = p.select_diverse_network_observations(
        request,
        source.task,
        p.DiversitySelectionPlan(method="kmeans", calibration_rows=16),
        seed=17,
    )
    paired = p.paired_recipe(graph, intervention="noise", value=0.2)
    assert isinstance(paired, p.DiverseObservationRecipe)
    assert paired.selection == graph.selection
    assert paired.calibration == graph.calibration
    assert p.recipe_from_dict(asdict(paired)) == paired

    def forbidden(*args: object, **kwargs: object):
        raise AssertionError("generation attempted fresh selection")

    monkeypatch.setattr(implementation, "select_diverse_columns", forbidden)
    p.generate_task(paired, seed=9, task_id=2)
