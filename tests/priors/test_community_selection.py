"""Community choices use declared calibration geometry and preserve isolated channels."""

from pathlib import Path

import pytest

from r0.modules import priors as p

VALUES = (
    (1.0, 1.0, 1.0, 1.0, 7.0),
    (-1.0, -1.0, 1.0, 1.0, 7.0),
    (1.0, 1.0, -1.0, -1.0, 7.0),
    (-1.0, -1.0, -1.0, -1.0, 7.0),
)


def test_louvain_selects_across_two_independent_pairs_and_constant():
    plan = p.CommunitySelectionPlan(method="louvain", calibration_rows=4, resolution=0.5)
    result = p.select_diverse_columns(VALUES, 4, plan, seed=3, kinds=("continuous",) * 5)
    assert result.communities == ((0, 1), (2, 3), (4,))
    assert result.indices == (0, 2, 4, 1)
    assert result.quality == pytest.approx(1.0)
    assert result.adjacency == (
        (0.0, 1.0, 0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0, 0.0, 0.0),
        (0.0, 0.0, 0.0, 0.0, 0.0),
    )


def test_leiden_refines_and_aggregates_without_merging_independent_pairs():
    plan = p.CommunitySelectionPlan(method="leiden", calibration_rows=4, resolution=0.5)
    result = p.select_diverse_columns(VALUES, 4, plan, seed=3, kinds=("continuous",) * 5)
    assert result.communities == ((0, 1), (2, 3), (4,))
    assert result.indices == (0, 2, 4, 1)
    assert result.quality == pytest.approx(1.0)
    assert result.refinements
    assert result == p.select_diverse_columns(VALUES, 4, plan, seed=3, kinds=("continuous",) * 5)


def test_community_network_selection_replays_and_keeps_query_rows_out():
    from dataclasses import asdict, replace

    from test_diversity_selection import network

    source = network()
    request = p.NetworkObservationRequest(
        source, 2, profile="r0-propagated-block-v1", selection="unrestricted", target="internal"
    )
    graph = p.select_diverse_network_observations(
        request,
        source.task,
        p.CommunitySelectionPlan(method="leiden", calibration_rows=16),
        seed=17,
    )
    assert p.recipe_from_dict(asdict(graph)) == graph
    more = replace(source, task=replace(source.task, rows=37))
    second = p.select_diverse_network_observations(
        replace(request, source=more), more.task, graph.plan, seed=17
    )
    assert second.selection == graph.selection
    assert second.calibration == graph.calibration
    assert isinstance(graph.selection, p.CommunitySelection)
    with pytest.raises(ValueError, match="selected channels"):
        replace(graph, selection=replace(graph.selection, quality=graph.selection.quality + 1))


def test_community_public_config_saved_and_online_identity(tmp_path: Path):
    import json
    from dataclasses import asdict
    from pathlib import Path

    import torch

    from r0.modules import generation as g

    data = json.loads(Path("configs/generation/entropy-observations-cpu.json").read_text())
    controls = json.loads(data["construction"]["controls_json"])
    controls["selector"] = asdict(p.CommunitySelectionPlan(method="leiden", calibration_rows=16))
    data["construction"]["controls_json"] = json.dumps(controls)
    data["count"] = 1
    config = tmp_path / "config.json"
    config.write_text(json.dumps(data))
    request = g.load_request(config)
    saved = g.run_generation(request, tmp_path / "saved")
    assert saved.completed == 1
    assert saved.failed == 0
    archived = next(g.load_group(next((tmp_path / "saved").rglob("data-*.zip"))))
    with g.OnlineDatasetStream(request, workers=1) as stream:
        item = next(stream)
        assert torch.equal(item.task.inputs, archived.inputs)
        assert torch.equal(item.task.targets, archived.targets)
        assert item.task.recipe_json == archived.recipe_json
        stream.acknowledge(item.task_id, used_for_training=False)
        assert stream.state_dict()["trained"] == 0
    assert g.run_generation(request, tmp_path / "saved").attempted == 0


def test_leiden_refines_a_greedy_trap_without_claiming_global_optimality():
    import numpy as np

    # Traag et al. Appendix C.2: CPM resolution 1, greedy value14, optimum15.
    # Scale both weights/resolution by .1 to realize a correlation matrix.
    edges = [(0, 1, 3)] + [(a, b, 3) for c in ((2, 3, 4), (5, 6, 7)) for a in c for b in c if a < b]
    edges += [(0, i, 1.5) for i in (2, 3, 4)] + [(1, i, 1.5) for i in (5, 6, 7)]
    adjacency = np.zeros((8, 8))
    for i, j, weight in edges:
        adjacency[i, j] = adjacency[j, i] = weight
    factor = np.linalg.cholesky(np.eye(8) + 0.1 * adjacency)
    values = tuple(tuple(map(float, row)) for row in np.concatenate((factor.T, -factor.T)))
    result = p.select_diverse_columns(
        values,
        4,
        p.CommunitySelectionPlan(
            method="leiden",
            calibration_rows=16,
            resolution=0.1,
            edge_threshold=1e-12,
            temperature=1.0,
        ),
        seed=31,
        kinds=("continuous",) * 8,
    )
    assert result.communities == ((0, 1), (2, 3, 4), (5, 6, 7))
    assert result.quality == pytest.approx(1.4)
    assert result.refinements[0] != result.partitions[0]
    assert result.refinements[0] == ((0,), (1,), (2, 3, 4), (5,), (6, 7))


@pytest.mark.parametrize("method", ["louvain", "leiden"])
def test_community_caps_and_native_codes_refuse_without_partial_result(method: str):
    from dataclasses import replace

    plan = p.CommunitySelectionPlan(method=method, calibration_rows=4)
    with pytest.raises(ValueError, match="visit cap"):
        p.select_diverse_columns(
            VALUES, 2, replace(plan, max_visits=1), seed=3, kinds=("continuous",) * 5
        )
    with pytest.raises(ValueError, match="level cap"):
        p.select_diverse_columns(
            VALUES, 2, replace(plan, max_levels=1), seed=3, kinds=("continuous",) * 5
        )
    with pytest.raises(ValueError, match="native codes"):
        p.select_diverse_columns(
            VALUES, 2, plan, seed=3, kinds=("continuous",) * 4 + ("categorical",)
        )
    with pytest.raises(ValueError, match="nonfinite"):
        p.select_diverse_columns(
            ((-1e308,), (1e308,), (-1e308,), (1e308,)), 1, plan, seed=3, kinds=("continuous",)
        )
