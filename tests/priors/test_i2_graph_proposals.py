"""Independent ancestry/source-law oracles and shared-scope continuation."""

import json
import math
from dataclasses import asdict, replace

import numpy as np
import pytest

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.generator_snapshot import snapshot_generator
from r0.modules.priors.lib.i2_graph_proposal_decoding import i2_graph_proposals_from_dict
from r0.modules.priors.lib.i2_graph_proposal_sampling import sample_i2_graph_proposals
from r0.modules.priors.lib.i2_graph_proposals import I2GraphProposalRequest, inclusive_ancestors
from r0.modules.priors.lib.joint_observation_plans import FeatureGroup
from r0.modules.priors.lib.parameter_preferences import NumericalDraw
from r0.modules.priors.lib.raw_draw_records import RawDrawLimits

ENGINES = ["PCG64", "PCG64DXSM", "Philox", "SFC64", "MT19937"]


@pytest.mark.parametrize(
    ("parents", "x", "y", "common"),
    [
        (((), (0,), (0,)), (1,), (2,), {0}),
        (((), (), (0, 1)), (0,), (1,), set[int]()),
        (((), (0,), (1,)), (0,), (2,), {0}),
        (((), (), ()), (1,), (1,), {1}),
        (((), (), ()), (0,), (2,), set[int]()),
        (((), (0,), (), (2,)), (1, 3), (2,), {2}),
    ],
)
def test_inclusive_ancestry_independent_walk(
    parents: tuple[tuple[int, ...], ...], x: tuple[int, ...], y: tuple[int, ...], common: set[int]
):
    def walk(nodes: tuple[int, ...]):
        visited: set[int] = set()
        pending = list(nodes)
        while pending:
            node = pending.pop()
            if node not in visited:
                visited.add(node)
                pending.extend(parents[node])
        return visited

    a, b = inclusive_ancestors(parents, x), inclusive_ancestors(parents, y)
    assert set(a) == walk(x)
    assert set(b) == walk(y)
    assert set(a) & set(b) == common


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("mode", ["meta", "local", "global"])
def test_node_law_and_shared_eligible_preference_direct_numpy(engine: str, mode: str):
    request = I2GraphProposalRequest(mode=mode)
    named = np.random.Generator(getattr(np.random, engine)(73))
    raw = np.random.Generator(getattr(np.random, engine)(19))
    oracle = np.random.Generator(getattr(np.random, engine)(73))
    preferences: dict[str, tuple[float, float]] = {}
    globals_: dict[str, float] = {}

    def unit(name: str) -> float:
        if mode == "meta":
            if name not in preferences:
                mean = float(oracle.random())
                concentration = math.exp(math.log(0.1) + float(oracle.random()) * math.log(100000))
                preferences[name] = mean, concentration
            mean, concentration = preferences[name]
            return float(oracle.beta(mean * concentration, (1 - mean) * concentration, size=1)[0])
        if mode == "global":
            if name not in globals_:
                globals_[name] = float(oracle.random())
            return globals_[name]
        return float(oracle.random())

    u = unit("n_nodes")
    nodes = min(32, max(2, math.floor(math.exp(math.log(2) + u * (math.log(33) - math.log(2))))))
    eligible = tuple(
        min(nodes, max(1, math.floor(1 + nodes * unit("n_feature_nodes")))) for _ in range(2)
    )
    record = sample_i2_graph_proposals(request, named_rng=named, raw_rng=raw)
    assert record.accepted
    assert len(record.proposals) == 1
    assert record.proposals[0].reason == "disabled"
    assert record.proposals[0].nodes == nodes
    assert record.proposals[0].observations.plan.eligible_counts == eligible
    assert record.final[0] == snapshot_generator(oracle) == snapshot_generator(named)
    decisions = record.registry.decisions.numerical
    assert [p.request.name for p in decisions.preferences] == ["n_nodes", "n_feature_nodes"]
    assert [d.preference for d in decisions.draws] == [0, 1, 1]
    # Continue the same cached hyperparameters into a hypothetical mechanism stage.
    context = record.continuation_context(named)
    with context.transaction("mechanism-test") as operation:
        continued = operation.numerical("nodes", request.node_request)
    next_u = unit("n_nodes")
    assert continued.units == (next_u,)
    assert snapshot_generator(named) == snapshot_generator(oracle)
    assert len(context.freeze().numerical.preferences) == 2
    payload = json.loads(json.dumps(asdict(record)))
    assert i2_graph_proposals_from_dict(payload) == record


def rejection_request(limit: int = 3):
    return I2GraphProposalRequest(
        min_nodes=2,
        max_nodes=2,
        groups=(FeatureGroup("x", 1), FeatureGroup("y", 1)),
        offset=-1e100,
        subsample=False,
        filter_unpredictable_graphs=True,
        proposal_limit=limit,
    )


def test_rejected_proposal_preserved_and_named_scope_continues():
    named, raw = np.random.default_rng(8), np.random.default_rng(2)
    record = sample_i2_graph_proposals(rejection_request(), named_rng=named, raw_rng=raw)
    assert record.accepted
    assert len(record.proposals) == 2
    first, second = record.proposals
    assert first.reason == "no-overlap"
    assert first.x_ancestors == (1,)
    assert first.y_ancestors == (0,)
    assert second.reason == "overlap"
    assert record.selected == second
    assert [d.preference for d in record.registry.decisions.numerical.draws] == [0, 0]
    assert len(record.registry.decisions.numerical.preferences) == 1
    payload = json.loads(json.dumps(asdict(record)))
    assert i2_graph_proposals_from_dict(payload) == record
    payload["proposals"][0]["reason"] = "overlap"
    with pytest.raises(ValueError, match="replay"):
        i2_graph_proposals_from_dict(payload)
    altered = replace(record, proposals=(replace(first, accepted=True), second))
    with pytest.raises(ValueError, match="replay"):
        altered.validate_replay()


def test_explicit_exhaustion_and_disabled_filter_keeps_same_candidate():
    request = rejection_request(1)
    result = sample_i2_graph_proposals(
        request, named_rng=np.random.default_rng(8), raw_rng=np.random.default_rng(2)
    )
    assert result.exhausted
    assert result.selected is None
    with pytest.raises(ValueError, match="exhausted"):
        result.continuation_context(result.final[0].restore())
    unchecked = sample_i2_graph_proposals(
        replace(request, filter_unpredictable_graphs=False),
        named_rng=np.random.default_rng(8),
        raw_rng=np.random.default_rng(2),
    )
    assert unchecked.accepted
    assert unchecked.proposals[0].topology == result.proposals[0].topology
    assert unchecked.proposals[0].observations == result.proposals[0].observations
    assert unchecked.final == result.final


@pytest.mark.parametrize("engine", ENGINES)
def test_budget_failure_rolls_back_both_streams(engine: str):
    named = np.random.Generator(getattr(np.random, engine)(8))
    raw = np.random.Generator(getattr(np.random, engine)(2))
    before = snapshot_generator(named), snapshot_generator(raw)
    for request in (
        replace(rejection_request(), limits=CausalLimits(parameters=1)),
        replace(rejection_request(), raw_limits=RawDrawLimits(numbers=1)),
        replace(rejection_request(), raw_limits=RawDrawLimits(draws=1)),
    ):
        with pytest.raises(ValueError, match="limit"):
            sample_i2_graph_proposals(request, named_rng=named, raw_rng=raw)
        assert (snapshot_generator(named), snapshot_generator(raw)) == before
    with pytest.raises(ValueError, match="limit"):
        sample_i2_graph_proposals(
            replace(rejection_request(), raw_limits=RawDrawLimits(draws=6)),
            named_rng=np.random.default_rng(8),
            raw_rng=np.random.default_rng(2),
        )


def test_node_endpoints_and_request_mutation():
    request = I2GraphProposalRequest()
    assert NumericalDraw(request.node_request, 0, (0.0,), (2,)).values == (2,)
    assert NumericalDraw(request.node_request, 0, (1.0,), (32,)).values == (32,)
    with pytest.raises(ValueError, match="realization"):
        NumericalDraw(request.node_request, 0, (1.0,), (33,))
    object.__setattr__(request, "filter_unpredictable_graphs", 1)
    with pytest.raises(ValueError, match="request"):
        sample_i2_graph_proposals(
            request, named_rng=np.random.default_rng(0), raw_rng=np.random.default_rng(1)
        )
    with pytest.raises(ValueError, match="DAG"):
        inclusive_ancestors(((1,), ()), (0,))


def test_accepted_tail_reuses_complete_registry_and_realizes_table(monkeypatch: pytest.MonkeyPatch):
    from r0.modules import priors as p
    from r0.modules.priors.lib.geometry_graph_request import GeometryGraphRequest
    from r0.modules.priors.lib.geometry_graph_sampling import materialize_geometry_tail
    from r0.modules.priors.lib.joint_function_prior import JointFunctionPrior
    from r0.modules.priors.lib.joint_root_plans import JointRootPrior
    from r0.modules.priors.lib.joint_width_plans import JointWidthPrior
    from r0.modules.priors.lib.linear import LinearRecipe

    named, raw = np.random.default_rng(8), np.random.default_rng(2)
    calibration, fit = np.random.default_rng(5), np.random.default_rng(6)
    initial = tuple(snapshot_generator(rng) for rng in (named, raw, calibration, fit))
    proposal = sample_i2_graph_proposals(rejection_request(), named_rng=named, raw_rng=raw)
    selected = proposal.selected
    assert selected is not None
    assert len(proposal.proposals) == 2
    function = JointFunctionPrior(functions="lin")
    request = GeometryGraphRequest(
        selected.topology.prior,
        LinearRecipe(rows=16, context_rows=8, features=1, signal_features=1, active_features=1),
        subsample=False,
        width_prior=JointWidthPrior(1, 2),
        calibration_rows=4,
        root_prior=JointRootPrior(families=("gaussian",), function=function),
        function_prior=function,
    )
    context = proposal.continuation_context(named)
    layout, widths, graph, pipelines = materialize_geometry_tail(
        request,
        selected.topology,
        selected.observations,
        context,
        {"named": named, "raw": raw, "calibration": calibration, "fit": fit},
        initial,
    )
    assert pipelines == ()
    assert layout.observations == selected.observations
    assert widths.converter_channels == layout.converter_channels
    prefix = proposal.registry.decisions
    decisions = graph.registry.decisions
    assert decisions.events[: len(prefix.events)] == prefix.events
    assert decisions.numerical.draws[: len(prefix.numerical.draws)] == prefix.numerical.draws
    assert (
        decisions.numerical.preferences[: len(prefix.numerical.preferences)]
        == prefix.numerical.preferences
    )
    assert (
        graph.registry.operations[: len(proposal.registry.operations)]
        == proposal.registry.operations
    )
    final = tuple(snapshot_generator(rng) for rng in (named, raw, calibration, fit))
    graph.validate_structure(initial, final)
    table = p.generate_task(graph.runtime, seed=11, task_id=12)
    assert table.inputs.shape == (16, 1)
    assert table.targets.shape == (16,)

    # Proposal replay must remain independent of mechanism construction.
    def forbidden(*args: object, **kwargs: object):
        raise AssertionError("mechanism fit during proposal replay")

    import r0.modules.priors.lib.joint_graph_materialization as materialization

    monkeypatch.setattr(materialization, "materialize_joint_graph", forbidden)
    assert i2_graph_proposals_from_dict(json.loads(json.dumps(asdict(proposal)))) == proposal
