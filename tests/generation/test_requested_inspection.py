"""Request-bound inspection authenticates fresh network construction before tracing."""

import json
from dataclasses import asdict
from pathlib import Path

from r0.modules import generation as g
from r0.modules import priors as p


def request() -> g.RunRequest:
    task = p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2)
    source = g.GraphConstruction(
        json.dumps(
            {
                "topology": "network",
                "task": asdict(task),
                "network_prior": asdict(p.NetworkSamplingRequest(2, (3, 1), families=("dense",))),
            }
        ),
        42,
    )
    sequence = p.ObservationSequence(
        (
            p.MeasurementObservationStage(
                (p.MeasurementStage("gaussian-noise", (0,), parameters=(("scale", 0.2),)),)
            ),
        )
    )
    return g.RunRequest(
        task,
        construction=g.per_task_construction(source),
        seed=29,
        count=1,
        max_seconds=30,
        max_bytes=8_000_000,
        observation=g.OrderedObservationRequest.from_sequence(sequence, seed=42),
    )


def test_fresh_network_ordered_trace_keeps_original_identity_and_values() -> None:
    run = request()
    with g.OnlineDatasetStream(run) as stream:
        item = next(stream)
        task = item.task
        original = task.recipe_json
        trace = g.explain_requested_task(run, task, [7, 0, 7])
        assert trace["kind"] == "observation_sequence"
        assert trace["episode_id"] == task.episode_id
        assert trace["target_max_error"] == 0
        assert trace["signal_max_error"] == 0
        assert trace["nodes"][-1]["values"] == [
            [float(v) for v in task.inputs[i]] for i in [7, 0, 7]
        ]
        assert (
            trace["request_binding"]["construction_sampling"]
            == json.loads(original)["construction_sampling"]
        )
        assert task.recipe_json == original


def test_saved_and_cursor_resumed_networks_inspect_without_mutating_archives(
    tmp_path: Path,
) -> None:
    from dataclasses import replace

    run = replace(request(), count=2)
    result = g.run_generation(run, tmp_path)
    assert (result.completed, result.failed) == (2, 0)
    paths = sorted(tmp_path.rglob("*.zip"))
    before = [path.read_bytes() for path in paths]
    saved = [task for path in paths for task in g.load_group(path)]
    with g.OnlineDatasetStream(run) as stream:
        first = next(stream)
        stream.acknowledge(first.task_id)
        pending = next(stream)
        state = g.OnlineStreamState.from_dict(stream.state_dict())
    with g.OnlineDatasetStream(run, state=state) as stream:
        item = next(stream)
        assert item.task.recipe_json == pending.task.recipe_json == saved[1].recipe_json
        assert g.explain_requested_task(run, item.task, [0, 15]) == g.explain_requested_task(
            run, saved[1], [0, 15]
        )
    assert before == [path.read_bytes() for path in paths]


def test_self_consistent_observations_cannot_authenticate_forged_construction_receipt() -> None:
    from dataclasses import replace

    import pytest

    run = request()
    assert isinstance(run.observation, g.OrderedObservationRequest)
    with g.OnlineDatasetStream(run) as stream:
        task = next(stream).task
    source = run.observation.validate(task, p.CausalLimits())
    record = json.loads(source.recipe_json)
    record["construction_sampling"]["derived_seed"] += 1
    forged = run.observation.apply(
        replace(source, recipe_json=json.dumps(record)), p.CausalLimits()
    )
    with pytest.raises(ValueError, match="binding differs"):
        g.explain_requested_task(run, forged, [0])


def test_wrong_request_and_changed_numerical_buffers_refuse() -> None:
    from dataclasses import replace

    import pytest

    run = request()
    with g.OnlineDatasetStream(run) as stream:
        task = next(stream).task
    assert run.construction is not None
    wrong = replace(run, construction=replace(run.construction, seed=43))
    with pytest.raises(ValueError, match="binding differs"):
        g.explain_requested_task(wrong, task, [0])
    task.scores[0] += 1
    with pytest.raises(ValueError, match="source buffers or metadata differ"):
        g.explain_requested_task(run, task, [0])


def test_numeric_boolean_mechanism_alias_cannot_pass_authenticated_replay() -> None:
    from dataclasses import replace

    import pytest

    run = request()
    assert isinstance(run.observation, g.OrderedObservationRequest)
    with g.OnlineDatasetStream(run) as stream:
        source = run.observation.validate(next(stream).task, p.CausalLimits())
    # Add a different JSON primitive at a real numeric mechanism field, while
    # retaining Python's equality (False == 0). Rebind observations consistently.
    card = json.loads(source.mechanism_json)
    assert type(card["task_id"]) is int
    assert card["task_id"] == 0
    card["task_id"] = False
    forged = run.observation.apply(
        replace(source, mechanism_json=json.dumps(card)), p.CausalLimits()
    )
    with pytest.raises(ValueError, match="metadata differs"):
        g.explain_requested_task(run, forged, [0])
