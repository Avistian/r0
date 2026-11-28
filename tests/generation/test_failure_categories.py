"""Real rejected draws retain typed reasons, stages and recovery accounting."""

import json
from pathlib import Path

import pytest

from r0.modules import generation as g
from r0.modules.generation.lib.failures import failure_bucket


@pytest.mark.parametrize(
    ("key", "reason"),
    [
        ("structural.em.wide-noisy", "resource-limit"),
    ],
)
def test_actual_campaign_rejections_have_durable_categories(
    tmp_path: Path, key: str, reason: str
) -> None:
    plan = g.generator_campaign(total=264, minimum_per_stratum=2, shard_size=2)
    allocation = next(a for a in g.coverage_allocations(plan) if a.key == key)
    g.run_coverage_shard(plan, allocation.first_shard, tmp_path)
    events = [
        json.loads(line)
        for file in tmp_path.rglob("failures-*.jsonl")
        for line in file.read_text().splitlines()
    ]
    assert events
    assert all(e["stage"] == "source-generation" and e["reason"] == reason for e in events)
    report = g.inspect_coverage(plan, tmp_path)
    assert report["failure_events_by_stage_reason"] == {f"source-generation:{reason}": len(events)}
    assert report["totals"]["recorded_failure_events"] == len(events)
    before = [file.read_bytes() for file in sorted(tmp_path.rglob("failures-*.jsonl"))]
    # Default resume neither silently retries failures nor duplicates event counts.
    g.run_coverage_shard(plan, allocation.first_shard, tmp_path)
    assert before == [file.read_bytes() for file in sorted(tmp_path.rglob("failures-*.jsonl"))]


def test_genuinely_uncertified_exponential_chain_retains_failure_reason(tmp_path: Path) -> None:
    from r0.modules import priors as p

    task = p.LinearRecipe(rows=16, context_rows=8, features=1, signal_features=1, active_features=1)
    request = g.RunRequest(task, 30, 1, 30, 8000000)

    def produce(task_id: int) -> p.TrainingTask:
        root = p.FunctionalCausalNode(
            (),
            p.FrozenLinearFunction(((1.0,), (1.0,))),
            root=p.JointRootBase("gaussian", 1),
            pipeline=p.CausalNodePipeline(
                2, stages=(p.CausalActivation("exp"), p.CausalActivation("exp"))
            ),
        )
        recipe = p.CalibratedFunctionalCausalRecipe(task, (root,), ((0, 0),), ((0, 1),))
        return p.generate_task(recipe, seed=30, task_id=task_id)

    result = g.run_generation(request, tmp_path, produce=produce)
    assert result.failed == 1
    event = json.loads(next(tmp_path.rglob("failures-*.jsonl")).read_text())
    assert event["stage"] == "producer"
    assert event["reason"] == "uncertified-moments"
    assert event["exception_type"] == "MomentCertificationError"


def test_legacy_errors_are_unknown_and_malformed_categories_rejected() -> None:
    assert (
        failure_bucket({"task_id": 0, "error": "memory limit exceeded"}) == "unknown:unclassified"
    )
    with pytest.raises(ValueError, match="structured failure"):
        failure_bucket({"failure_version": "generation-failure-v2", "reason": "resource-limit"})


def test_observation_stage_and_producer_validation_are_distinct(tmp_path: Path) -> None:
    from dataclasses import replace

    from r0.modules import priors as p

    task = p.LinearRecipe(rows=16, context_rows=8)
    observed = g.RunRequest(
        task,
        30,
        1,
        30,
        8000000,
        observation=g.ObservationRequest(
            p.MissingnessPlan("mcar", (0,), probability=0),
            measurements=(
                p.MeasurementStage("affine", (0,), (("scale", 0.0), ("shift", 1000.0))),
                p.MeasurementStage("exp", (0,)),
            ),
        ),
    )
    result = g.run_generation(observed, tmp_path / "observation")
    assert result.failed == 1
    event = json.loads(next((tmp_path / "observation").rglob("failures-*.jsonl")).read_text())
    assert event["stage"] == "observation"
    assert event["reason"] == "unclassified"
    request = replace(observed, observation=None)
    result = g.run_generation(
        request, tmp_path / "producer", produce=lambda _: p.generate_task(task, seed=99, task_id=0)
    )
    assert result.failed == 1
    event = json.loads(next((tmp_path / "producer").rglob("failures-*.jsonl")).read_text())
    assert event["stage"] == "producer-validation"
    assert event["reason"] == "unclassified"


def test_real_v3_activation_overflow_has_typed_durable_reason(tmp_path: Path) -> None:
    from r0.modules import priors as p

    plan = g.generator_campaign(
        version="generator-campaign-candidate-v3",
        total=344,
        minimum_per_stratum=2,
        shard_size=2,
        causal_limits=p.CausalLimits(parameters=8_000_000, working_bytes=1024**3),
    )
    allocation = next(
        a for a in g.coverage_allocations(plan) if a.key == "structural.mlp.wide-noisy"
    )
    g.run_coverage_shard(plan, allocation.first_shard, tmp_path)
    failures = list(tmp_path.rglob("failures-*.jsonl"))
    assert len(failures) == 1
    event = json.loads(failures[0].read_text())
    assert event["task_id"] == 287
    assert "nonfinite relu_power activation output" in event["error"]
    assert event["failure_version"] == "generation-failure-v3"
    assert event["reason"] == "numerical-nonfinite"
    assert event["exception_type"] == "NumericalGenerationError"
    assert failure_bucket(event) == "source-generation:numerical-nonfinite"
    report = g.inspect_coverage(plan, tmp_path)
    assert report["failure_events_by_stage_reason"] == {"source-generation:numerical-nonfinite": 1}
    before = failures[0].read_bytes()
    g.run_coverage_shard(plan, allocation.first_shard, tmp_path)
    assert failures[0].read_bytes() == before


def test_numerical_category_preserves_legacy_meaning_and_does_not_parse_messages() -> None:
    from r0.modules import priors as p
    from r0.modules.generation.lib.failures import failure_details

    old = failure_details(ValueError("nonfinite relu_power activation output"), "producer")
    assert old["failure_version"] == "generation-failure-v2"
    assert failure_bucket(dict(old)) == "producer:unclassified"
    new = failure_details(p.NumericalGenerationError("nonfinite output"), "producer")
    assert failure_bucket(dict(new)) == "producer:numerical-nonfinite"
    with pytest.raises(ValueError, match="structured failure"):
        failure_bucket({**new, "failure_version": "generation-failure-v2"})
