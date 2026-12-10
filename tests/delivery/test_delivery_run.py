from pathlib import Path

from r0.modules.delivery import Manifest, TaskSpec, run_delivery_case
from r0.modules.generation import RunRequest
from r0.modules.model import LearnerConfig
from r0.modules.priors import LinearRecipe
from r0.modules.training import TrainingConfig


def test_training_report_reconciles_real_updates_and_targets(tmp_path: Path) -> None:
    plan = Manifest(
        (
            TaskSpec(
                "linear",
                RunRequest(
                    LinearRecipe(
                        rows=16, context_rows=8, features=1, signal_features=1, active_features=1
                    ),
                    seed=33,
                    count=1,
                    max_seconds=10,
                    max_bytes=1000000,
                ),
            ),
        )
    )
    config = TrainingConfig(
        max_steps=4, max_wall_seconds=60, tracking="disabled", model=LearnerConfig(max_queries=8)
    )
    report = run_delivery_case(plan, config, tmp_path, passes=4)
    assert report["status"] == "COMPLETED"
    assert report["consumed_targets"] == 32
    assert report["distinct_tasks"] == 1
    assert report["exposures"] == 4
    assert report["generated"] == 4
    assert report["matched_workload"]["4"]["targets"] == 32
    assert report["learner_device_seconds"] is None


def test_workload_retains_all_strata_and_replays(tmp_path: Path) -> None:
    from r0.modules.delivery import DeliverySource, build_manifest

    plan = build_manifest(per_stratum=1, small=True)
    assert len({spec.stratum for spec in plan.tasks}) == 8
    assert Manifest.from_document(plan.document()).identity == plan.identity
    source = DeliverySource(plan, tmp_path)
    types: set[str] = set()
    for _ in plan.tasks:
        (episode,) = source.next_batch()
        types.add(episode.task_type)
        source.acknowledge()
    source.close()
    assert types == {"regression", "binary", "multiclass"}


def test_observation_truth_identity_survives_archive_json_formatting(tmp_path: Path) -> None:
    import json

    from r0.modules.delivery import DeliverySource, build_manifest

    plan = build_manifest(small=True)
    traces: list[list[str]] = []
    for mode in ("stream", "saved"):
        out = tmp_path / mode
        source = DeliverySource(plan, out, mode=mode)
        for _ in plan.tasks:
            source.next_batch()
            source.acknowledge()
        source.close()
        events = [json.loads(line) for line in (out / "events.jsonl").read_text().splitlines()]
        traces.append([e["content"] for e in events if e["event"] == "delivered"])
    assert traces[0] == traces[1]
