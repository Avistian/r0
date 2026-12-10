from pathlib import Path

from r0.modules.delivery import build_manifest, verify_delivery_recovery
from r0.modules.model import LearnerConfig
from r0.modules.training import TrainingConfig


def test_model_optimizer_and_consumption_recover_with_new_workers(tmp_path: Path) -> None:
    config = TrainingConfig(
        max_wall_seconds=60, tracking="disabled", model=LearnerConfig(max_queries=8)
    )
    report = verify_delivery_recovery(build_manifest(small=True), config, tmp_path)
    assert report["status"] == "PASS"
    assert report["task_ids_equal"]
    assert report["contents_equal"]
    assert report["rng_exact"]
    assert report["source_state_equal"]
    assert report["incomplete_rejected"]
    assert report["corrupt_rejected"]
