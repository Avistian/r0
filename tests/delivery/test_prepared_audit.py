"""Public inventory audits retain all scheduled tasks, including label gaps."""

from pathlib import Path
from typing import Any

import pytest

from r0.modules import delivery as d
from r0.modules import generation as g
from r0.modules import priors as p

OPTIONS: dict[str, Any] = dict(
    source_revision="source-a", learner_identity="model-a", storage_bytes=32 * 2**20
)


def _manifest() -> d.Manifest:
    regression = p.LinearRecipe(
        rows=16, context_rows=8, features=2, signal_features=2, active_features=2
    )
    binary = p.LinearRecipe(
        rows=16,
        context_rows=8,
        features=2,
        signal_features=2,
        active_features=2,
        task_type="binary",
        classes=2,
        separation=0,
        class_offsets=(-1000.0,),
    )
    return d.Manifest(
        tuple(
            d.TaskSpec(
                name,
                g.RunRequest(recipe=recipe, seed=3, count=1, max_seconds=30, max_bytes=16 * 2**20),
            )
            for name, recipe in (("regression", regression), ("binary-gap", binary))
        )
    )


def _bytes(root: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(root)): path.read_bytes() for path in root.rglob("*") if path.is_file()
    }


def test_audit_accounts_for_schedule_and_reports_gaps_without_mutation(tmp_path: Path) -> None:
    manifest = _manifest()
    d.prepare_inventory(manifest, tmp_path, **OPTIONS)
    before = _bytes(tmp_path)
    report = d.audit_prepared_inventory(manifest, tmp_path, **OPTIONS)
    assert _bytes(tmp_path) == before
    assert report["status"] == "AUDITED"
    assert (
        report["scheduled_keys"] == report["verified_keys"] == [s.identity for s in manifest.tasks]
    )
    assert report["scheduled_datasets"] == report["verified_datasets"] == 2
    assert report["unreferenced_archives"] == []
    assert report["datasets_with_label_gaps"] == 1
    assert report["tasks"][0]["label_coverage"] == {"status": "NOT_APPLICABLE"}
    gap = report["tasks"][1]
    assert gap["manifest_index"] == 1
    assert gap["stratum"] == "binary-gap"
    assert gap["label_coverage"] == {
        "status": "OBSERVED_GAPS",
        "classes": ["class-0", "class-1"],
        "context": {"counts": [8, 0], "missing_classes": ["class-1"]},
        "query": {"counts": [8, 0], "missing_classes": ["class-1"]},
    }


@pytest.mark.parametrize("damage", ["missing", "corrupt", "source", "learner"])
def test_audit_does_not_repair_or_accept_invalid_inventory(tmp_path: Path, damage: str) -> None:
    manifest = _manifest()
    d.prepare_inventory(manifest, tmp_path, **OPTIONS)
    options = dict(OPTIONS)
    archive = tmp_path / "tasks" / (manifest.tasks[0].identity + ".zip")
    if damage == "missing":
        archive.unlink()
    elif damage == "corrupt":
        archive.write_bytes(b"corrupt")
    elif damage == "source":
        options["source_revision"] = "wrong"
    else:
        options["learner_identity"] = "wrong"
    before = _bytes(tmp_path)
    with pytest.raises(ValueError, match="inventory"):
        d.audit_prepared_inventory(manifest, tmp_path, **options)
    assert _bytes(tmp_path) == before
