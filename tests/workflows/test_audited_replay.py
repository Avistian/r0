"""The GPU consumer must use the exact CPU-audited tasks across hosts."""

import hashlib
import importlib
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from r0.modules import delivery as d

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))


def test_replay_requires_pinned_cpu_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    replay = importlib.import_module("modal_a100_qualification.audited_replay")
    manifest = d.Manifest(d.build_manifest(small=True).tasks[:2])
    options: dict[str, Any] = dict(
        source_revision="source", learner_identity="learner", storage_bytes=32 * 2**20
    )
    folder = tmp_path / "replay"
    d.prepare_inventory(manifest, folder, **options)
    report = d.audit_prepared_inventory(manifest, folder, **options)
    audit = tmp_path / "inventory-audit.json"
    audit.write_text(json.dumps(report))
    pin = hashlib.sha256(audit.read_bytes()).hexdigest()

    def reject_reconstruction(*args: object) -> bool:
        return False

    monkeypatch.setattr(
        "r0.modules.delivery.lib.source.task_matches_request", reject_reconstruction
    )
    strict = d.open_prepared_inventory(manifest, folder, **options)
    try:
        with pytest.raises(ValueError, match="scheduled request"):
            strict.next_batch()
    finally:
        strict.close()
    source = replay.open_audited_replay(manifest, folder, audit_sha256=pin, **options)
    try:
        for row in report["tasks"]:
            (episode,) = source.next_batch()
            assert episode.episode_id == row["episode_id"]
            source.acknowledge()
    finally:
        source.close()
    audit.write_bytes(audit.read_bytes() + b" ")
    with pytest.raises(ValueError, match="audit digest"):
        replay.open_audited_replay(manifest, folder, audit_sha256=pin, **options)


def test_pinned_audit_rejects_inventory_substitution_and_late_archive_change(
    tmp_path: Path,
) -> None:
    replay = importlib.import_module("modal_a100_qualification.audited_replay")
    manifest = d.Manifest(d.build_manifest(small=True).tasks[:1])
    options: dict[str, Any] = dict(
        source_revision="source", learner_identity="learner", storage_bytes=32 * 2**20
    )
    folder = tmp_path / "replay"
    d.prepare_inventory(manifest, folder, **options)
    report = d.audit_prepared_inventory(manifest, folder, **options)
    audit = tmp_path / "inventory-audit.json"
    audit.write_text(json.dumps(report))
    pin = hashlib.sha256(audit.read_bytes()).hexdigest()
    receipt = folder / "inventory.json"
    original = receipt.read_bytes()
    receipt.write_bytes(original + b" ")
    with pytest.raises(ValueError, match="does not bind"):
        replay.open_audited_replay(manifest, folder, audit_sha256=pin, **options)
    receipt.write_bytes(original)
    source = replay.open_audited_replay(manifest, folder, audit_sha256=pin, **options)
    try:
        archive = next((folder / "tasks").glob("*.zip"))
        archive.write_bytes(archive.read_bytes() + b" ")
        with pytest.raises(ValueError, match="file changed"):
            source.next_batch()
    finally:
        source.close()
