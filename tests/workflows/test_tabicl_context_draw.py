"""Selection randomization cannot depend on an episode's reserved labels or query features."""

import hashlib
import io
import json
import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    root = Path(__file__).parents[2]
    paths = [
        "docs/verification/issue367/tabicl",
        "scripts/mixture366",
        "scripts/mixture367",
        "scripts",
    ]
    monkeypatch.setattr(sys, "path", [*(str(root / p) for p in paths), *sys.path])
    return import_module("context_draw")


def payload(
    folder: Path, tag: int, *, feature: bool = False, target: bool = False
) -> dict[str, object]:
    rng = np.random.default_rng(42)
    values = rng.normal(size=(4096, 4)).astype(np.float32)
    values[:, 0] = np.arange(4096) % 3
    if feature:
        values[0, 1] += 5
    values[3072:, 2] += tag // 2
    tags = np.ones_like(values, dtype=np.uint8)
    tags[:, 0] = 3
    labels = ["0", "1"] * 1536
    if target:
        labels[7] = "0"
    query = [str((i + tag) % 2) for i in range(1024)]
    raw = hashlib.sha256(values.tobytes() + json.dumps([labels, query]).encode()).hexdigest()
    identity = hashlib.sha256(raw.encode()).hexdigest()
    metadata = dict(
        version="compact-episode-fp32-v1",
        source_task_id="task",
        episode_id=identity,
        task_type="binary",
        class_provenance="declared",
        features=[
            dict(
                name=f"x{i}",
                kind="continuous" if i else "categorical",
                unit=None,
                timezone=None,
                order=[],
            )
            for i in range(4)
        ],
        row_ids=list(map(str, range(len(values)))),
        context_count=3072,
        context_targets=labels,
        query_targets=query,
        classes=["0", "1"],
        strings=["0", "1", "2"],
    )
    out = io.BytesIO()
    encoded = np.frombuffer(json.dumps(metadata).encode(), dtype=np.uint8)
    np.savez(out, values=values, tags=tags, metadata=encoded)
    data = out.getvalue()
    (folder / "ready").mkdir(exist_ok=True)
    (folder / "ready" / (identity + ".npz")).write_bytes(data)
    return dict(
        identity=identity,
        source_sha256=raw,
        sha256=hashlib.sha256(data).hexdigest(),
        task_type="binary",
        active=4,
    )


def test_separate_provenance_and_selection(study: ModuleType, tmp_path: Path) -> None:
    a, b = (payload(tmp_path, k) for k in (0, 1))
    first, second = (study.base_observation(tmp_path, row) for row in (a, b))
    assert a["source_sha256"] != b["source_sha256"]
    assert a["sha256"] != b["sha256"]
    assert first["source_sha256"] == a["source_sha256"]
    assert second["source_sha256"] == b["source_sha256"]
    assert first["selection_sha256"] == second["selection_sha256"] != a["source_sha256"]
    assert first["features"] == second["features"]
    assert first["scores"] == second["scores"]
    assert first["quality"] == second["quality"]
    assert (
        first["selection_sha256"]
        == study.base_observation(tmp_path, payload(tmp_path, 2))["selection_sha256"]
    )
    other = study.base_observation(tmp_path, payload(tmp_path, 0, feature=True))
    changed = study.base_observation(tmp_path, payload(tmp_path, 0, target=True))
    assert first["selection_sha256"] != other["selection_sha256"] != changed["selection_sha256"]
    assert first["selection_sha256"] != changed["selection_sha256"]
    with pytest.raises(ValueError, match="changed training table"):
        study.base_observation(tmp_path, dict(a, sha256=b["sha256"]))


def test_rejects_non_context_rows(study: ModuleType) -> None:
    x = np.arange(4096 * 2, dtype=float).reshape(-1, 2)
    y = np.arange(4096)
    with pytest.raises(ValueError, match="context"):
        study.selection_key(x, y, 0, 0)
    with pytest.raises(ValueError, match="context"):
        study.selection_key(x[:3072], y, 0, 0)
    x[0, 0] = np.nan
    a = study.selection_key(x[:3072], y[:3072], 0, 0)
    x[0, 0] = -np.nan
    assert a == study.selection_key(x[:3072], y[:3072], 0, 0)
    assert a != study.selection_key(x[:3072], y[:3072], 1, 0)


def test_completed_prefix_and_appended_rows_match_uninterrupted_pass(
    study: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = tmp_path / "bank" / "native"
    directory.mkdir(parents=True)
    sources: list[object] = []
    for i in range(3):
        record = payload(directory, i, feature=i == 1, target=i == 2)
        obs = study.base_observation(directory, record)
        sources.append(study.supply.Option("native", None, "original", obs, obs["quality"], None))
    monkeypatch.setattr(study, "checked_bank", Mock(return_value=sources))
    first, second = tmp_path / "first", tmp_path / "second"
    study.run(tmp_path, tmp_path, "native", "fixed", first)
    original = first / "native"
    resumed = second / "native"
    resumed.mkdir(parents=True)
    prefix = (original / "rows.jsonl").read_bytes().splitlines(keepends=True)[:3]
    (resumed / "rows.jsonl").write_bytes(b"".join(prefix))
    study.run(tmp_path, tmp_path, "native", "fixed", second)
    for name in ("rows.jsonl", "receipt.json"):
        assert (resumed / name).read_bytes() == (original / name).read_bytes()


def test_mask_replay_uses_original_labeled_rows_and_preserves_audit_hash(
    study: ModuleType, tmp_path: Path
) -> None:
    rows = [payload(tmp_path, k) for k in (0, 1)]
    before = [study.base_observation(tmp_path, r) for r in rows]
    after = [
        study.changed(tmp_path, tmp_path, r, b, ("conditional", 0.26, 1234))
        for r, b in zip(rows, before, strict=True)
    ]
    assert (
        after[0]["selection_sha256"]
        == after[1]["selection_sha256"]
        == before[0]["selection_sha256"]
    )
    assert after[0]["quality"] == after[1]["quality"]
    assert after[0]["features"] == after[1]["features"]
    assert after[0]["support_missing"] == after[1]["support_missing"] > 0
    assert after[0]["sha256"] != after[1]["sha256"]
    for row, observed in zip(rows, after, strict=True):
        assert row["source_sha256"] == observed["source_sha256"]


def test_replay_preserves_the_physical_index_and_fails_closed_on_truncation(
    study: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = tmp_path / "bank" / "native"
    directory.mkdir(parents=True)
    row = payload(directory, 1)
    item = study.base_observation(directory, row)
    original = study.supply.Option("native", None, "original", item, item["quality"], None)
    monkeypatch.setattr(study, "checked_bank", Mock(return_value=[original]))
    out = tmp_path / "replay"
    study.run(tmp_path, tmp_path, "native", "fixed", out)
    file = out / "native" / "rows.jsonl"
    receipt = json.loads((file.parent / "receipt.json").read_bytes())
    digest = receipt.pop("sha256")
    assert digest == hashlib.sha256(file.read_bytes()).hexdigest()
    [copy] = study.read(file, receipt, [original])
    assert copy.base.key == item["selection_sha256"]
    assert copy.base.key != original.key
    assert copy.base.index(3, "ENT", "v2")["source_sha256"] == original.key
    file.write_bytes(file.read_bytes()[:-1])
    with pytest.raises(ValueError, match="context measurements"):
        study.read(file, receipt, [original])


@pytest.mark.parametrize("field", ["selection_sha256", "quality"])
def test_resume_verifies_all_cached_draws_before_sealing(
    field: str, study: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = tmp_path / "bank" / "native"
    directory.mkdir(parents=True)
    row = payload(directory, 0)
    item = study.base_observation(directory, row)
    source = study.supply.Option("native", None, "original", item, item["quality"], None)
    monkeypatch.setattr(study, "checked_bank", Mock(return_value=[source]))
    out = tmp_path / "replay"
    home = out / "native"
    (home / "ready").mkdir(parents=True)
    file = home / "rows.jsonl"
    record = study.redraw(tmp_path, home, source)
    correct = study.freeze.compact(record)
    record["base"][field] = source.key if field == "selection_sha256" else {"fake_score": 1.0}
    header = study.freeze.compact(study.header("native", "fixed", 1)) + b"\n"
    file.write_bytes(header + study.freeze.compact(record) + b"\n")
    with pytest.raises(ValueError, match="cached"):
        study.run(tmp_path, tmp_path, "native", "fixed", out)
    assert not (home / "receipt.json").exists()
    file.write_bytes(header + correct + b"\n")
    study.run(tmp_path, tmp_path, "native", "fixed", out)
    assert (
        json.loads((home / "receipt.json").read_bytes())["sha256"]
        == hashlib.sha256(file.read_bytes()).hexdigest()
    )
