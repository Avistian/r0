"""A new context draw cannot replace its selected policy with a better-scoring alternative."""

import json
import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest


@pytest.fixture
def publish(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    root = Path(__file__).parents[2]
    paths = [
        "docs/verification/issue367/tabicl",
        "scripts/mixture366",
        "scripts/mixture367",
        "scripts",
    ]
    monkeypatch.setattr(sys, "path", [*(str(root / p) for p in paths), *sys.path])
    return import_module("context_population")


def test_original_policy_is_required_even_if_the_grid_leader_changes(publish: ModuleType) -> None:
    first = dict(key="initial", policy={"graphs": 3500})
    repeat = dict(first, score=0.71, violations=[], index_sha256="b")
    better = dict(key="alternative", policy={"graphs": 5000}, violations=[], score=0.74)
    board = {r["key"]: r for r in [better, repeat]}
    assert publish.original_entry(board, first) == repeat
    for wrong in (
        dict(repeat, policy=better["policy"]),
        dict(repeat, violations=["wide"]),
        dict(repeat, key="alternative"),
    ):
        with pytest.raises(ValueError, match="policy"):
            publish.original_entry({"initial": wrong}, first)


def test_same_sources_still_need_a_new_verified_payload(publish: ModuleType) -> None:
    before = [dict(sha256="one", source_sha256="A"), dict(sha256="two", source_sha256="B")]
    masked = [dict(sha256="three", source_sha256="A"), before[1]]
    assert publish.changes(before, masked) == dict(sources=2, files=1, same_position=1)
    assert publish.changes(before, list(reversed(before)))["same_position"] == 0
    with pytest.raises(ValueError, match="unchanged"):
        publish.changes(before, before)


def test_masks_are_taken_only_from_the_measured_draw(publish: ModuleType, tmp_path: Path) -> None:
    measured = tmp_path / "context"
    base = dict(arm="wide", kept=(), corruption=None)
    location = publish.source_folder
    assert location(tmp_path, measured, SimpleNamespace(**base)) == tmp_path / "bank/wide"
    trim = dict(base, kept=(0, 4))
    assert location(tmp_path, measured, SimpleNamespace(**trim)) == tmp_path / "trim/wide"
    masked = dict(trim, corruption=["mcar", 0.1, 7])
    assert location(tmp_path, measured, SimpleNamespace(**masked)) == measured / "wide"


def test_repetition_cannot_use_another_seal_or_change_its_order(
    publish: ModuleType, tmp_path: Path
) -> None:
    order = {"36701": "a", "36702": "b"}
    study = dict(
        original_index="control",
        task_order_sha256=order,
        validation_sha256={"source": "valid"},
        populations={"pair": dict(version="fixed", index_sha256="old")},
    )
    receipt = dict(
        study,
        diagnostic_only=True,
        source_seal="primary",
        populations={"pair-repeat": dict(version="fixed", index_sha256="new")},
    )
    path = tmp_path / "selection.json"

    def read(record: object, digest: str = "") -> object:
        path.write_text(json.dumps(record))
        checksum = digest or publish.table.sha(path.read_bytes())
        return publish.certificate(tmp_path, study, "primary", "pair", checksum)

    assert read(receipt) == receipt
    with pytest.raises(ValueError, match="digest"):
        read(receipt, "mismatched")
    for bad in (
        dict(receipt, diagnostic_only=False),
        dict(receipt, source_seal="different"),
        dict(receipt, task_order_sha256=dict(order, **{"36702": "x"})),
        dict(receipt, populations={"pair-repeat": dict(version="fixed", index_sha256="old")}),
        dict(receipt, populations={"pair-repeat": dict(version="other", index_sha256="new")}),
        dict(receipt, populations={"pair": dict(version="fixed", index_sha256="new")}),
        dict(receipt, validation_sha256={"source": "wrong"}),
    ):
        with pytest.raises(ValueError, match="replication"):
            read(bad)


def test_only_the_complete_replayed_choice_can_be_published(
    publish: ModuleType, tmp_path: Path
) -> None:
    import csv
    import hashlib
    import io

    stream = io.StringIO()
    writer = csv.writer(stream)
    names = publish.course_replay.NAMES
    writer.writerow(
        [
            "number",
            "task",
            "constant",
            "tree",
            "released",
            *[n + "_" + k for n in names for k in "ab"],
        ]
    )
    i = 0
    for task, count in publish.course_replay.TASKS.items():
        for _ in range(count):
            i += 1
            writer.writerow([i, task, 1, 1, 1, *[1] * 10, 0.2, 0.3])
    raw = stream.getvalue().encode()
    (tmp_path / "matched-scores.csv").write_bytes(raw)
    replay = publish.course_replay.analyze(raw)
    selection = dict(
        carry_forward="search",
        missing=[],
        ranking=replay["ranking"],
        clear=replay["clear"],
        contrasts=replay["comparisons"],
    )
    report = dict(
        seal="frozen",
        split="development",
        frozen_primary=None,
        diagnostic_only=True,
        errors_sha256=hashlib.sha256(raw).hexdigest(),
        decision=selection,
    )

    def write() -> str:
        data = json.dumps(report).encode()
        (tmp_path / "matched-scores.json").write_bytes(data)
        return hashlib.sha256(data).hexdigest()

    digest = write()
    assert publish.primary(tmp_path, "frozen", "search", digest) == report["errors_sha256"]
    for key in ("blend", "typed", "10000"):
        with pytest.raises(ValueError, match="primary"):
            publish.primary(tmp_path, "frozen", key, digest)
    selection["carry_forward"] = "blend"
    with pytest.raises(ValueError, match="primary"):
        publish.primary(tmp_path, "frozen", "blend", write())
    selection["carry_forward"] = "search"
    selection["missing"] = ["pair"]
    with pytest.raises(ValueError, match="primary"):
        publish.primary(tmp_path, "frozen", "search", write())
