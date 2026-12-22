"""An interrupted suffix download must leave the last approved local checkpoint usable."""

import gzip
import json
import shutil
import sys
from importlib import import_module
from pathlib import Path
from typing import Any

import pytest


@pytest.fixture
def live(pretrain_scripts: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", [str(Path(__file__).parent), *sys.path])
    helpers = import_module("test_graph_validation_gates")
    runner = import_module("graph_supply.paired_session")
    module = import_module("pretrain.handoff")
    p = import_module("graph_supply.fixed_probe")

    def stable(heads: Any) -> Any:
        return helpers.confidence(p)

    monkeypatch.setattr(p, "assess", stable)
    monkeypatch.setattr(p, "EVERY", 2)
    monkeypatch.setattr(module.deferred.review_rules, "EVERY", 3)
    windows, plans = helpers.pair(runner)
    root = tmp_path / "remote"
    run = runner.Session(root / "A", windows, plans, defer_reviews=True)
    return module, run, root, helpers


def test_download_appends_the_exact_tail_and_recovers_from_a_bad_copy(
    live: Any,
    tmp_path: Path,
) -> None:
    h, run, remote, m = live
    local = tmp_path / "operator"
    seen: list[str] = []

    def download(name: str, sha: str, out: Path) -> None:
        seen.append(name)
        assert h.on_track.file_digest(remote / name) == sha
        out.parent.mkdir(exist_ok=True, parents=True)
        assert not out.exists()
        shutil.copyfile(remote / name, out)

    def send(job: str, cursor: int, count: int, prefix: int, parents: list[str]) -> Any:
        packet = dict(
            stage="A", job=job, cursor=cursor, tables=count, parent_bytes=prefix, parents=parents
        )
        (remote / job).mkdir()
        h.export(remote, packet)
        shutil.copytree(remote / job, local / job)
        return packet

    m.advance(run, 0)
    packet = send("first", 0, 4, 0, [])
    h.receive(local, packet, download)
    seen.clear()
    h.receive(local, packet, download)
    assert not seen
    stage = local / "A"
    before = h.checkpoint_store.latest(stage)[1]
    prior = h.checkpoint_store._load(stage, previous=False)
    assert prior["cursor"] == 4
    prefix = prior["journal"]["bytes"]
    history = (stage / "events.jsonl").read_bytes()
    (stage / "offline").mkdir()
    (stage / "offline" / "marker").write_text("kept")
    seen.clear()
    m.advance(run, 1)
    packet = send("second", 4, 4, prefix, [before["sha256"]])
    tail = local / "second" / "events.jsonl.gz"
    data = tail.read_bytes()
    assert gzip.decompress(data) == (remote / "A" / "events.jsonl").read_bytes()[prefix:]
    # Simulate the client disappearing after parking the old checkpoint.
    stage.rename(local / "second" / "previous")
    tail.write_bytes(gzip.compress(b"torn"))
    with pytest.raises(ValueError, match="journal"):
        h.receive(local, packet, download)
    assert h.checkpoint_store.latest(stage)[1] == before
    assert (stage / "events.jsonl").read_bytes() == history
    tail.write_bytes(data)
    h.receive(local, packet, download)
    assert (stage / "offline" / "marker").read_text() == "kept"
    assert (stage / "events.jsonl").read_bytes() == (remote / "A" / "events.jsonl").read_bytes()
    assert h.checkpoint_store._load(stage, previous=False)["cursor"] == 8
    assert h.checkpoint_store._load(stage, previous=True)["cursor"] == 4
    assert "A/reviews/review-000000000.pt" not in seen
    assert "A/" + before["name"] not in seen
    assert json.loads((stage / "reviews" / "index.json").read_bytes())["stage"] == "A"
    seen.clear()
    h.receive(local, packet, download)
    assert not seen


def test_reject_unsafe_names_before_fetch(live: Any, tmp_path: Path) -> None:
    h, _, _, m = live
    local = tmp_path / "operator"
    job = local / "first"
    job.mkdir(parents=True)
    packet = dict(stage="A", job="first", cursor=0, tables=4, parent_bytes=0, parents=[])
    (job / "handoff.json").write_text(json.dumps(dict(files={"A/../escape": "a" * 64}, length=1)))
    with pytest.raises(ValueError, match="name"):
        h.receive(local, packet, m.incomplete)
    assert not (local / "A").exists()


def test_resume_can_expire_only_approved_nonbest_snapshots(
    live: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    h, run, remote, m = live
    runner = import_module("graph_supply.paired_session")
    offline = import_module("rehearsal.offline_review")
    rules = h.deferred.review_rules
    monkeypatch.setattr(rules, "EVERY", 2)
    root = remote / "A"
    for i in range(5):
        m.advance(run, i)

    def score(path: Path, sha: str, scope: str) -> Any:
        return dict(sha256=sha, scores=m.review(rules, scope, 0.4))

    receipt = offline.run(root, score)
    assert receipt["status"] == "PARTIAL"
    windows, plans = m.pair(runner)
    with pytest.raises(ValueError, match="approval"):
        runner.Session(
            root,
            windows,
            plans,
            defer_reviews=True,
            resume_run=True,
            resume_approval=dict(receipt, checkpoint="a" * 64),
        )
    assert len(list((root / "reviews").glob("*.pt"))) == 6
    windows, plans = m.pair(runner)
    restarted = runner.Session(
        root, windows, plans, defer_reviews=True, resume_run=True, resume_approval=receipt
    )
    assert sorted(int(path.stem.split("-")[1]) for path in (root / "reviews").glob("*.pt")) == [
        0,
        6,
        8,
        10,
    ]
    expired = h.deferred.released(restarted.monitor.marker, receipt)
    assert len(expired) == 2
    h.on_track._commit(root / "offline" / "released.json", expired)
    m.advance(restarted, 5)
    assert offline.run(root, score)["status"] == "PASS"
    assert h.deferred.read(root, h.checkpoint_store.latest(root)[1]["sha256"])["status"] == "PASS"


def test_integrity_on_second_local_delivery(live: Any, tmp_path: Path) -> None:
    h, run, remote, m = live
    local = tmp_path / "operator"
    m.advance(run, 0)
    packet = dict(stage="A", job="first", cursor=0, tables=4, parent_bytes=0, parents=[])
    (remote / "first").mkdir()
    h.export(remote, packet)
    shutil.copytree(remote / "first", local / "first")
    fetch = import_module("rehearsal.launch").fetch
    directory = h.Directory(remote)

    def read(name: str, sha: str, out: Path) -> None:
        fetch(directory, name, sha, out)

    h.receive(local, packet, read)
    assert h.checkpoint_store.latest(local / "A")[1]["cursor"] == 4
    (local / "A" / "reviews" / "review-000000000.pt").write_bytes(b"truncated")
    with pytest.raises(ValueError, match="delivered"):
        h.receive(local, packet, read)
    assert (remote / "A" / "reviews" / "review-000000000.pt").stat().st_size > 9


@pytest.mark.parametrize("identity", [{"arm": "pretrain"}, {"campaign": {}}])
def test_unpaired_main_markers_never_allow_legacy_handoff(
    live: Any, identity: dict[str, Any]
) -> None:
    h, _, remote, _ = live
    packet = dict(stage="A", cursor=0, tables=0, **identity)
    folder = remote / "A"
    with pytest.raises(ValueError, match="campaign identity"):
        h._check(folder, packet, h._files(folder), {})
