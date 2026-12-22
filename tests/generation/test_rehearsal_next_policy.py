"""Follow-up probes spend only the unreserved balance and cannot start another rehearsal."""

import hashlib
import sys
from importlib import import_module
from pathlib import Path
from typing import Any

import pytest


@pytest.fixture
def policy(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("rehearsal.next_run.policy")


def test_small_checks_expire_and_use_only_the_two_approved_worker_sizes(policy: Any) -> None:
    for mode in policy.MODES:
        item = policy.spec(mode)
        resources = policy.budget.resources(item["cores"], item["timeout"])
        assert resources["cpu"][1] in (8, 64)
        assert resources["gpu"] == "A100-80GB"
        assert resources["timeout"] <= 900
        assert resources["max_containers"] == 1
        assert resources["retries"] == 0
        assert resources["block_network"]
        assert policy.budget.maximum(item["cores"], item["timeout"]) < 2
        assert item["tables"] in (0, 600, 1400, 10000, 18000)
        assert item["count_toward_pretraining"] is False
        if item["tables"]:
            assert item["stage"] in "ABC"
            assert item["source"] == "rehearsal-range"
    with pytest.raises(ValueError, match="unsupported"):
        policy.spec("pretrain")


def test_runtime_rejects_resource_and_identity_drift(policy: Any) -> None:
    body = policy.spec("gradual")
    packet = dict(
        job="check-gradual-01",
        archive="1" * 64,
        revision="a" * 40,
        control="c" * 64,
        **body,
    )
    policy.validate(packet)
    for change in (
        {"timeout": 901},
        {"cores": 1},
        {"tables": 1_000_000},
        {"stage": "B"},
        {"inventory": "a" * 64},
        {"order": "b" * 64},
        {"job": "../../results"},
        {"control": ""},
        {"extra": True},
        {"count_toward_pretraining": True},
    ):
        with pytest.raises(ValueError, match="diagnostic"):
            policy.validate(dict(packet, **change))


def test_short_packet_cannot_ship_real_evaluator_or_panel(policy: Any) -> None:
    launch = import_module("rehearsal.next_run.launch")
    assert ":(exclude)scripts/graph_supply/dev_panel.py" in launch.PAYLOAD
    assert ":(exclude)scripts/graph_supply/dev_worker.py" in launch.PAYLOAD
    assert "scripts/rehearsal/next_run/runner.py" in launch.PAYLOAD
    assert "scripts/rehearsal/next_run/launch.py" not in launch.PAYLOAD
    for name in launch.PAYLOAD:
        assert not name.startswith(("outputs", "data", "tests"))
        assert "paired.py" not in name
        assert "mixture367/evaluate" not in name


def test_returned_diagnostic_is_bounded_and_verified_before_reading(
    policy: Any, tmp_path: Path
) -> None:
    launch = import_module("rehearsal.next_run.launch")
    contents = b"rows\n"
    sha = hashlib.sha256(contents).hexdigest()
    valid = {"observation.jsonl": contents}
    for path in ("../observation.jsonl", "/observation.jsonl", "model.pt", "x/y"):
        with pytest.raises(ValueError, match="unrecognized"):
            launch.commit(tmp_path, {path: sha}, {path: contents})
    with pytest.raises(ValueError, match="digest"):
        launch.commit(tmp_path, {"observation.jsonl": "a" * 64}, valid)
    with pytest.raises(ValueError, match="missing"):
        launch.commit(tmp_path, {"observation.jsonl": sha}, {})
    launch.commit(tmp_path, {"observation.jsonl": sha}, valid)
    assert (tmp_path / "observation.jsonl").read_bytes() == contents


def test_twenty_thousand_timing_positions_have_the_requested_90_7_3_exposure(policy: Any) -> None:
    modes = ["split-a", "split-b", "split-c"]
    plans = [policy.spec(x) for x in modes]
    assert [r["tables"] for r in plans] == [18000, 1400, 600]
    assert [r["stage"] for r in plans] == list("ABC")
    assert [r["timeout"] for r in plans] == [720, 470, 545]
    assert all(r["cores"] == 64 and not r["count_toward_pretraining"] for r in plans)
    for mode, plan in zip(modes, plans, strict=True):
        series = policy.trial(mode)
        c = series.cases[0]
        assert series.inventory == plan["inventory"]
        assert c.workers == (61 if c.stage == "A" else 60)
        assert [c.role(i)[0] for i in range(c.count)].count("equal") == (
            1170 if c.stage == "A" else 0
        )
        assert sorted(s for g in series.groups for s in g.slots) == list(range(c.count))
        assert c.stage == plan["stage"]
        assert c.arm == "current"
        if c.stage == "C":
            assert sum(len(g.slots) for g in series.groups if g.rows > 50000) == 20
            assert sum(len(g.slots) for g in series.groups if g.rows > 25000) == 92
    assert len({r["inventory"] for r in plans}) == 3
    with pytest.raises(ValueError, match="live"):
        policy.trial("sweep")


def test_volume_delivery_is_bounded_and_atomic(policy: Any, tmp_path: Path) -> None:
    launch = import_module("rehearsal.next_run.launch")
    value = b"abc" * 50000
    sha = hashlib.sha256(value).hexdigest()
    seen: list[str] = []

    class Volume:
        def read_file(self, path: str) -> list[bytes]:
            seen.append(path)
            return [value[:77], value[77:]]

    vol = Volume()
    with pytest.raises(ValueError, match="unrecognized"):
        launch.read_evidence(vol, tmp_path, {"outside": sha})
    assert not seen
    with pytest.raises(ValueError, match="digest"):
        launch.read_evidence(vol, tmp_path, {"observation.jsonl": sha, "trace.jsonl.gz": "f" * 64})
    assert not list(tmp_path.iterdir())
    with pytest.raises(ValueError, match="size"):
        launch.read_evidence(vol, tmp_path, {"observation.jsonl": sha}, limit=len(value) - 1)
    launch.read_evidence(vol, tmp_path, {"observation.jsonl": sha})
    assert seen[-1] == tmp_path.name + "/observation.jsonl"
    assert (tmp_path / "observation.jsonl").read_bytes() == value
