"""Public CPU checks for the Stage 1 schedule assembler and prepared source."""

import hashlib
import importlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from r0.modules import delivery as d
from r0.modules.episodes import Episode, Feature, Row

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))


def proposals(arm: str) -> list[dict[str, Any]]:
    counts = {
        "history": ((32, 10, 8, 16), (16, 5, 4, 8)),
        "nine-wide": ((6, 2, 2, 4), (3, 1, 1, 2)),
        "revised-split": ((6, 2, 1, 3), (3, 1, 2, 3)),
    }
    output: list[dict[str, Any]] = []
    for block in range(86, 96):
        for task, reservations, total in zip(
            ("classification", "regression"),
            counts[arm],
            (672, 336) if arm == "history" else (654, 354),
            strict=True,
        ):
            shapes = ["ordinary"] * (total - sum(reservations))
            for name, count in zip(("wide", "narrow", "masked", "tail"), reservations, strict=True):
                shapes.extend([name] * count)
            for shape in shapes:
                i = len(output)
                output.append(
                    dict(
                        block=block,
                        address=i,
                        identity=f"{i:064x}",
                        shape=shape,
                        task=task,
                        active=(i % 3) + 1,
                        selected=True,
                        classes=0 if task == "regression" else 2,
                        task_type="regression" if task == "regression" else "binary",
                    )
                )
    return output


@pytest.mark.parametrize(
    ("arm", "clf", "reserved"),
    [("history", 6667, 990), ("nine-wide", 6488, 210), ("revised-split", 6488, 210)],
)
def test_exact_stage_quota_and_original_windows(arm: str, clf: int, reserved: int) -> None:
    module = importlib.import_module("mixture367.assemble")
    rows = proposals(arm)
    ordered: list[int] = module.choose(rows, arm, 36701)
    assert ordered == module.choose(rows, arm, 36701)
    assert ordered != module.choose(rows, arm, 36702)
    assert len(ordered) == len(set(ordered)) == 10_000
    chosen = [rows[i] for i in ordered]
    assert Counter(r["task"] for r in chosen) == {"classification": clf, "regression": 10_000 - clf}
    assert sum(r["shape"] != "ordinary" for r in chosen) == reserved
    retained = sorted(ordered)
    for start in range(0, len(ordered), 32):
        group = ordered[start : start + 32]
        assert sorted(group) == retained[start : start + 32]
        keys = [(rows[i]["active"], rows[i]["task_type"], rows[i]["classes"]) for i in group]
        assert keys == sorted(keys)


def test_no_fallback_for_reservation_shortage_or_duplicate_task() -> None:
    module = importlib.import_module("mixture367.assemble")
    rows = proposals("revised-split")
    reserved = next(r for r in rows if r["shape"] == "narrow")
    reserved["shape"] = "ordinary"
    with pytest.raises(ValueError, match="reservations"):
        module.choose(rows, "revised-split", 36701)
    reserved["shape"] = "narrow"
    rows[-1]["identity"] = rows[0]["identity"]
    with pytest.raises(ValueError, match="duplicate"):
        module.choose(rows, "revised-split", 36701)
    with pytest.raises(ValueError, match="insufficient"):
        module.choose(rows[:9000], "native", 36701)


def payload(folder: Path, i: int) -> dict[str, Any]:
    identity = f"{i:064x}"
    rows = tuple(Row(str(j), (float(i + j),)) for j in range(4096))
    labels = tuple(float(i + j) for j in range(4096))
    data = Episode(
        identity,
        identity,
        "regression",
        (Feature("x", "continuous"),),
        rows[:3072],
        labels[:3072],
        rows[3072:],
        labels[3072:],
    )
    path = folder / f"{identity}.npz"
    d.write_episode(path, data, available_bytes=2**20)
    return dict(
        block=86,
        identity=identity,
        family="additive",
        size=path.stat().st_size,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        active=1,
        task_type="regression",
        classes=0,
    )


def test_hardlinked_schedule_opens_and_is_immutable(tmp_path: Path) -> None:
    module = importlib.import_module("mixture367.assemble")
    folder = tmp_path / "payloads"
    folder.mkdir()
    rows = [payload(folder, i) for i in range(4)]
    ready = tmp_path / "ready"
    args = (rows, {86: folder}, "a" * 64, "b" * 64, "c" * 64)
    receipt = module.publish_ready(ready, *args, cap=2**20)
    schedule = ready / "schedule.json"
    assert receipt["schedule"] == hashlib.sha256(schedule.read_bytes()).hexdigest()
    assert receipt["occupied"] == sum(p.stat().st_size for p in ready.iterdir())
    assert json.loads(schedule.read_bytes())["ledger"] == "c" * 64
    for p in folder.iterdir():
        assert p.samefile(ready / p.name)
    source = d.open_prepared_mixture(
        ready,
        schedule_sha256=receipt["schedule"],
        recipe_sha256="a" * 64,
        consumption_out=tmp_path / "events",
        storage_bytes=receipt["occupied"],
        batch_datasets=4,
    )
    try:
        assert [e.episode_id for e in source.next_batch()] == [r["identity"] for r in rows]
        source.acknowledge()
        assert source.state_dict()["cursor"] == 4
    finally:
        source.close()
    with pytest.raises(FileExistsError):
        module.publish_ready(ready, *args, cap=2**20)
    with pytest.raises(ValueError, match="allowance"):
        module.publish_ready(tmp_path / "limited", *args, cap=receipt["occupied"] - 1)
    assert not (tmp_path / "limited").exists()
    rows[-1]["active"] = 2
    with pytest.raises(ValueError, match="episode"):
        module.publish_ready(tmp_path / "wrong", *args, cap=2**20)
    assert not (tmp_path / "wrong").exists()
    rows[-1]["sha256"] = "d" * 64
    with pytest.raises(ValueError, match="digest"):
        module.publish_ready(tmp_path / "changed", *args, cap=2**20)
    assert not (tmp_path / "changed").exists()


def _pin(path: Path, value: dict[str, Any]) -> str:
    raw = json.dumps(value).encode()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def test_control_shortage_stays_on_hold_and_includes_refused_work(tmp_path: Path) -> None:
    module = importlib.import_module("mixture367.assemble")
    block = tmp_path / "86"
    folder = block / "payloads"
    folder.mkdir(parents=True)
    row = payload(folder, 0)
    row.update(
        address=3759600,
        attempted=True,
        accepted=True,
        failure=None,
        reason="accepted",
        shape="ordinary",
        task="regression",
        selected=True,
        seconds=1.0,
        source_sha256="b" * 64,
        width=8,
        family="graph-augmented",
    )
    refused = dict(
        row,
        identity=None,
        source_sha256=None,
        sha256=None,
        size=0,
        failure="source",
        reason="rejected",
        selected=False,
        accepted=False,
    )
    ledger = block / "ledger.jsonl"
    with ledger.open("w") as stream:
        print(json.dumps(row), file=stream)
        for i in range(1, 1200):
            r = dict(
                refused,
                address=row["address"] + i,
                task="classification" if i % 3 else "regression",
            )
            if i in (3, 6):
                r.update(source_sha256="d" * 64, failure="quality", reason="constant target")
            print(json.dumps(r), file=stream)
    recipe = "a" * 64
    details = dict(
        arm="native",
        block=86,
        recipe=recipe,
        status="READY",
        rows=4096,
        context=3072,
        source="e" * 64,
        library_sha256=None,
        reason=None,
        proposals=1200,
        attempts=1200,
        accepted=1,
        selected=1,
        refused=1199,
        ledger_sha256=hashlib.sha256(ledger.read_bytes()).hexdigest(),
        seconds=1201.0,
        storage_bytes=2**20,
        peak_bytes=2**19,
        payload_bytes=row["size"],
    )
    receipt = _pin(block / "receipt.json", details)
    plan = tmp_path / "plan.json"
    pin = _pin(
        plan,
        dict(
            arm="native",
            seed=36701,
            recipe=recipe,
            blocks=[dict(block=86, path="86", sha256=receipt)],
        ),
    )
    out = tmp_path / "out"
    result = module.assemble(plan, pin, out, 2**24)
    assert result["status"] == "HOLD"
    assert result["reason"] == "14 complete native inventories required"
    assert result["attempts"] == 1200
    assert result["refused"] == 1199
    assert result["prep_seconds"] == 1201.0
    assert not (out / "ready").exists()
    assert hashlib.sha256((out / "selection.jsonl").read_bytes()).hexdigest() == result["ledger"]
    assert len((out / "selection.jsonl").read_text().splitlines()) == 1200
    with pytest.raises(FileExistsError):
        module.assemble(plan, pin, out, 2**24)
    entries = [json.loads(line) for line in (out / "selection.jsonl").read_text().splitlines()]
    assert [r["decision"] for r in entries if r["source_sha256"] == "d" * 64] == [
        "refused",
        "refused",
    ]
    saved_ledger = ledger.read_bytes()
    ledger.write_bytes(saved_ledger.replace(b"d" * 64, b"b" * 64))
    changed = _pin(
        block / "receipt.json",
        dict(details, ledger_sha256=hashlib.sha256(ledger.read_bytes()).hexdigest()),
    )
    altered = json.loads(plan.read_bytes())
    altered["blocks"][0]["sha256"] = changed
    alternate = tmp_path / "conflict.json"
    with pytest.raises(ValueError, match="duplicate source_sha256"):
        module.assemble(alternate, _pin(alternate, altered), tmp_path / "conflict", 2**24)
    ledger.write_bytes(saved_ledger)
    bad = _pin(block / "receipt.json", dict(details, context=614))
    bad_plan = tmp_path / "wrong.json"
    config = json.loads(plan.read_bytes())
    config["blocks"][0]["sha256"] = bad
    bad_pin = _pin(bad_plan, config)
    with pytest.raises(ValueError, match="block"):
        module.assemble(bad_plan, bad_pin, tmp_path / "bad", 2**24)
    _pin(block / "receipt.json", details)
    ledger.write_text("changed")
    with pytest.raises(ValueError, match="digest"):
        module.assemble(plan, pin, tmp_path / "bad", 2**24)
    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize(("arm", "count"), [("native", 14), ("equal-weight", 20)])
def test_controls_follow_successful_proportions_with_no_retry(arm: str, count: int) -> None:
    module = importlib.import_module("mixture367.assemble")
    rows = proposals("history")
    for i, row in enumerate(rows):
        row["shape"] = "ordinary"
        row["block"] = 86 + i % count
    rows.extend(dict(r, selected=False, identity=None) for r in rows[:50])
    indices: list[int] = module.choose(rows, arm, 36701)
    assert len(indices) == 10_000
    assert max(indices) < 10_080
    for wrong in (count - 1, count + 1):
        with pytest.raises(ValueError, match=f"{count} complete {arm} inventories"):
            module.choose([dict(r, block=86 + i % wrong) for i, r in enumerate(rows)], arm, 36701)
    with pytest.raises(ValueError, match="insufficient accepted"):
        module.choose(rows[:9999], arm, 36701)
    assert sum(rows[i]["task"] == "classification" for i in indices) == 6667
    for row in rows:
        row["task"] = "classification"
    with pytest.raises(ValueError, match="task quota"):
        module.choose(rows, arm, 36701)
