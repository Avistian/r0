"""Small CPU exercises of the #367 inventory preparation interface."""

import hashlib
import json
import sys
from collections import Counter
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import pytest


@pytest.fixture
def pilot(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts/mixture367", "scripts/mixture366", *sys.path])
    return import_module("pilot_recipe")


def test_fixed_draws(pilot: Any) -> None:
    plans = {a: pilot.plan(a, 86) for a in pilot.ARMS}
    assert {a: len(p) for a, p in plans.items()} == {
        "native": 1200,
        "history": 2400,
        "nine-wide": 1200,
        "revised-split": 1200,
        "equal-weight": 1152,
    }
    for arm, p in plans.items():
        assert len({r["address"] for r in p}) == len(p)
        assert not {r["address"] for r in p}.intersection(r["address"] for r in pilot.plan(arm, 87))
        assert all(1 <= r["width"] <= 512 for r in p)
    assert Counter(r["family"] for r in plans["equal-weight"]).most_common()[0][1] == 24
    assert len({r["family"] for r in plans["equal-weight"]}) == 48
    assert plans["revised-split"] == plans["nine-wide"]
    assert Counter(r["shape"] for r in plans["history"]) == {
        "ordinary": 2160,
        "wide": 120,
        "narrow": 24,
        "masked": 48,
        "tail": 48,
    }
    assert len({pilot.recipe(a) for a in plans}) == 5
    with pytest.raises(ValueError, match="reserved"):
        pilot.plan("history", 85)


def test_context_only(pilot: Any) -> None:
    rng = np.random.default_rng(42)
    x = rng.normal(size=(4096, 4)).astype(np.float32)
    y = (x[:, 0] > 0).astype(np.int64)
    changed = x.copy()
    changed[3072:] = 1e6
    target = y.copy()
    target[3072:] = 1 - y[3072:]
    for arm in ("history", "revised-split", "native"):
        rows = pilot.plan(arm, 86)
        row = next(
            r
            for r in rows
            if r["task"] == "classification" and r["family"] in (None, "graph-augmented")
        )
        row.update(operation="native", family="graph-augmented")
        score = pilot.signal(row, x, y)
        assert score > 0.9
        assert score == pilot.signal(row, changed, target)
        assert pilot.signal(row, x, np.where(np.arange(len(y)) < 2048, y, 1 - y)) < 0
        row.update(signal=score)
        for data, labels in ((x, y), (changed, target)):
            a = row.copy()
            table = pilot.render(arm, a, data, labels)
            assert table.accepted
            assert table.context == 3072
            assert len(table.y) == 4096
            assert np.array_equal(table.y, labels)
            assert a["operation"] == "native"
        row.update(family="additive", operation="curved")
        left = pilot.render(arm, row.copy(), x, y)
        right = pilot.render(arm, row.copy(), changed, target)
        assert np.array_equal(left.y[:3072], right.y[:3072])
        assert left.pvalue == right.pvalue


@pytest.mark.parametrize("fp32", [False, True])
def test_synthetic_rankings(pilot: Any, fp32: bool) -> None:
    panels = {
        task: [np.arange(32, dtype=float).reshape(4, 8)]
        for task in ("classification", "regression")
    }
    for arm, clf, masked, tail in [
        ("history", 672, 8, 16),
        ("revised-split", 654, 1, 3),
        ("nine-wide", 654, 2, 4),
    ]:
        if fp32 and arm == "revised-split":
            continue
        rows = pilot.plan(arm, 86)
        for r in rows:
            r.update(
                accepted=True,
                active=r["width"],
                signal=0.4,
                features=dict(
                    width=r["width"],
                    rank=0.5,
                    categorical=0,
                    unique=1,
                    missing=0,
                    tail=0,
                    skew=0,
                    corr=0,
                ),
            )
            r["operation"] = r["shape"]
        pilot.route(arm, 86, rows)
        for r in rows:
            if r["family"] == "graph-augmented" and arm == "history":
                r["operation"] = (
                    "native" if r["task"] == "regression" or r["address"] % 5 else "curved"
                )
        selected = pilot.select(arm, rows, panels, fp32=fp32)
        assert len(selected) == 1008
        shapes = Counter(
            r["shape"] for r in rows if r["task"] == "classification" and r["address"] in selected
        )
        assert sum(shapes.values()) == clf
        assert shapes["masked"] == masked
        assert shapes["tail"] == tail
        for r in rows:
            if r["shape"] == "narrow":
                r["accepted"] = False
        with pytest.raises(ValueError, match="shortage"):
            pilot.select(arm, rows, panels, fp32=fp32)


@pytest.mark.parametrize("fp32", [False, True])
def test_tiny_local_inventory(
    pilot: Any, fp32: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from r0.modules import delivery as d

    cli = import_module("prepare_pool")
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    calls: list[int] = []

    def source(job: tuple[Path, int, int, int], *, widths: tuple[int, ...]) -> int:
        folder, i, n, context = job
        calls.append(i)
        width = widths[i % 4]
        info: dict[str, Any] = dict(
            index=i,
            seed=3660000 + i,
            width=width,
            regression=i % 3 == 0,
            source=pilot.upstream.PIN,
            rows=n,
            context=context,
        )
        if i % 12 == 2:
            info["error"] = "fixture refusal"
        else:
            x = np.random.default_rng(i).normal(size=(n, 4)).astype(np.float32)
            y = (x[:, 0] > 0).astype(np.int64) if i % 3 else x[:, 0]
            info.update(active=4, sha256=hashlib.sha256(x.tobytes() + y.tobytes()).hexdigest())
            np.savez(folder / f"{i}.npz", x=x, y=y)
        (folder / f"{i}.json").write_text(json.dumps(info))
        return i

    def local_only(_: Path) -> None:
        pass

    monkeypatch.setattr(pilot.upstream, "install", local_only)
    monkeypatch.setattr(pilot.upstream, "produce", source)
    original = pilot.plan

    def small(arm: str, block: int) -> Any:
        return original(arm, block)[:3]

    monkeypatch.setattr(pilot, "plan", small)
    out = tmp_path / "test"
    args = [
        "--arm",
        "native",
        "--block",
        "86",
        "--upstream",
        str(tmp_path),
        "--out",
        str(out),
        "--storage-bytes",
    ]
    if fp32:
        args.insert(0, "--fp32")
    assert cli.main(args + ["10000000"]) == 0
    receipt = json.loads((out / "receipt.json").read_bytes())
    records = (out / "ledger.jsonl").read_bytes()
    assert hashlib.sha256(records).hexdigest() == receipt["ledger_sha256"]
    assert receipt["status"] == "READY"
    assert receipt["recipe"] == pilot.recipe("native", fp32=fp32)
    assert receipt.get("version") == ("pilot-367-fp32-v2" if fp32 else None)
    assert receipt["attempts"] == 3
    assert receipt["selected"] == 2
    ledger = [json.loads(line) for line in records.splitlines()]
    assert calls == [r["address"] for r in ledger]
    assert ledger[-1]["reason"] == "fixture refusal"
    assert not ledger[-1]["selected"]
    for row in ledger[:2]:
        path = out / "payloads" / (row["identity"] + ".npz")
        ep = d.read_compact_episode(path)
        assert ep.view.values.dtype == np.float32
        assert ep.view.task_type == row["task_type"]
        assert len(ep.view.classes) == row["classes"]
        assert ep.episode_id == row["identity"]
        assert len(ep.query_targets) == 1024
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]
    args[-2] = str(tmp_path / "limited")
    assert cli.main(args + ["1"]) != 0
    assert json.loads((tmp_path / "limited" / "receipt.json").read_bytes())["status"] == "HOLD"
    assert len(calls) == 3


def test_history_quantization_ignores_query(pilot: Any) -> None:
    # At this address the proposed transform quantizes column 1 at zeros in context.
    x = np.random.default_rng(42).normal(size=(4096, 4)).astype(np.float32)
    y = (x[:, 0] > 0).astype(np.int64)
    x[:, 1] = 0
    base = pilot.request(3760811, 64, "additive", setting=1)
    changed = base.copy()
    pilot.render("history", base, x, y)
    x[3072:, 1] = 99
    pilot.render("history", changed, x, y)
    assert changed["operation"] == base["operation"]


def test_control_shortage_has_no_replacements(pilot: Any) -> None:
    for arm in ("native", "equal-weight"):
        rows = pilot.plan(arm, 86)
        for row in rows:
            row["accepted"] = row["task"] == "classification"
        with pytest.raises(ValueError, match="shortage"):
            pilot.select(arm, rows, None)
        rows[0]["accepted"] = True
        assert pilot.select(arm, rows, None) == {r["address"] for r in rows if r["accepted"]}


def test_bad_provenance_holds_without_generation(
    pilot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli = import_module("prepare_pool")
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    library = tmp_path / "library"
    library.write_bytes(b"bad library")
    out = tmp_path / "out"
    assert (
        cli.main(
            [
                "--arm",
                "history",
                "--out",
                str(out),
                "--block",
                "86",
                "--library",
                str(library),
                "--upstream",
                str(tmp_path),
                "--storage-bytes",
                "100000",
            ]
        )
        == 1
    )
    receipt = json.loads((out / "receipt.json").read_bytes())
    assert receipt["status"] == "HOLD"
    assert receipt["attempts"] == 0
    assert receipt["proposals"] == 2400
    assert "unrecognized split" in receipt["reason"]


def test_fp32_recipe_is_opt_in(pilot: Any) -> None:
    # Default pilot hashes captured before adding the optional preparation profile.
    legacy = {
        "native": "32a126bc271a067044166a95698ce586be323b99d63bd8db56c8fd7680e4299e",
        "history": "a6ea11bd945430d91af53eb0338424823c4e187bb9f16fbcc8f7cda5a27c303b",
        "revised-split": "4a5dc3fefde122077fefb45bf44cc9637b04485239f951d9fd857be8d4062691",
        "nine-wide": "f3ed245fd218501babca4755d1c4a4394e6f05d927a1ee5b2efce35903eee25b",
        "equal-weight": "43ab1ef06efc52390a3c139755dc615a31c562450e72462b98db4641cd25a2bc",
    }
    assert {arm: pilot.recipe(arm) for arm in pilot.ARMS} == legacy
    current = {pilot.recipe(arm, fp32=True) for arm in legacy if arm != "revised-split"}
    assert len(current) == 4
    assert current.isdisjoint(legacy.values())
    with pytest.raises(ValueError, match="revised-split"):
        pilot.recipe("revised-split", fp32=True)


def test_pilot_fp32_native_and_control(pilot: Any) -> None:
    rng = np.random.default_rng(413)
    x = rng.standard_normal((4096, 8), dtype=np.float32)
    y = x[:, 0].copy()
    native = pilot.render("native", pilot.request(3600000, 8, "graph-augmented"), x, y, fp32=True)
    assert native.x.dtype == native.y.dtype == np.float32
    assert np.array_equal(native.x, x)
    assert np.array_equal(native.y, y)
    address = next(
        r["address"]
        for r in pilot.plan("equal-weight", 86)
        if r["family"] == "analytic/linear" and r["task"] == "regression"
    )
    table = pilot.CONTROL_FP32.draw(address)
    assert table.x.dtype == table.y.dtype == np.float32
    assert table.x.shape[0] == 4096
    assert pilot.CONTROL_FP32.draw(address).identity == table.identity
    from r0.modules.generation import TrainingMixture

    old = TrainingMixture("control", rows=4096, context=3072)
    assert old.draw(address).x.dtype == np.float64
    assert old.identity != pilot.CONTROL_FP32.identity


def test_pilot_never_narrows_float64_responses_at_delivery(pilot: Any) -> None:
    rng = np.random.default_rng(413)
    x = rng.standard_normal((4096, 8), dtype=np.float32)
    y = x[:, 0].copy()
    with pytest.raises(ValueError, match="FP32"):
        pilot.render(
            "native", pilot.request(3600000, 8, "graph-augmented"), x, y.astype(float), fp32=True
        )

    for arm in ("history", "nine-wide"):
        for family in pilot.sr.FAMILIES:
            for i in (3600000, 3600001):
                row = pilot.request(i, 8, family)
                row.update(operation="curved", signal=-1.0)
                table = pilot.render(
                    arm, row, x, (y > 0).astype(np.int64) if i % 3 else y, fp32=True
                )
                assert table.x.dtype == np.float32
                assert table.y.dtype == (np.int64 if i % 3 else np.float32)


def test_fp32_history_replays_without_query_leakage(pilot: Any) -> None:
    x = np.random.default_rng(42).normal(size=(4096, 4)).astype(np.float32)
    y = (x[:, 0] > 0).astype(np.int64)
    row = pilot.request(3760822, 64, "additive", setting=1)
    first = pilot.render("history", row, x, y, fp32=True)
    assert row["operation"] == "quantized"
    assert pilot.render("history", row.copy(), x, y, fp32=True).identity == first.identity
    x[3072:] = 99
    y[3072:] = 1 - y[3072:]
    changed = pilot.render("history", row.copy(), x, y, fp32=True)
    assert np.array_equal(first.x[:3072], changed.x[:3072])
    assert np.array_equal(first.y[:3072], changed.y[:3072])
    assert changed.pvalue == first.pvalue
