"""New training schedules screen context only and preserve archived schedules."""

import hashlib
import json
import sys
from collections import Counter
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
scheduler = import_module("mixture367.mixture_schedule")
guard = import_module("mixture367.context_screen")
trainer = import_module("mixture367.tabicl_train")
tasks = import_module("mixture367.context_tasks")


def test_context_copy_and_constant_prefix_are_distinct_from_learnable_examples() -> None:
    x = np.arange(12.0).reshape(-1, 1)
    tags = np.ones_like(x)
    y = list(range(12))
    assert guard.screen(x, tags, [], y, 10, False) == "target_copy"
    assert guard.screen(x, tags, [], [1.0] * 10 + [2.0, 3.0], 10, False) == "constant_target"
    assert guard.screen(x, tags, [], ["0"] * 10 + ["1", "0"], 10, True) is None
    tags[1] = 0
    assert guard.screen(x, tags, [], y, 10, False) is None
    cats = np.tile([[1.0], [0.0]], (6, 1))
    # Interned indices equal to the labels are harmless when the decoded cells differ.
    assert guard.screen(cats, tags * 0 + 3, ["1", "0"], ["1", "0"] * 6, 10, True) is None
    assert guard.screen(cats, tags * 0 + 3, ["1", "0"], ["0", "1"] * 6, 10, True) == "target_copy"


def test_query_mutation_cannot_change_training_admission(tmp_path: Path) -> None:
    root = tmp_path / "native/pool/ready"
    root.mkdir(parents=True)
    file = root / "test.npz"
    for value in (0.0, 5.0):
        x = np.arange(4096.0).reshape(-1, 1)
        x[3072:] = value
        meta = dict(
            episode_id="test",
            task_type="regression",
            context_count=3072,
            strings=[],
            context_targets=list(range(3072)),
            classes=[],
            query_targets=[value] * 1024,
        )
        np.savez(
            file,
            metadata=np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8),
            values=x,
            tags=np.ones_like(x),
        )
        row = dict(
            identity="test",
            arm="native",
            task_type="regression",
            sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
        )
        assert guard.inspect(tmp_path, row, 96) == "target_copy"
    file.write_bytes(b"bad")
    with pytest.raises(ValueError, match="changed synthetic"):
        guard.inspect(tmp_path, row, 96)


@pytest.mark.parametrize(
    ("task", "reason"), [("regression", "affine_recode"), ("multiclass", "class_recode")]
)
def test_shorter_class_preserving_inputs_cannot_hide_complete_shortcuts(
    tmp_path: Path, task: str, reason: str
) -> None:
    directory = tmp_path / "native/pool/ready"
    directory.mkdir(parents=True)
    path = directory / "test.npz"
    labels = np.arange(3072, dtype=int)
    classes: list[str] = []
    if task == "multiclass":
        labels %= 2
        # The third class only appears well outside the prefix, so the support
        # sampler must replace row 767 with its first representative at row 1001.
        labels[1001] = 2
        classes = ["0", "1", "2"]
    x = (7 + labels * 2.0)[:, None]
    x[800] += 1
    if classes:
        x[767] += 1
    for query in (-100, 100):
        values = np.vstack((x, np.full((1024, 1), query)))
        meta = dict(
            episode_id="test",
            task_type=task,
            context_count=3072,
            strings=[],
            context_targets=labels.astype(str).tolist() if classes else labels.tolist(),
            classes=classes,
            query_targets=[query] * 1024,
        )
        np.savez(
            path,
            metadata=np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8),
            values=values,
            tags=np.ones_like(values),
        )
        row = dict(
            identity="test",
            arm="native",
            task_type=task,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )
        assert guard.inspect(tmp_path, row, 768, aliases=True) is None
        assert (
            guard.inspect(tmp_path, row, 768, aliases=True, supports=(768, 1536))
            == "support_" + reason
        )
        assert guard.inspect(tmp_path, row, 1536, aliases=True, supports=(1536,)) is None


def test_same_arm_replacements_replay_after_extension_and_exhaustion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = {
        arm: [
            dict(
                identity=str(k * 100000 + block * 1000 + i),
                arm=arm,
                block=block,
                sha256=f"file-{arm}-{block}-{i}",
                source_sha256=f"{arm}-{block}-{i}",
                task_type="binary",
            )
            for block in (86, 94, 95)
            for i in range(100)
        ]
        for k, arm in enumerate(scheduler.ARMS)
    }

    def pools(root: Path) -> Any:
        assert root == tmp_path
        return data, {"fixture": "training"}

    def sample(root: Path, record: dict[str, str], context: int, queries: int) -> Any:
        return tasks.challenge("conditional", int(record["identity"]), context, queries)

    monkeypatch.setattr(scheduler, "read_pools", pools)
    monkeypatch.setattr(trainer, "sample", sample)
    spec = dict(
        mixture="native,equal-weight",
        task="shared",
        profile="cpu",
        seed=36701,
        context=32,
        steps=2,
        queries=8,
        batch=4,
        lr=0.001,
        interval=1,
        validation=4,
        schedule_version=2,
    )
    old = scheduler.manifest(tmp_path, spec)
    copies = {old["training"][i]["identity"] for i in (0, 5)}

    def inspect(root: Path, record: dict[str, Any], context: int) -> str | None:
        assert root == tmp_path
        assert record["block"] == 86
        assert context == 32
        return "target_copy" if record["identity"] in copies else None

    monkeypatch.setattr(scheduler, "inspect", inspect)
    new = dict(spec, schedule_version=3, context_stage=[1, 64])
    plan = scheduler.manifest(tmp_path, new)
    assert plan["validation"] == old["validation"]
    assert plan["test"] == old["test"]
    assert scheduler.manifest(tmp_path, spec) == old
    assert "rejected" not in old
    assert [r["position"] for r in plan["rejected"]] == [0, 5]
    assert not copies.intersection(r["identity"] for r in plan["training"])
    assert Counter(r["arm"] for r in plan["training"]) == {"native": 4, "equal-weight": 4}
    assert all(
        r["vocabulary"] == "declared" for r in plan["training"] if r["arm"] == "equal-weight"
    )
    assert len(scheduler.extra_validation(tmp_path, new, plan, 4)) == 4
    first = tmp_path / "first"
    trainer.run(tmp_path, first, dict(spec, schedule_version=3, steps=1))
    extended = trainer.run(tmp_path, tmp_path / "extended", new, extend_from=first)
    direct = trainer.run(tmp_path, tmp_path / "direct", new)
    assert trainer.model.weight_fingerprint(direct) == trainer.model.weight_fingerprint(extended)
    with pytest.raises(ValueError, match="insufficient unique"):
        scheduler.manifest(tmp_path, dict(new, steps=50))


def test_simple_aliases_need_a_complete_one_to_one_column() -> None:
    labels = [str(i % 3) for i in range(60)]
    x = np.array([3.0, -5.0, 9.0] * 20).reshape(-1, 1)
    tags = np.ones_like(x)
    assert guard.screen(x, tags, [], labels, 32, True) is None
    assert guard.screen(x, tags, [], labels, 32, True, aliases=True) == "class_recode"
    x[-1] = -3
    assert guard.screen(x, tags, [], labels, 32, True, aliases=True) is None
    x[x == -3] = 9
    x[x == -5] = 9
    assert guard.screen(x, tags, [], labels, 32, True, aliases=True) is None
    y = np.arange(60).astype(float)
    nominal = (y % 3).reshape(-1, 1)
    assert (
        guard.screen(nominal, 3 * tags, ["u", "v", "w"], labels, 32, True, aliases=True)
        == "class_recode"
    )
    numeric = (3 - 0.21 * y).astype(np.float32).reshape(-1, 1)
    assert guard.screen(numeric, tags, [], y, 32, False) is None
    assert guard.screen(numeric, tags, [], y, 32, False, aliases=True) == "affine_recode"
    tags[-1] = 0
    assert guard.screen(numeric, tags, [], y, 32, False, aliases=True) is None
    tags[-1] = 1
    numeric[-2] += 0.01
    assert guard.screen(numeric, tags, [], y, 32, False, aliases=True) is None


def test_recode_replacement_matches_source_and_task_and_keeps_other_positions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = {
        arm: [
            dict(
                identity=f"{arm}-{block}-{i}",
                arm=arm,
                block=block,
                sha256=f"file-{arm}-{block}-{i}",
                source_sha256=f"s-{arm}-{block}-{i}",
                task_type=("binary", "multiclass", "regression")[i % 3],
            )
            for block in (86, 94, 95)
            for i in range(100)
        ]
        for arm in scheduler.ARMS
    }

    def pools(_root: Path) -> Any:
        return data, {"fixture": "training"}

    flagged: set[str] = set()

    short: set[str] = set()

    def screen(
        root: Path,
        record: dict[str, Any],
        context: int,
        *,
        aliases: bool = False,
        supports: tuple[int, ...] = (),
    ) -> str | None:
        assert record["block"] == 86
        if supports:
            assert aliases
            assert supports == (32, 64)
            if record["identity"] in short:
                return "support_target_copy"
        return "class_recode" if aliases and record["identity"] in flagged else None

    monkeypatch.setattr(scheduler, "read_pools", pools)
    monkeypatch.setattr(scheduler, "inspect", screen)

    def count(root: Path, row: dict[str, Any]) -> int:
        return {"binary": 2, "multiclass": 3, "regression": 0}[row["task_type"]]

    monkeypatch.setattr(scheduler, "class_count", count)
    prior = dict(
        mixture="native,history",
        task="shared",
        seed=36701,
        context=32,
        steps=4,
        queries=8,
        batch=4,
        validation=4,
        schedule_version=3,
    )
    v3 = scheduler.manifest(tmp_path, prior)
    flagged.update(v3["training"][i]["identity"] for i in (0, 1, 7))
    current = dict(prior, schedule_version=4, observation="discrete-v1")
    v4 = scheduler.manifest(tmp_path, current)
    assert v4["validation"] == v3["validation"]
    assert v4["test"] == v3["test"]
    assert [r["position"] for r in v4["rejected"]] == [0, 1, 7]
    assert len({r["source_sha256"] for r in v4["training"]}) == 16
    for before, after in zip(v3["training"], v4["training"], strict=True):
        assert after["identity"] not in flagged
        assert (after["arm"], after["task_type"]) == (before["arm"], before["task_type"])
        if before["identity"] not in flagged:
            assert before == after
    extended = scheduler.manifest(tmp_path, dict(current, steps=12))
    assert extended["training"][:16] == v4["training"]
    assert scheduler.manifest(tmp_path, prior) == v3
    assert len(scheduler.extra_validation(tmp_path, current, v4, 7)) == 7
    short.add(v4["training"][0]["identity"])
    short.add(v4["training"][2]["identity"])
    next_run = dict(current, support_screen="exact-v1", context_stage=[2, 64])
    revised = scheduler.manifest(tmp_path, next_run)
    assert revised["support_screen"] == "exact-v1"
    assert revised["validation"] == v4["validation"]
    assert revised["test"] == v4["test"]
    assert not {r["identity"] for r in revised["training"]} & (short | flagged)
    assert {
        r["identity"] for r in revised["rejected"] if r["reason"].startswith("support_")
    } == short
    assert scheduler.manifest(tmp_path, current) == v4
    with pytest.raises(ValueError, match="support"):
        scheduler.manifest(tmp_path, dict(next_run, schedule_version=3))
    with pytest.raises(ValueError, match="support"):
        scheduler.manifest(tmp_path, dict(next_run, support_screen="unknown"))
    flagged.update(str(r["identity"]) for r in data["native"])
    with pytest.raises(ValueError, match="replacement"):
        scheduler.manifest(tmp_path, current)


def test_replacement_preserves_active_classes_when_stored_capacity_is_ten(tmp_path: Path) -> None:
    directory = tmp_path / "native/pool/ready"
    directory.mkdir(parents=True)
    seed = 36701
    rng = np.random.default_rng([seed, scheduler.ARMS.index("native")])
    order = [int(i) for i in rng.permutation(4)]
    records: list[dict[str, Any]] = []
    for i in range(4):
        labels = 3 if i in (order[0], order[-2]) else 2
        meta = dict(
            episode_id=str(i),
            task_type="multiclass",
            context_count=3072,
            strings=[],
            context_targets=[str(j % labels) for j in range(3072)],
            classes=list(map(str, range(10))),
            query_targets=["9"] * 1024,
        )
        path = directory / f"{i}.npz"
        x = np.arange(4096, dtype=float).reshape(-1, 1)
        np.savez(
            path,
            metadata=np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8),
            values=x,
            tags=np.ones_like(x),
        )
        records.append(
            dict(
                arm="native",
                task_type="multiclass",
                block=86,
                identity=str(i),
                source_sha256=f"source-{i}",
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
        )
    original = [records[order[-1]], records[order[-2]]]
    split: dict[str, list[dict[str, Any]]] = {
        "training": original.copy(),
        "validation": [],
        "test": [],
    }
    spec = dict(mixture="native", seed=seed, context=96, task="shared")
    rejected: list[dict[str, Any]] = []
    scheduler.replace_aliases(
        tmp_path,
        {"native": records},
        spec,
        split,
        {r["identity"]: "class_recode" for r in original},
        rejected,
    )
    # Pop from the front. The first three-class spare belongs to the second slot.
    assert split["training"] == [records[order[1]], records[order[0]]]
