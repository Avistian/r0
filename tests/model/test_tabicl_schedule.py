"""One reproducible data plan across mixture and architecture experiments."""

import hashlib
import json
import sys
from collections import Counter
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from r0.modules import delivery
from r0.modules.episodes import CompactPredictorView, Episode, Feature, Row
from r0.modules.model import Prediction

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
scheduler = import_module("mixture367.mixture_schedule")
trainer = import_module("mixture367.tabicl_train")
tasks = import_module("mixture367.context_tasks")


def pools() -> dict[str, list[dict[str, Any]]]:
    return {
        arm: [
            dict(
                identity=str(index * 100000 + block * 1000 + i),
                sha256=f"payload-{arm}-{block}-{i}",
                source_sha256=f"{arm}-{block}-{i}",
                block=block,
                arm=arm,
                task_type="regression" if i % 2 else "binary",
            )
            for block in (86, 94, 95)
            for i in range(200)
        ]
        for index, arm in enumerate(scheduler.ARMS)
    }


def config() -> dict[str, Any]:
    return dict(
        mixture="history=1,native=3",
        data_seed=10,
        profile="cpu",
        task="shared",
        seed=7,
        context=32,
        queries=8,
        lr=0.001,
        batch=4,
        steps=2,
        interval=1,
        validation=4,
    )


def test_replacements_prefer_an_independent_source_to_one_shared_with_another_arm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = pools()
    spec = config()
    native = data["native"][:200]
    np.random.default_rng([10, scheduler.ARMS.index("native")]).shuffle(native)
    options = [r for r in native if r["task_type"] == "regression"]
    first, alternative, flagged = options[0], options[1], options[-1]
    later = data["history"][1]
    later["source_sha256"] = first["source_sha256"]
    split = dict(training=[flagged, later], validation=[], test=[])

    def accept(*args: object, **kwargs: object) -> None:
        return None

    monkeypatch.setattr(scheduler, "inspect", accept)
    scheduler.replace_aliases(
        tmp_path, data, spec, split, {flagged["identity"]: "affine_recode"}, []
    )
    assert split["training"] == [alternative, later]


def test_order_independent_of_architecture_and_holdouts_independent_of_training() -> None:
    data = pools()
    spec = config()
    original = scheduler.schedule(data, spec)
    assert Counter(row["arm"] for row in original["training"]) == {"native": 6, "history": 2}
    assert [row["arm"] for row in original["validation"]] == list(scheduler.ARMS)
    assert original == scheduler.schedule(data, dict(spec, profile="paper", seed=3))
    for override in (dict(mixture="nine-wide"), dict(data_seed=111)):
        other = scheduler.schedule(data, dict(spec, **override))
        assert other["training"] != original["training"]
        assert other["validation"] == original["validation"]
        assert other["test"] == original["test"]
    for part, block in (("training", 86), ("validation", 94), ("test", 95)):
        assert {r["block"] for r in original[part]} == {block}
    for task in ("classification", "regression"):
        plan = scheduler.schedule(data, dict(spec, task=task))
        assert all(
            (r["task_type"] == "regression") == (task == "regression")
            for rows in plan.values()
            for r in rows
        )


def test_bad_publication_or_truncated_mixture_fails() -> None:
    data = pools()
    with pytest.raises(ValueError, match="too few draws"):
        scheduler.schedule(data, dict(config(), mixture="native=100,history=1"))
    for row in data["native"]:
        row["sha256"] = "repeated"
    with pytest.raises(ValueError, match="duplicate table"):
        scheduler.schedule(data, config())


def test_deduplicate_across_arms_and_splits_and_never_repeat_on_shortage() -> None:
    seen = {"reserved"}
    data = {
        "history": [dict(source_sha256="only"), dict(source_sha256="reserved")],
        "nine-wide": [dict(source_sha256="only"), dict(source_sha256="other")],
    }
    shares = scheduler.weights("history,nine-wide")
    rows = scheduler.draw(data, shares, 2, 12, seen)
    assert [r["source_sha256"] for r in rows] == ["only", "other"]
    with pytest.raises(ValueError, match="insufficient unique"):
        scheduler.draw(data, shares, 3, 12, {"reserved"})
    for invalid in ("native=0", "history,history", "revised-split", "other", "native=-1"):
        with pytest.raises(ValueError, match="distinct active arms"):
            scheduler.weights(invalid)


@pytest.fixture
def fixture_pool(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def sample(pool: Path, record: dict[str, str], context: int, queries: int) -> Any:
        return tasks.challenge("conditional", int(record["identity"]), context, queries)

    def read_pools(root: Path) -> Any:
        assert root == tmp_path
        return pools(), {"fixture": "v1"}

    monkeypatch.setattr(scheduler, "read_pools", read_pools)
    monkeypatch.setattr(trainer, "sample", sample)


@pytest.mark.usefixtures("fixture_pool")
def test_recovery_checks_exact_draws_and_rejects_untracked_warm_starts(tmp_path: Path) -> None:
    spec = config()
    run = tmp_path / "run"
    with pytest.raises(ValueError, match="fresh weights"):
        trainer.run(tmp_path, run, spec, initial=tmp_path / "prior.npz")
    trainer.run(tmp_path, run, spec, stop=1)
    path = run / "schedule.json"
    assert scheduler.digest(json.loads(path.read_bytes())) == scheduler.digest(
        scheduler.manifest(tmp_path, spec)
    )
    with pytest.raises(ValueError, match="changed training"):
        trainer.run(tmp_path, run, dict(spec, mixture="native"), resume=True)
    trainer.run(tmp_path, run, spec, resume=True)
    history = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert history[0]["training_means"] == {}
    assert history[-1]["tables"] == 8
    assert history[-1]["query_targets"] == 64
    assert history[-1]["training_counts"] == {"cross_entropy": 4}
    assert history[-1]["training_means"]["cross_entropy"] == history[-1]["training_loss"]
    path.write_text("{}")
    with pytest.raises(ValueError, match="changed training"):
        trainer.run(tmp_path, run, spec, resume=True)


def test_permutation_breaks_row_label_pairs_only() -> None:
    validation = import_module("mixture367.mixture_validation")
    y = ("a", "b") * 16
    view = CompactPredictorView(
        "binary",
        (Feature("x", "continuous"),),
        np.arange(64, dtype=np.float32).reshape(-1, 1),
        np.ones((64, 1), dtype=np.uint8),
        (),
        tuple(map(str, range(64))),
        32,
        y,
        ("a", "b"),
        "declared",
    )
    changed = validation.shuffled(view, 11)
    assert changed.context_targets != y
    assert Counter(changed.context_targets) == Counter(y)
    assert changed.row_ids == view.row_ids
    assert np.array_equal(changed.values, view.values)
    assert np.array_equal(changed.tags, view.tags)

    def copy_labels(data: CompactPredictorView) -> Prediction:
        probs = torch.tensor([[float(t == k) for k in data.classes] for t in data.context_targets])
        return Prediction(data.query_ids, data.classes, probs, probs)

    records = [dict(arm="native", identity="x", source_sha256="b" * 64)]

    def read(record: dict[str, str]) -> tuple[CompactPredictorView, tuple[str, ...]]:
        assert record == records[0]
        return view, y

    report = validation.check_context(copy_labels, records, read)
    assert report["summary"]["binary"]["constant"] == 0.5
    assert report["summary"]["binary"]["aligned"] == 0
    assert report["summary"]["binary"]["shuffled"] > 0.5
    assert report["summary"]["binary"]["aligned_wins"] == 1


def test_extra_validation_preserves_original_exposure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def read_pools(root: Path) -> Any:
        assert root == tmp_path
        return pools(), {"fixture": "v1"}

    monkeypatch.setattr(scheduler, "read_pools", read_pools)
    spec = config()
    manifest = scheduler.manifest(tmp_path, spec)
    extra = scheduler.extra_validation(tmp_path, spec, manifest, 12)
    suffix = scheduler.extra_validation(tmp_path, spec, manifest, 8, skip=4)
    assert suffix == extra[4:]
    with pytest.raises(ValueError, match="nonnegative"):
        scheduler.extra_validation(tmp_path, spec, manifest, 3, skip=-1)
    assert len(extra) == 12
    assert Counter(row["arm"] for row in extra) == {k: 3 for k in scheduler.ARMS}
    excluded = {
        r["source_sha256"] for key in ("training", "validation", "test") for r in manifest[key]
    }
    assert not excluded.intersection(row["source_sha256"] for row in extra)
    assert all(r["block"] == 94 for r in extra)
    with pytest.raises(ValueError, match="original schedule"):
        scheduler.extra_validation(tmp_path, spec, dict(manifest, training=[]), 12)
    with pytest.raises(ValueError, match="positive"):
        scheduler.extra_validation(tmp_path, spec, manifest, 0)


@pytest.mark.usefixtures("fixture_pool")
def test_extension_matches_uninterrupted_weights_metrics_and_optimizer(tmp_path: Path) -> None:
    prefix = dict(config(), init="labels", checkpoint_activations=True)
    spec = dict(prefix, steps=4)
    parent, extended, full = [tmp_path / name for name in ("parent", "extended", "full")]
    trainer.run(tmp_path, full, spec)
    trainer.run(tmp_path, parent, prefix)
    before = {p.name: p.read_bytes() for p in parent.iterdir()}
    trainer.run(tmp_path, extended, spec, extend_from=parent, stop=3)
    assert before == {p.name: p.read_bytes() for p in parent.iterdir()}
    parent.rename(tmp_path / "archived")
    trainer.run(tmp_path, extended, spec, resume=True)
    state = torch.load(extended / "checkpoint.pt", weights_only=True)
    baseline = torch.load(full / "checkpoint.pt", weights_only=True)
    assert state["extensions"] == [
        dict(
            step=2,
            checkpoint_sha256=hashlib.sha256(before["checkpoint.pt"]).hexdigest(),
            schedule_sha256=hashlib.sha256(before["schedule.json"]).hexdigest(),
            fingerprint=torch.load(tmp_path / "archived/checkpoint.pt", weights_only=True)[
                "fingerprint"
            ],
        )
    ]
    assert [r["step"] for r in state["history"]] == list(range(5))
    assert state["fingerprint"] == baseline["fingerprint"]
    torch.testing.assert_close(state["optimizer"], baseline["optimizer"], rtol=0, atol=0)
    for name in ("metrics.jsonl", "schedule.json"):
        assert (extended / name).read_bytes() == (full / name).read_bytes()
    with np.load(extended / "inference.npz") as a, np.load(full / "inference.npz") as b:
        assert a.files == b.files
        for key in a.files:
            np.testing.assert_array_equal(a[key], b[key])


@pytest.mark.usefixtures("fixture_pool")
def test_extension_rejects_changed_plan_or_unfinished_parent(tmp_path: Path) -> None:
    parent, out = tmp_path / "base", tmp_path / "new"
    base = config()
    spec = dict(base, steps=4)
    trainer.run(tmp_path, parent, base, stop=1)
    with pytest.raises(ValueError, match="completed shorter"):
        trainer.run(tmp_path, out, spec, extend_from=parent)
    trainer.run(tmp_path, parent, base, resume=True)
    with pytest.raises(ValueError, match="completed shorter"):
        trainer.run(tmp_path, out, base, extend_from=parent)
    for change in (
        dict(lr=0.005),
        dict(profile="small"),
        dict(seed=8),
        dict(data_seed=11),
        dict(task="regression"),
        dict(init="labels"),
        dict(schedule_version=2),
        dict(checkpoint_activations=True),
        dict(mixture="native"),
    ):
        with pytest.raises(ValueError, match="original schedule"):
            trainer.run(tmp_path, out, dict(spec, **change), extend_from=parent)
    for kwargs in (dict(resume=True), dict(initial=parent / "inference.npz")):
        with pytest.raises(ValueError, match="extend a mixture"):
            trainer.run(tmp_path, out, spec, extend_from=parent, **kwargs)
    with pytest.raises(ValueError, match="extend a mixture"):
        trainer.run(
            tmp_path, out, {k: v for k, v in spec.items() if k != "mixture"}, extend_from=parent
        )
    state = torch.load(parent / "checkpoint.pt", weights_only=True)
    state["fingerprint"] = "changed"
    torch.save(state, parent / "checkpoint.pt")
    with pytest.raises(ValueError, match="changed model weights"):
        trainer.run(tmp_path, out, spec, extend_from=parent)
    (parent / "schedule.json").write_text("{}")
    with pytest.raises(ValueError, match="original schedule"):
        trainer.run(tmp_path, out, spec, extend_from=parent)
    assert not out.exists()


def test_query_prefix_and_declared_equal_weight_vocabulary(tmp_path: Path) -> None:
    # Mimic a real mixed training episode. A rare declared class is absent
    # from context and first appears after the short query prefix.
    path = tmp_path / "equal-weight/pool/ready/rare.npz"
    path.parent.mkdir(parents=True)
    rows = tuple(Row(str(i), (float(i),)) for i in range(4096))

    def publish(first: str) -> dict[str, str]:
        source = Episode(
            "rare",
            "rare",
            "multiclass",
            (Feature("x", "continuous"),),
            rows[:3072],
            ("2", "7") * 1536,
            rows[3072:],
            (first,) + ("2",) * 1022 + ("9",),
            ("2", "7", "9"),
            "declared source vocabulary",
        )
        delivery.write_episode(path, source, available_bytes=2**20)
        return dict(
            identity="rare",
            arm="equal-weight",
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )

    record = publish("7")
    legacy, _ = trainer.sample(tmp_path, record, 96, 32)
    assert legacy.task_type == "binary"
    assert legacy.classes == ("2", "7")
    with pytest.raises(ValueError, match="outside declared"):
        trainer.sample(tmp_path, record, 96, 1024)
    declared = dict(record, vocabulary="declared")
    view, y = trainer.sample(tmp_path, declared, 96, 32)
    full, labels = trainer.sample(tmp_path, declared, 96, 1024)
    assert full.classes == view.classes == ("2", "7", "9")
    assert labels[-1] == "9"
    assert y[0] == "7"
    assert view.task_type == "multiclass"
    record = publish("9")
    mutated, targets = trainer.sample(tmp_path, dict(record, vocabulary="declared"), 96, 32)
    assert mutated.classes == view.classes
    assert mutated.context_targets == view.context_targets
    assert mutated.row_ids == view.row_ids
    np.testing.assert_array_equal(mutated.values, view.values)
    assert targets[0] == "9"
    with pytest.raises(ValueError, match="outside declared"):
        trainer.sample(tmp_path, record, 96, 32)


@pytest.mark.usefixtures("fixture_pool")
def test_mixture_version_pins_only_the_equal_weight_schema(tmp_path: Path) -> None:
    spec = dict(config(), mixture="native,history,nine-wide,equal-weight")
    v1 = scheduler.manifest(tmp_path, spec)
    v2 = scheduler.manifest(tmp_path, dict(spec, schedule_version=2))
    assert v1["version"] == 1
    assert v2["version"] == 2
    for part in ("training", "validation", "test"):
        for old, new in zip(v1[part], v2[part], strict=True):
            if old["arm"] == "equal-weight":
                assert new == dict(old, vocabulary="declared")
            else:
                assert old == new
    with pytest.raises(ValueError, match="version"):
        scheduler.manifest(tmp_path, dict(spec, schedule_version=999))


def test_cli_defaults_to_declared_and_inherits_parent_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    specs: list[dict[str, Any]] = []

    def capture(pool: Path, out: Path, spec: dict[str, Any], device: str, **kwargs: Any) -> None:
        specs.append(spec)

    monkeypatch.setattr(trainer, "run", capture)
    args = ["train", "--pool", str(tmp_path), "--out", str(tmp_path), "--mixture", "native"]
    for flags in ([], ["--schedule-version", "1"], ["--resume"], ["--extend-from", str(tmp_path)]):
        (tmp_path / "schedule.json").write_text('{"version":1}')
        monkeypatch.setattr(sys, "argv", args + flags)
        trainer.main()
    assert specs[0]["schedule_version"] == 2
    assert all("schedule_version" not in spec for spec in specs[1:])


@pytest.mark.usefixtures("fixture_pool")
def test_long_context_switch_matches_split_and_resumed_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = dict(config(), schedule_version=2)
    spec = dict(base, steps=4, context_stage=[2, 64])
    plan = scheduler.manifest(tmp_path, spec)
    fixed = scheduler.manifest(tmp_path, dict(base, steps=4))
    assert plan == dict(fixed, context_stage=[2, 64])
    assert scheduler.digest(plan) != scheduler.digest(fixed)
    seen: list[tuple[int, int, int]] = []
    original = trainer.sample

    def trace(root: Path, record: dict[str, Any], context: int, queries: int) -> Any:
        seen.append((record["block"], context, queries))
        return original(root, record, context, queries)

    monkeypatch.setattr(trainer, "sample", trace)
    full, prefix, split = (tmp_path / key for key in ("full", "prefix", "split"))
    trainer.run(tmp_path, full, spec)
    assert [(n, q) for block, n, q in seen if block == 86] == [(32, 8)] * 8 + [(64, 8)] * 8
    assert [(n, q) for block, n, q in seen if block == 94] == [(32, 8)] * 20
    trainer.run(tmp_path, prefix, base)
    trainer.run(tmp_path, split, spec, extend_from=prefix, stop=3)
    with pytest.raises(ValueError, match="changed training"):
        trainer.run(tmp_path, split, dict(spec, context_stage=[2, 65]), resume=True)
    trainer.run(tmp_path, split, spec, resume=True)
    assert (full / "metrics.jsonl").read_bytes() == (split / "metrics.jsonl").read_bytes()
    state = torch.load(split / "checkpoint.pt", weights_only=True)
    assert (
        state["fingerprint"] == torch.load(full / "checkpoint.pt", weights_only=True)["fingerprint"]
    )
    assert state["history"][-1]["context_rows"] == 8 * (32 + 64)
    assert state["history"][-1]["query_targets"] == 16 * 8
    with pytest.raises(ValueError, match="original schedule"):
        trainer.run(
            tmp_path, tmp_path / "bad", dict(spec, context_stage=[1, 64]), extend_from=prefix
        )
    with pytest.raises(ValueError, match="original schedule"):
        trainer.run(
            tmp_path,
            tmp_path / "bad",
            dict(spec, steps=5, context_stage=[4, 64]),
            extend_from=split,
        )
    trainer.run(tmp_path, tmp_path / "continued", dict(spec, steps=5), extend_from=split)


@pytest.mark.usefixtures("fixture_pool")
def test_invalid_context_stages_fail_before_training(tmp_path: Path) -> None:
    spec = dict(config(), schedule_version=2)
    for stage in ([0, 64], [2, 64], [1, 32], [1, 3073], [1], [True, 128]):
        with pytest.raises(ValueError, match="longer context"):
            scheduler.manifest(tmp_path, dict(spec, context_stage=stage))
    with pytest.raises(ValueError, match="schedule v2"):
        scheduler.manifest(tmp_path, dict(config(), context_stage=[1, 80]))
    del spec["mixture"]
    with pytest.raises(ValueError, match="require a mixture"):
        trainer.run(tmp_path, tmp_path / "bad", dict(spec, context_stage=[1, 80]))
