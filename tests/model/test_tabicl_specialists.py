"""The paper-shaped baseline uses separate transformer weights for the two task types."""

import hashlib
import json
import shutil
import sys
from dataclasses import asdict, replace
from importlib import import_module
from pathlib import Path
from typing import Any

import pytest
import torch

from r0.modules import model
from r0.modules.episodes import Feature, PredictorView, Row

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
train = import_module("mixture367.tabicl_train")
transfer = import_module("mixture367.tabicl_transfer")


def settings() -> dict[str, Any]:
    return dict(
        mixture="native",
        schedule_version=3,
        task="shared",
        profile="cpu",
        init="labels",
        seed=36701,
        context=16,
        queries=4,
        batch=4,
        steps=3,
        validation=2,
        lr=0.0005,
        interval=1,
        separate_tasks=True,
    )


def example(kind: str, offset: int, reverse: bool = False) -> tuple[PredictorView, tuple[Any, ...]]:
    rows = tuple(Row(str(i), (float((i + offset) % 9), float(i % 2))) for i in range(20))
    features = (Feature("value", "continuous"), Feature("flag", "continuous"))
    if kind == "classification":
        labels = tuple("a" if (i + offset) % 9 < 4 else "b" for i in range(20))
        return PredictorView(
            "binary", features, rows[:16], labels[:16], rows[16:], ("a", "b"), "fixture"
        ), labels[16:]
    sign = -1 if reverse else 1
    y = tuple(float(sign * (i + offset) % 9) for i in range(20))
    return PredictorView("regression", features, rows[:16], y[:16], rows[16:], (), None), y[16:]


def test_export_interrupted_while_writing_second_model_can_be_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = settings()
    net = train.build(config, "cpu")
    export = train.tabicl_specialists.export
    actual = model.save_tabicl

    def fail(model_to_save: model.TabICLv2, path: Path) -> None:
        if path.name == "regression.npz":
            path.write_bytes(b"partial")
            raise TimeoutError("interrupted regression")
        actual(model_to_save, path)

    with monkeypatch.context() as broken:
        broken.setattr(model, "save_tabicl", fail)
        with pytest.raises(TimeoutError, match="regression"):
            export(tmp_path, config, net)
    assert not list(tmp_path.iterdir())
    export(tmp_path, config, net)
    assert {p.name for p in tmp_path.iterdir()} == {"classification.npz", "regression.npz"}


def test_task_routing_is_identical_to_one_ordinary_transformer_per_table() -> None:
    config = settings()
    both = train.build(config, "cpu")
    assert set(both.config) == {"classification", "regression"}
    for kind in ("classification", "regression"):
        spec = dict(config, task=kind, separate_tasks=False)
        single = train.build(spec, "cpu")
        view, _ = example(kind, 1)
        assert both.config[kind] == single.config
        assert single.config.encoding == "rank"
        assert torch.equal(both(view).raw, single(view).raw)
        assert single.support is None
        assert single.readout is None
        assert single.relative is None
    with pytest.raises(ValueError, match="shared"):
        train.build(dict(config, task="classification"), "cpu")


@pytest.mark.parametrize("task", ["binary", "multiclass", "regression"])
def test_offline_prediction_loads_only_the_requested_transformer(
    tmp_path: Path, task: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cli = import_module("mixture367.tabicl_predict")
    kind = "regression" if task == "regression" else "classification"
    view, _ = example(kind, 1)
    if task == "multiclass":
        view = replace(
            view,
            task_type="multiclass",
            context_targets=tuple("abc"[i % 3] for i in range(len(view.context))),
            classes=("a", "b", "c"),
        )
    table = tmp_path / "table.json"
    table.write_text(json.dumps(asdict(view)))
    predictor = train.build(dict(settings(), task=kind, separate_tasks=False), "cpu").eval()
    weights = tmp_path / f"{kind}.npz"
    model.save_tabicl(predictor, weights)
    # No training checkpoint or other task's weights are present.
    for location in (weights, tmp_path):
        argv = ["predict", "--input", str(table), "--weights", str(location)]
        monkeypatch.setattr(sys, "argv", argv)
        cli.main()
        answer = json.loads(capsys.readouterr().out)
        assert answer["query_ids"] == list(view.query_ids)
        with torch.inference_mode():
            expected = predictor(view).values
        if view.classes:
            assert answer["classes"] == list(view.classes)
            assert answer["probabilities"] == expected.tolist()
        else:
            assert answer["predictions"] == expected[:, 0].tolist()


def replay_remote_stop(
    parent: Path, interrupted: Path, spec: dict[str, Any], plan: dict[str, Any]
) -> Path:
    resume = import_module("mixture367.reference_resume")
    key = "a" * 32
    ledger = parent / "ledger"
    src = parent / key
    segment = "segment_steps" in spec
    archive = src if segment else src / "interrupted"
    shutil.copytree(interrupted, archive)
    schedule_digest = train.mixture_schedule.digest(plan)
    audit = dict(schedule=plan, spec=spec, schedule_sha256=schedule_digest)
    (archive / "audit.json").write_text(json.dumps(audit))
    fingerprints = {
        file.relative_to(archive).as_posix(): hashlib.sha256(file.read_bytes()).hexdigest()
        for file in archive.rglob("*")
        if file.is_file()
    }
    (archive / "manifest.json").write_text(json.dumps(fingerprints))
    receipt = dict(
        app="r0-367-tabicl-probe",
        mode="EXECUTE_REQUESTED",
        revision="1" * 40,
        environment="r0-367",
        evidence_key=key,
        evidence_volume="r0-367-evidence",
        audit_sha256=fingerprints["audit.json"],
        spec=spec,
        schedule_sha256=schedule_digest,
        probe=True,
        diagnostic_only=True,
        modeled_usd="1.98",
    )
    if segment:
        receipt["segment"] = dict(start_step=0, end_step=1, total_steps=3)
    (src / "submission.json").write_text(json.dumps(receipt))
    (src / "app.json").write_text(json.dumps(dict(revision="1" * 40, app_id="ap-test")))
    ledger.write_text("")
    with pytest.raises(ValueError, match="reservation"):
        resume.prepare(src, ledger, spec)
    ledger.write_text(json.dumps(receipt) + "\n")
    with pytest.raises(ValueError, match="different"):
        resume.prepare(src, ledger, dict(spec, seed=spec["seed"] + 1))
    recovered = resume.prepare(src, ledger, spec)
    assert recovered["continuation"]["step"] == 1
    assert recovered["schedule"] == plan
    if segment:
        assert "measurement.json" not in recovered["continuation"]["files"]
        assert "regression.npz" not in recovered["continuation"]["files"]
        measurement = archive / "measurement.json"
        original = measurement.read_bytes()
        measurement.write_bytes(b"{}")
        with pytest.raises(ValueError, match="digest"):
            resume.prepare(src, ledger, spec)
        measurement.write_bytes(original)
    old = parent / "remote" / key
    shutil.copytree(archive, old)
    restored = parent / "restored"
    assert resume.restore(old.parent, restored, recovered) == 1
    (old / "checkpoint.pt").write_bytes(b"bad")
    with pytest.raises(ValueError, match="digest"):
        resume.restore(old.parent, parent / "bad", recovered)
    (archive / "metrics.jsonl").write_text("")
    with pytest.raises(ValueError, match="digest"):
        resume.prepare(src, ledger, spec)
    return restored


@pytest.mark.parametrize("recipe", ["legacy", "fp32", "bf16", "snapshot", "segment"])
def test_task_weights_are_independent_exactly_resumable_and_separately_deployable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recipe: str
) -> None:
    kinds = ["classification", "regression"] * 2 + ["regression"] * 4 + ["classification"] * 4
    records = [
        dict(
            identity=str(i), arm="native", task_type="regression" if k == "regression" else "binary"
        )
        for i, k in enumerate(kinds + ["classification", "regression"])
    ]

    def schedule(pool: Path, spec: dict[str, Any], *, progress: bool = False) -> Any:
        return dict(training=records[:12], validation=records[12:], test=[], publications={})

    changed = False

    def sample(pool: Path, row: dict[str, str], context: int, queries: int) -> Any:
        kind = "regression" if row["task_type"] == "regression" else "classification"
        return example(kind, int(row["identity"]), changed)

    monkeypatch.setattr(train.mixture_schedule, "manifest", schedule)
    monkeypatch.setattr(train, "sample", sample)
    spec = settings()
    if recipe != "legacy":
        spec.update(
            init="default",
            v2_layout=True,
            optimizer="muon-v2",
            loss_recipe="v2",
            lr_schedule="cosine",
            gradient_clip=10.0,
            checkpoint_activations=True,
        )
    if recipe in ("bf16", "snapshot"):
        spec.update(precision="bf16", checkpoint_above=2)
    if recipe == "snapshot":
        spec.update(optimizer="muon-v2-fp32", snapshot_step=1, interval=2)
        for value in (0, 3, 4, True):
            with pytest.raises(ValueError, match="snapshot"):
                train.run(tmp_path, tmp_path / "invalid", dict(spec, snapshot_step=value))
    if recipe == "segment":
        spec.update(optimizer="muon-v2-fp32", segment_steps=1, table_batch_columns=64)
    direct = tmp_path / "direct"
    trained = train.run(tmp_path, direct, spec)
    pair, plan, metadata = transfer.load_run(direct)
    assert metadata["spec"] == spec
    assert plan["training"] == records[:12]
    assert not (direct / "inference.npz").exists()
    for kind in ("classification", "regression"):
        net = model.load_tabicl(direct / f"{kind}.npz")
        view, _ = example(kind, 4)
        assert torch.equal(trained(view).raw, net(view).raw)
        assert torch.equal(pair(view).raw, net(view).raw)
    resumed = tmp_path / "resumed"
    stopped = train.run(tmp_path, resumed, spec, stop=1)
    if recipe == "segment":
        train.tabicl_specialists.export(resumed, spec, stopped)
        measurement = dict(
            status="SEGMENT_COMPLETE",
            diagnostic_only=True,
            spec=spec,
            steps=1,
            start_step=0,
            tables=4,
            measured_tables=4,
            query_targets=16,
            fingerprint=model.weight_fingerprint(stopped),
            schedule_sha256=train.mixture_schedule.digest(plan),
        )
        (resumed / "measurement.json").write_text(json.dumps(measurement))
        with pytest.raises(ValueError, match="completed"):
            transfer.load_run(resumed)
        partial, _, meta = transfer.load_run(resumed, step=1)
        assert model.weight_fingerprint(partial) == measurement["fingerprint"]
        assert meta["step"] == 1
    if recipe in ("snapshot", "segment"):
        resumed = replay_remote_stop(tmp_path, resumed, spec, plan)
    replayed = train.run(tmp_path, resumed, spec, resume=True, expected_schedule=plan)
    assert model.weight_fingerprint(replayed) == model.weight_fingerprint(trained)
    assert (resumed / "metrics.jsonl").read_bytes() == (direct / "metrics.jsonl").read_bytes()
    events = list(map(json.loads, (direct / "metrics.jsonl").read_text().splitlines()))
    assert [r["step"] for r in events] == [0, 1, 2, 3]
    assert events[-1]["tables"] == 12
    assert events[-1]["query_targets"] == 48
    if recipe == "snapshot":
        earlier, same_plan, info = transfer.load_run(direct, step=1)
        assert info["step"] == 1
        assert same_plan == plan
        assert info["fingerprint"] == events[1]["snapshot_fingerprint"]
        assert info["fingerprint"] == model.weight_fingerprint(stopped)
        assert info["fingerprint"] == model.weight_fingerprint(earlier)
        assert info["fingerprint"] != metadata["fingerprint"]
        assert info["schedule_sha256"] == metadata["schedule_sha256"]
        with pytest.raises(ValueError, match="snapshot"):
            transfer.load_run(direct, step=2)
        (direct / "step-1/regression.npz").write_bytes((direct / "regression.npz").read_bytes())
        with pytest.raises(ValueError, match="snapshot"):
            transfer.load_run(direct, step=1)
    changed = True
    second = train.run(tmp_path, tmp_path / "other", spec)
    assert model.weight_fingerprint(trained.classification) == model.weight_fingerprint(
        second.classification
    )
    assert model.weight_fingerprint(trained.regression) != model.weight_fingerprint(
        second.regression
    )
    (direct / "regression.npz").write_bytes((tmp_path / "other/regression.npz").read_bytes())
    with pytest.raises(ValueError, match="weights differ"):
        transfer.load_run(direct)


def test_checkpoint_only_the_wider_tables_and_preserve_legacy_behavior() -> None:
    config = settings()
    model_pair = train.build(config, "cpu")
    net = model_pair.classification
    columns, rows = net.column, net.row
    enabled = dict(config, checkpoint_activations=True)
    limited = dict(enabled, checkpoint_above=96)
    for spec, width, expected in (
        (config, 512, False),
        (enabled, 1, True),
        (limited, 96, False),
        (limited, 97, True),
        (limited, 512, True),
    ):
        with train.activation_context(net, spec, width):
            assert (net.column is not columns) == expected
            assert (net.row is not rows) == expected
        assert net.column is columns
        assert net.row is rows
    for invalid in (
        dict(config, checkpoint_above=96),
        dict(enabled, checkpoint_above=-1),
        dict(enabled, checkpoint_above=True),
    ):
        with pytest.raises(ValueError, match="checkpoint"):
            train.activation_context(net, invalid, 8)
