"""Cross-check packed training episodes against the public predictor and the #367 losses."""

from importlib import import_module
from pathlib import Path
from typing import Any

import pytest
import torch

from r0.modules import model
from r0.modules.episodes import Feature, PredictorView, Row


@pytest.fixture
def frozen(architecture35_scripts: None) -> Any:
    return import_module("architecture35.frozen")


@pytest.mark.parametrize("classification", [True, False])
def test_cached_rank_inputs_and_targets_match_the_original_episode(
    frozen: Any, tmp_path: Path, classification: bool
) -> None:
    target = ("y", "x") if classification else (1.25, 4.5)
    view = PredictorView(
        "binary" if classification else "regression",
        (Feature("city", "categorical"), Feature("x", "continuous")),
        tuple(Row(str(i), ("A" if i % 2 else "B", float(i))) for i in range(13)),
        tuple(target[i % 2] for i in range(13)),
        (Row("u", ("C", 0.1)), Row("v", (None, 0.2))),
        ("y", "x") if classification else (),
        "fixture" if classification else None,
    )
    spec = model.TabICLv2Config(
        "classification" if classification else "regression", "cpu", v2_layout=True
    )
    net = model.TabICLv2(spec, rng=torch.Generator().manual_seed(7))
    expected = net(view)
    path = tmp_path / "ranks"
    with path.open("xb") as file:
        entry = frozen.write(file, view, target)
    data = frozen.read(path, frozen.sha(path), "cpu")
    values, support, labels = frozen.unpack(data, entry, 13, 2)
    raw = net.forward_prepared_tables(values, support)
    torch.testing.assert_close(raw[0], expected.raw)
    reference = import_module("mixture367.tabicl_specialists")
    learner = import_module("graph_supply.learner")
    torch.testing.assert_close(learner.loss(raw, labels), reference.v2_loss(expected, target))
    with pytest.raises(ValueError, match="digest"):
        frozen.read(path, "f" * 64, "cpu")


def test_cache_order_follows_the_manifest_and_rejects_missing_or_duplicate_views(
    frozen: Any,
) -> None:
    records = [dict(identity=i, window=j, class_order=[1, 0]) for i in ("x", "y") for j in (0, 1)]
    order = [records[i] for i in (0, 2, 3, 1)]
    assert frozen.permutation(records, order) == [0, 2, 3, 1]
    with pytest.raises(ValueError, match="different training"):
        frozen.permutation(records, [*order[:-1], order[0]])
    with pytest.raises(ValueError, match="different training"):
        frozen.permutation(records, [*order[:-1], dict(order[-1], class_order=[0, 1])])


def test_only_the_two_frozen_orders_are_accepted(frozen: Any, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="seed"):
        frozen.Stream(tmp_path, 36703, "cpu")
    (tmp_path / "cache.json").write_text('{"orders":{"36701":[]}}')
    with pytest.raises(ValueError, match="manifest"):
        frozen.Stream(tmp_path, 36701, "cpu")


def paired_batch() -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    rng = torch.Generator().manual_seed(751)
    entries: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for i, width in enumerate([3, 5, 6, 2]):
        x = torch.randn(1, 21, width, generator=rng)
        y = torch.randint(0, 3, (1, 21), generator=rng) if i < 3 else x[..., 0]
        entries.append((x, y[:, :16], y[:, 16:]))
    return entries


@pytest.mark.parametrize("arm", ["tabicl", "axial", "latent-row", "induced-icl"])
@pytest.mark.parametrize("method", ["original", "scaled", "muon"])
def test_resume_preserves_paired_weights_optimizer_and_refuses_a_different_arm(
    frozen: Any, tmp_path: Path, arm: str, method: str
) -> None:
    train = import_module("architecture35.train")
    recipe = train.Recipe(arm, 36701, "cpu", 4, method)
    assert train.Recipe.decode(recipe.record()) == recipe
    state = train.Run(recipe, "cpu")
    batch = paired_batch()
    metrics = state.update(batch)
    assert metrics["cross_entropy"] > 0
    assert metrics["pinball"] > 0
    assert metrics["step"] == 1
    checkpoint = tmp_path / "next.pt"
    state.save(checkpoint)
    state.update(batch)
    other = train.Run(recipe, "cpu")
    other.resume(checkpoint, 1)
    other.update(batch)
    assert model.weight_fingerprint(state.net) == model.weight_fingerprint(other.net)
    assert other.step == 2
    with pytest.raises(ValueError, match="resume"):
        other.resume(checkpoint, 2)
    wrong = train.Recipe("tabicl" if arm != "tabicl" else "axial", 36701, "cpu", 4)
    with pytest.raises(ValueError, match="resume"):
        train.Run(wrong, "cpu").resume(checkpoint, 1)
    alternate = train.Recipe(arm, 36701, "cpu", 4, "scaled" if method != "scaled" else "muon")
    with pytest.raises(ValueError, match="resume"):
        train.Run(alternate, "cpu").resume(checkpoint, 1)


def test_gradient_guard_and_single_task_updates(frozen: Any) -> None:
    train = import_module("architecture35.train")
    state = train.Run(train.Recipe("tabicl", 36702, "cpu", 4), "cpu")
    batch = paired_batch()
    before = model.weight_fingerprint(state.net.regression)
    state.update(batch[:3])
    assert model.weight_fingerprint(state.net.regression) == before
    assert state.counts == {"classification": 1, "regression": 0}
    assert not any(state.optim.state.get(p) for p in state.net.regression.parameters())
    initial = model.weight_fingerprint(state.net)
    batch[-1][2].fill_(float("nan"))
    with pytest.raises((ValueError, RuntimeError), match="nonfinite|non-finite"):
        state.update(batch)
    assert model.weight_fingerprint(state.net) == initial
    assert state.step == 1


def test_executed_flops_match_the_control_and_apply_only_the_replaced_blocks(frozen: Any) -> None:
    count = import_module("architecture35.compute")
    train = import_module("architecture35.train")
    demand = import_module("graph_supply.demand")
    for profile in ("small", "paper"):
        for n in (1024, 4096, 10240):
            for f in (2, 512):
                c = 3 * n // 4
                baseline = demand.batch_forward_flops(
                    n, f, c, False, 1, train.schedule(n), profile=profile
                )
                for name in ("tabicl", "axial"):
                    assert count.forward(profile, name, n, f, c, False) == baseline
                if f == 512:
                    assert 0 < count.forward(profile, "latent-row", n, f, c, False) < baseline
                assert 0 < count.forward(profile, "induced-icl", n, f, c, False) < baseline


def test_reserved_maxima_include_failed_jobs_and_prior_spend(frozen: Any, tmp_path: Path) -> None:
    from decimal import Decimal

    budget = import_module("architecture35.budget")
    assert budget.maximum("survey") < budget.maximum("train") < Decimal("2")
    first = budget.next_record([], "train", {"run": 1})
    assert Decimal(first["gross_usd"]) == Decimal("324.97814160") + budget.maximum("train")
    assert first["resources"]["max_containers"] == 1
    assert first["resources"]["block_network"] is True
    assert first["resources"]["retries"] == 0
    with pytest.raises(ValueError, match="ledger"):
        budget.next_record([dict(first, usd="0")], "train", {"run": 2})
    with pytest.raises(ValueError, match="prior"):
        budget.reserve(tmp_path, "train", {"run": 1})
    records = [first]
    while sum(Decimal(r["usd"]) for r in records) + budget.maximum("train") <= 50:
        records.append(budget.next_record(records, "train", {"run": len(records) + 1}))
    with pytest.raises(ValueError, match="cap"):
        budget.next_record(records, "train", {"run": len(records) + 1})


def test_budget_uses_paired_complete_passes_and_requires_all_observations(frozen: Any) -> None:
    plan = import_module("architecture35.screen")
    measurements = {name: 0.1 for name in plan.train.ARMS}
    assert plan.horizon(measurements, 48) == 10000
    measurements["axial"] = 0.5
    assert plan.horizon(measurements, 45) == 5000
    assert plan.horizon(measurements, 4) == 0
    del measurements["tabicl"]
    with pytest.raises(ValueError, match="missing"):
        plan.horizon(measurements, 48)


def test_gpu_packet_rejects_relabelled_schedule_and_incomplete_resume(frozen: Any) -> None:
    launch = import_module("architecture35.launch")
    settings = launch.request("small", "axial", 36702, 10000, 0, None)
    assert settings["recipe"]["schedule"] == frozen.SCHEDULES[36702]
    assert settings["phase"] == "train"
    assert launch.request("small", None, None, None, 0, None)["phase"] == "survey"
    with pytest.raises(ValueError, match="resume"):
        launch.request("small", "axial", 36702, 10000, 10, None)
    with pytest.raises(ValueError, match="recipe"):
        launch.request("small", "axial", 36703, 10000, 0, None)
    with pytest.raises(ValueError, match="survey"):
        launch.request("small", None, 36701, None, 0, None)
    with pytest.raises(ValueError, match="profile"):
        launch.request("cpu", "axial", 36702, 10000, 0, None)


def test_scoring_uses_context_only_and_the_original_source_identities(frozen: Any) -> None:
    evaluate = import_module("architecture35.evaluate")
    assert evaluate.constant(("a", "a", "a", "b"), ("a", "b"), ("b",)) == 1.125
    assert evaluate.constant((1.0, 3.0), (), (7.0,)) == 5.0
    with pytest.raises(ValueError, match="identity"):
        evaluate.check_panel([dict(did=1, task="regression", source_sha256="X", split_sha256="Y")])


def test_staged_parts_recover_exact_bytes_and_refuse_corrupt_data(
    frozen: Any, tmp_path: Path
) -> None:
    staging = import_module("architecture35.stage")
    source = tmp_path / "ranks.bin"
    source.write_bytes(b"fixture" * 10000)
    parts = tmp_path / "chunks"
    parts.mkdir()
    for name, blob in staging.encode(source, 16384):
        (parts / name).write_bytes(blob)
    target = tmp_path / "copy.bin"
    staging.decode(parts, target, source.stat().st_size, frozen.sha(source), 16384)
    assert source.read_bytes() == target.read_bytes()
    target.unlink()
    next(parts.iterdir()).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="training chunk"):
        staging.decode(parts, target, source.stat().st_size, frozen.sha(source), 16384)
    assert not target.exists()


def test_one_update_matches_the_public_forward_and_per_specialist_gradients(
    frozen: Any,
) -> None:
    train = import_module("architecture35.train")
    recipe = train.Recipe("latent-row", 36702, "cpu", 4)
    state = train.Run(recipe, "cpu")
    batch = paired_batch()
    oracle = train.networks(recipe)
    for x, y, labels in batch:
        if y.dtype == torch.int64:
            raw = oracle.classification.forward_prepared_tables(x, y)
            loss = torch.nn.functional.cross_entropy(raw[0], labels[0]) / 3
        else:
            raw = oracle.regression.forward_prepared_tables(x, y)
            levels = torch.linspace(0, 1, 1001)[1:-1]
            err = labels.unsqueeze(-1) - raw
            loss = (levels * err + (-err).clamp_min(0)).mean()
        loss.backward()  # pyright: ignore[reportUnknownMemberType]
    state.update(batch)
    for observed, expected in zip(state.net.parameters(), oracle.parameters(), strict=True):
        torch.testing.assert_close(observed.grad, expected.grad, atol=1e-6, rtol=2e-5)


def test_original_synthetic_archive_is_mandatory(frozen: Any, tmp_path: Path) -> None:
    path = tmp_path / "replaced.zip"
    path.write_bytes(b"fixture")
    with pytest.raises(ValueError, match="archive"):
        frozen.prepare_archive(path, tmp_path / "cache", workers=1)
    assert not (tmp_path / "cache").exists()


def test_a_survey_isolates_the_compiler_cache_and_preserves_every_width(frozen: Any) -> None:
    screen = import_module("architecture35.screen")
    step = import_module("graph_supply.step_training")
    dynamo = import_module("torch._dynamo.config")
    original = dynamo.recompile_limit
    x = torch.randn(1, 21, 24, generator=torch.Generator().manual_seed(7))
    y = torch.arange(16)[None].remainder(3)
    with screen.compilation():
        assert dynamo.recompile_limit == 32
        for arm in screen.train.ARMS:
            cfg = model.TabICLv2Config("classification", "small", v2_layout=True, trunk=arm)
            net = model.TabICLv2(cfg, rng=torch.Generator().manual_seed(7))
            schedule = screen.train.schedule(21)
            expected = net.forward_prepared_tables(x, y, schedule=schedule)
            step.compile_rows(net, backend="eager")
            for width in (2, 3, 7, 8, 15, 16, 24):
                output = net.forward_prepared_tables(x[:, :, :width], y, schedule=schedule)
                assert torch.isfinite(output).all()
            torch.testing.assert_close(output, expected)
    assert dynamo.recompile_limit == original


def test_step_zero_rebuild_requires_exact_starting_model(frozen: Any, tmp_path: Path) -> None:
    initial = import_module("architecture35.initial")
    train = import_module("architecture35.train")
    path = tmp_path / "state.pt"
    initial.save(path, "cpu", 20)
    digest = frozen.sha(path)
    for seed in frozen.SCHEDULES:
        for arm in train.ARMS:
            recipe = train.Recipe(arm, seed, "cpu", 20)
            net = train.networks(recipe)
            expected = model.weight_fingerprint(net)
            with torch.no_grad():
                next(net.parameters()).add_(1)
            initial.restore(net, recipe, path, digest, expected)
            assert model.weight_fingerprint(net) == expected
            with pytest.raises(ValueError, match="starting weights"):
                initial.restore(net, recipe, path, digest, "different")
            with pytest.raises(ValueError, match="digest"):
                initial.restore(net, recipe, path, "different", expected)


def test_reconstruction_is_cpu_only_and_strictly_inside_survey_reservation(frozen: Any) -> None:
    initial = import_module("architecture35.initial")
    budget = import_module("architecture35.budget")
    request, upper = initial.resources(), budget.resources("survey")
    assert "gpu" not in request
    for key in ("timeout", "startup_timeout", "max_containers", "cpu", "memory"):
        assert request[key] <= upper[key]
    assert request["retries"] == 0
    assert request["block_network"]
    assert request["single_use_containers"]
