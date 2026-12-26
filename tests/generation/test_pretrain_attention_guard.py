"""An isolated training-only check for the two in-context attention guards."""

from copy import deepcopy
from importlib import import_module
from types import SimpleNamespace
from typing import Any

import pytest
import torch

pytestmark = pytest.mark.usefixtures("pretrain_scripts")


@pytest.fixture
def guard() -> Any:
    return import_module("pretrain.score_guard")


def block() -> Any:
    attention = import_module("r0.modules.model.lib.tabicl_attention")
    return attention.Block(32, 8, True, torch.Generator().manual_seed(437), scalable=True)


def packet(**changes: Any) -> dict[str, Any]:
    plan = import_module("pretrain.plan")
    return dict(
        dict(
            arm="pretrain",
            first=8_650_000,
            stage="A",
            cores=64,
            policy=plan.METERED,
            campaign=dict(total=45_000_000, version=plan.VERSION),
        ),
        **changes,
    )


def test_rollback_and_later_stages_only(guard: Any) -> None:
    assert not guard.required({})
    assert not guard.required(packet(first=7_570_000))
    assert guard.required(packet())
    assert guard.required(
        packet(first=7_570_000, job="pretrain-45-0009-a2", attempt=2, retry_of="pretrain-45-0009")
    )
    assert not guard.required(packet(first=7_570_000, job="pretrain-45-0009", attempt=1))
    assert guard.required(packet(first=40_950_000, stage="B"))
    assert guard.required(packet(first=44_100_000, stage="C"))
    with pytest.raises(ValueError, match="metered"):
        guard.required(packet(cores=4))
    with pytest.raises(ValueError, match="metered"):
        guard.required(packet(campaign={"total": 40_000_000}))
    window = SimpleNamespace(
        trainer=SimpleNamespace(
            classification=True, net=SimpleNamespace(icl=[block(), block()], context_memory=None)
        )
    )
    other = deepcopy(window)
    other.trainer.classification = False
    other.trainer.net.icl = [block() for _ in range(12)]
    guard.install(packet(), {True: window, False: other})
    assert isinstance(window.score_guard, guard.HeadGuard)
    assert window.score_guard.block is window.trainer.net.icl[0]
    assert isinstance(other.score_guard, guard.RegressionGuard)
    assert [g.block for g in other.score_guard.meters] == [
        other.trainer.net.icl[i] for i in (0, 1, 2, 9)
    ]
    with pytest.raises(ValueError, match="invalid classifier"):
        guard.install(packet(), {True: window, False: other})
    with pytest.raises(ValueError, match="invalid classifier"):
        guard.install(packet(), {True: other, False: window})


def test_observation_leaves_forward_and_gradients_identical(guard: Any) -> None:
    a = block()
    b = deepcopy(a)
    meter = guard.HeadGuard(b)
    x = torch.randn(4, 25, 32, generator=torch.Generator().manual_seed(239))
    y = a(x, context=12, packed=True)
    z = b(x, context=12, packed=True)
    y.square().sum().backward()
    z.square().sum().backward()
    assert torch.equal(y, z)
    for p, q in zip(a.parameters(), b.parameters(), strict=True):
        assert torch.equal(p.grad, q.grad)
    # Independent full score matrix for all labeled keys, no query examples.
    u = a.norm(x[:, :12])
    scores = a.scale(a.split(a.q(u)), 12) @ a.split(a.k(u)).transpose(-2, -1) / 2
    expected = scores.abs().amax((0, 2, 3))
    assert meter.maximum.grad_fn is None
    torch.testing.assert_close(meter.maximum, expected)
    before = meter.maximum.clone()
    x[:, 12:] *= 10000
    b(x, context=12, packed=True)
    assert torch.equal(before, meter.maximum)
    receipt = meter.apply()
    assert receipt["batches"] == 2
    assert meter.maximum is None
    assert receipt["clipped"] == 0
    assert all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters(), strict=True))
    with pytest.raises(ValueError, match="attention"):
        meter.apply()


def test_large_context_has_no_quadratic_probe(guard: Any) -> None:
    layer = block()
    meter = guard.HeadGuard(layer)
    obs: list[int] = []

    def collect(_: Any, args: tuple[torch.Tensor, ...]) -> None:
        obs.append(args[0].size(1))

    layer.q.register_forward_pre_hook(collect)
    x = torch.randn(2, 60_000, 32, generator=torch.Generator().manual_seed(345))
    meter.observe(layer, (x,), {"context": 45000})
    assert len(obs) == 1
    assert 0 < obs[0] <= 32
    assert meter.maximum.shape == (8,)


def test_clip_only_selected_heads_projection_after_update(guard: Any) -> None:
    layer = block()
    meter = guard.HeadGuard(layer)
    with torch.no_grad():
        layer.q.bias.fill_(3)
        layer.k.bias.fill_(-5)
    maxima = [0.0, 1.0, 100.0, 400.0, 1600.0, 10000.0, 7.0, 9.0]
    meter.maximum = torch.tensor(maxima)
    meter.batches = 3
    before = deepcopy(layer.state_dict())
    receipt = meter.apply()
    assert receipt["maximum"] == maxima
    assert receipt["clipped"] == 3
    assert receipt["batches"] == 3
    factors = torch.tensor([1, 1, 1, 0.5, 0.25, 0.1, 1, 1]).repeat_interleave(4)
    for name, value in layer.state_dict().items():
        if name.split(".")[0] in ("q", "k"):
            scale = factors if value.ndim == 1 else factors[:, None]
            torch.testing.assert_close(value, before[name] * scale)
        else:
            assert torch.equal(value, before[name])


@pytest.mark.parametrize("bad", [float("inf"), float("nan"), -1.0])
def test_bad_pre_step_evidence_is_fatal(guard: Any, bad: float) -> None:
    layer = block()
    meter = guard.HeadGuard(layer)
    meter.maximum = torch.tensor([bad] * 8)
    meter.batches = 1
    before = deepcopy(layer.state_dict())
    with pytest.raises(ValueError, match="attention"):
        meter.apply()
    for name, tensor in layer.state_dict().items():
        assert torch.equal(tensor, before[name])


def test_audit_cannot_omit_invent_or_change_measurement(guard: Any) -> None:
    data = dict(version=guard.VERSION, batches=2, maximum=[400.0] + [4.5] * 7, clipped=1)
    row = dict(classification=True, stepped=True, qk_guard=data)
    guard.verify(row, data, 2)
    for bad in (None, {}, dict(data, clipped=0), dict(data, batches=3), dict(data, maximum=[3.0])):
        with pytest.raises(ValueError, match="attention"):
            guard.verify(dict(row, qk_guard=bad), bad, 2)
    with pytest.raises(ValueError, match="attention"):
        guard.verify(row, dict(data, batches=3), 2)
    with pytest.raises(ValueError, match="attention"):
        guard.verify(dict(row, classification=False), data, 2)
    with pytest.raises(ValueError, match="attention"):
        guard.verify(dict(row, stepped=False), data, 2)
    guard.verify(dict(classification=True, stepped=False), None, 1)
    with pytest.raises(ValueError, match="attention"):
        guard.verify(dict(classification=False, stepped=True), None, 1)


def test_active_worker_includes_score_guard() -> None:
    launch = import_module("pretrain.launch")
    assert "scripts/pretrain/score_guard.py" in launch.PAYLOAD


def test_packed_update_receipt_accumulation_and_restart(guard: Any) -> None:
    schedule = import_module("rehearsal.next_run.schedule")
    learner = import_module("graph_supply.learner")
    model = import_module("r0.modules.model")
    schedule_args = model.TableSchedule(
        32, 128, recompute=True, packed=True, pooled=True, compact_queries=True
    )
    rng = torch.Generator().manual_seed(499)
    batch = learner.Tensors(
        torch.randn(2, 20, 3, generator=rng),
        torch.randint(0, 3, (2, 15), generator=rng),
        torch.randint(0, 3, (2, 5), generator=rng),
    )

    def fresh() -> Any:
        win = schedule.create("A", True, 128, device="cpu", profile="medium", rising=True)
        win.trainer.net.use_fp32_query_scaling(recompute=True)
        other = SimpleNamespace(
            trainer=SimpleNamespace(
                classification=False,
                net=SimpleNamespace(context_memory=None, icl=[block() for _ in range(12)]),
            )
        )
        guard.install(packet(), {True: win, False: other})
        return win

    def add(win: Any, flush: bool) -> Any:
        return win.add(
            batch, last=flush, table_goal=128, schedule=schedule_args, report_tables=True
        )

    window = fresh()
    with torch.no_grad():
        first = window.trainer.net.icl[0]
        first.q.bias[:40].fill_(140)
        first.k.bias[:40].fill_(140)
    before = first.q.weight.detach().clone()
    r = add(window, False)
    assert not r["stepped"]
    assert "qk_guard" not in r
    assert len(r["table_loss"]) == 2
    assert torch.equal(before, first.q.weight)
    r = add(window, True)
    assert r["stepped"]
    assert r["qk_guard"]["clipped"] > 0
    assert window.score_guard.maximum is None
    assert window.score_guard.batches == 0
    guard.verify(r, r["qk_guard"], 2)
    assert first.q.weight[:40].norm() < before[:40].norm() / 4
    assert not any("guard" in name for name in window.trainer.net.state_dict())
    # New worker repacks QKV from the corrected matrix and restores momentum.
    restored = fresh()
    restored.trainer.net.load_state_dict(deepcopy(window.trainer.net.state_dict()), strict=True)
    restored.trainer.optimizer.load_state_dict(deepcopy(window.trainer.optimizer.state_dict()))
    restored.tables, restored.step = window.tables, window.step
    restored.trainer.watch.channels = deepcopy(window.trainer.watch.channels)
    a, b = add(window, True), add(restored, True)
    assert a == b
    assert a["qk_guard"]["batches"] == 1
    for p, q in zip(
        window.trainer.net.parameters(), restored.trainer.net.parameters(), strict=True
    ):
        assert torch.equal(p, q)


def test_receipts_cover_every_classifier_update_across_interleaving(guard: Any) -> None:
    first = dict(version=guard.VERSION, batches=2, maximum=[120.0] + [4.5] * 7, clipped=1)
    last = dict(version=guard.VERSION, batches=1, maximum=[5.0] * 8, clipped=0)
    reg = dict(version=guard.VERSION, batches=2, maximum=[501.0] + [410.0] * 31, clipped=1)
    rows = [
        dict(classification=False, gid=7, stepped=False),
        dict(classification=True, gid=0, stepped=False),
        dict(classification=False, gid=3, stepped=True, qk_guard=reg),
        dict(classification=True, gid=1, stepped=True, qk_guard=first),
        dict(classification=True, gid=2, stepped=True, qk_guard=last),
    ]
    by_group = {1: first, 2: last, 3: reg}
    assert guard.audit(rows, by_group) == dict(
        version=guard.VERSION,
        steps=3,
        affected=2,
        heads=2,
        peak=501.0,
        classification=2,
        regression=1,
    )
    for invalid in ({1: first}, {1: last, 2: first}, {**by_group, 3: None}):
        with pytest.raises(ValueError, match="attention"):
            guard.audit(rows, invalid)
    with pytest.raises(ValueError, match="attention"):
        guard.audit([*rows, dict(rows[0], gid=4)], by_group)


def test_regression_checks_all_layers_before_any_rescaling(guard: Any) -> None:
    blocks = [block() for _ in range(12)]
    policy = guard.RegressionGuard(blocks)
    x = torch.randn(4, 17, 32, generator=torch.Generator().manual_seed(497))
    for b in blocks:
        b(x, context=13, packed=True)
    values = [torch.full((8,), 490.0) for _ in policy.meters]
    values[1][2] = 2000.0
    values[3][0] = 501.0
    for m, v in zip(policy.meters, values, strict=True):
        assert m.batches == 1
        m.maximum = v.clone()
    policy.meters[-1].maximum[5] = float("nan")
    before = [deepcopy(b.state_dict()) for b in blocks]
    with pytest.raises(ValueError, match="attention"):
        policy.apply()
    for b, old in zip(blocks, before, strict=True):
        assert all(torch.equal(value, old[k]) for k, value in b.state_dict().items())
    policy.meters[-1].maximum = values[-1]
    result = policy.apply()
    assert result["maximum"] == [float(v) for v in torch.cat(values)]
    assert result["clipped"] == 2
    for i, b in enumerate(blocks):
        for name, value in b.state_dict().items():
            old = before[i][name]
            if i in (1, 9) and name.startswith(("q.", "k.")):
                expected = old.clone().view(8, -1)
                if i == 1:
                    expected[2].mul_(0.5)
                else:
                    expected[0].mul_((500 / 501) ** 0.5)
                torch.testing.assert_close(value, expected.view_as(value))
            else:
                assert torch.equal(old, value)
    with pytest.raises(ValueError, match="attention"):
        policy.apply()


def test_regression_requires_every_layer_and_same_microbatch_count(guard: Any) -> None:
    blocks = [block() for _ in range(12)]
    policy = guard.RegressionGuard(blocks)
    for m in policy.meters:
        m.batches = 1
        m.maximum = torch.full((8,), 890.0)
    policy.meters[1].batches = 2
    with pytest.raises(ValueError, match="attention"):
        policy.apply()
    with pytest.raises(ValueError, match="attention"):
        guard.RegressionGuard(blocks[:9])
