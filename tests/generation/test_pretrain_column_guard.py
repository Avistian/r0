"""Exercise the 11.21M classifier column safeguard on CPU."""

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


def make_net() -> Any:
    attention = import_module("r0.modules.model.lib.tabicl_attention")
    generator = torch.Generator().manual_seed(41126)
    return SimpleNamespace(
        column=[attention.InducedColumn(32, 8, 8, True, generator) for _ in range(3)],
        icl=[attention.Block(32, 8, True, generator, scalable=True) for _ in range(12)],
        context_memory=None,
    )


def packet(first: int) -> Any:
    plan = import_module("pretrain.plan")
    return dict(
        arm="pretrain",
        stage="A",
        first=first,
        cores=64,
        policy=plan.METERED,
        campaign=dict(total=45_000_000, version=plan.VERSION),
    )


def specialist(key: bool) -> Any:
    return SimpleNamespace(trainer=SimpleNamespace(classification=key, net=make_net()))


def test_support_only_broadcast_meter_leaves_forward_and_backward_alone(guard: Any) -> None:
    layer = make_net().column[0]
    other = deepcopy(layer)
    meter = guard.ColumnMeter(layer)
    x = torch.randn(4, 17, 32, generator=torch.Generator().manual_seed(619))
    first = layer(x, 10, packed=True, share_queries=True)
    ref = other(x, 10, packed=True, share_queries=True)
    assert torch.equal(first, ref)
    first.sum().backward()
    ref.sum().backward()
    for a, b in zip(layer.parameters(), other.parameters(), strict=True):
        assert torch.equal(a.grad, b.grad)
    # The independent reference uses no query rows, including in the summaries.
    inducing = other.inducing.unsqueeze(0)
    summary = other.summarize(inducing, x[:, :10], packed=True, share_queries=True)
    block = other.broadcast
    q = block.split(block.q(block.norm(x[:, :10])))
    k = block.split(block.k(block.norm(summary)))
    truth = ((q @ k.transpose(-2, -1)) / 2).abs().amax((0, 2, 3))
    assert meter.maximum.grad_fn is None
    torch.testing.assert_close(meter.maximum, truth)
    meter.maximum = None
    x[:, 10:] += 1e5
    layer(x, 10, packed=True, share_queries=True)
    torch.testing.assert_close(meter.maximum, truth)
    assert meter.visits == 2


def test_support_slice_is_bounded_even_at_sixty_thousand(guard: Any) -> None:
    layer = make_net().column[0]
    meter = guard.ColumnMeter(layer)
    projected: list[torch.Size] = []

    def collect(_: Any, args: tuple[torch.Tensor, ...]) -> None:
        projected.append(args[0].shape)

    layer.broadcast.q.register_forward_pre_hook(collect)
    rows = torch.randn(1, 60_000, 32).expand(100, -1, -1)
    source = torch.randn(100, 128, 32)
    meter.begin(layer, (rows, 45_000))
    meter.observe(layer.broadcast, (rows, source))
    assert len(projected) == 1
    assert 0 < projected[0][0] <= 32
    assert 0 < projected[0][1] <= 16
    with pytest.raises(ValueError, match="column"):
        meter.observe(layer.broadcast, (rows, source))
    with pytest.raises(ValueError, match="support"):
        meter.begin(layer, (rows, 60_000))


def test_columns_correct_one_head_and_verify_journal(guard: Any) -> None:
    assert not guard.columns_required(packet(10_810_000))
    assert guard.columns_required(packet(11_210_000))
    windows = {key: specialist(key) for key in (False, True)}
    guard.install(packet(11_210_000), windows)
    assert isinstance(windows[False].score_guard, guard.RegressionGuard)
    probe = windows[True].score_guard
    net = windows[True].trainer.net
    block = net.column[1].broadcast
    with torch.no_grad():
        block.q.bias[:4].fill_(300)
        block.k.bias[:4].fill_(-300)
    original = deepcopy(block.state_dict())
    x = torch.randn(2, 12, 32)
    for _ in range(2):
        for layer in net.column:
            layer(x, 8, packed=True)
        net.icl[0](x, context=8, packed=True)
    rec = probe.apply()
    col = rec["columns"]
    assert rec["batches"] == 2
    assert col["visits"] == [2] * 3
    assert col["clipped"] == 1
    assert len(col["maximum"]) == 24
    assert col["maximum"][8] > guard.COLUMN_LIMIT
    scale = (guard.COLUMN_LIMIT / col["maximum"][8]) ** 0.5
    for name, tensor in block.state_dict().items():
        before = original[name]
        if name.startswith(("q.", "k.")):
            torch.testing.assert_close(tensor[:4], before[:4] * scale)
            assert torch.equal(tensor[4:], before[4:])
        else:
            assert torch.equal(tensor, before)
    rows = [
        dict(classification=True, stepped=False, gid=0),
        dict(classification=True, stepped=True, gid=1, qk_guard=rec),
    ]
    assert guard.audit(rows, {1: rec}, columns=True)["columns"]["heads"] == 1
    old = {k: v for k, v in rec.items() if k != "columns"}
    guard.verify(dict(rows[1], qk_guard=old), old, 2, columns=False)
    for bad in (
        old,
        dict(rec, columns=dict(col, visits=[1, 2, 2])),
        dict(rec, columns=dict(col, clipped=0)),
        dict(rec, columns=dict(col, maximum=col["maximum"][:-1])),
        dict(rec, columns=dict(col, maximum=[float("nan")] * 24)),
        dict(rec, columns=dict(col, version="unknown")),
    ):
        with pytest.raises(ValueError, match="attention"):
            guard.verify(dict(rows[1], qk_guard=bad), bad, 2, columns=True)
    with pytest.raises(ValueError, match="attention"):
        guard.verify(rows[1], rec, 2, columns=False)
    with pytest.raises(ValueError, match="attention"):
        guard.audit(rows, {1: old}, columns=True)
    with pytest.raises(ValueError, match="attention"):
        probe.apply()


def test_no_partial_mutation_when_a_meter_is_missing(guard: Any) -> None:
    net = make_net()
    meter = guard.ClassifierGuard(net)
    x = torch.randn(2, 12, 32)
    first = net.icl[0]
    with torch.no_grad():
        first.q.bias.fill_(100)
        first.k.bias.fill_(100)
    first(x, context=7)
    before = deepcopy(first.state_dict())
    for col in net.column[:2]:
        col(x, 7)
    with pytest.raises(ValueError, match="attention"):
        meter.apply()
    assert all(torch.equal(value, before[name]) for name, value in first.state_dict().items())


def test_packed_classifier_restart_with_recomputed_columns(guard: Any) -> None:
    schedule = import_module("rehearsal.next_run.schedule")
    learner = import_module("graph_supply.learner")
    model = import_module("r0.modules.model")
    options = model.TableSchedule(
        32, 128, recompute=True, packed=True, pooled=True, compact_queries=True
    )
    rng = torch.Generator().manual_seed(61315)
    batch = learner.Tensors(
        torch.randn(2, 20, 3, generator=rng),
        torch.randint(0, 3, (2, 15), generator=rng),
        torch.randint(0, 3, (2, 5), generator=rng),
    )

    def fresh() -> Any:
        win = schedule.create("A", True, 128, device="cpu", profile="paper", rising=True)
        win.trainer.net.use_fp32_query_scaling(recompute=True)
        guard.install(packet(11_210_000), {True: win, False: specialist(False)})
        return win

    def add(win: Any, flush: bool) -> Any:
        return win.add(batch, last=flush, table_goal=128, schedule=options, report_tables=True)

    window = fresh()
    block = window.trainer.net.column[1].broadcast
    with torch.no_grad():
        block.q.bias[:16].fill_(160)
        block.k.bias[:16].fill_(-160)
    before = block.q.weight.detach().clone()
    pending = add(window, False)
    assert not pending["stepped"]
    assert "qk_guard" not in pending
    assert torch.equal(block.q.weight, before)
    result = add(window, True)
    record = result["qk_guard"]
    guard.verify(result, record, 2, columns=True)
    assert record["columns"]["clipped"] > 0
    assert min(record["columns"]["visits"]) >= 2
    assert block.q.weight[:16].norm() < before[:16].norm() / 4
    assert all(m.maximum is None and m.visits == 0 for m in window.score_guard.meters)
    assert not any("guard" in name for name in window.trainer.net.state_dict())
    resumed = fresh()
    resumed.trainer.net.load_state_dict(window.trainer.net.state_dict(), strict=True)
    resumed.trainer.optimizer.load_state_dict(deepcopy(window.trainer.optimizer.state_dict()))
    resumed.tables, resumed.step = window.tables, window.step
    resumed.trainer.watch.channels = deepcopy(window.trainer.watch.channels)
    following = add(window, True)
    assert following == add(resumed, True)
    guard.verify(following, following["qk_guard"], 1, columns=True)
    for p, q in zip(window.trainer.net.parameters(), resumed.trainer.net.parameters(), strict=True):
        assert torch.equal(p, q)
