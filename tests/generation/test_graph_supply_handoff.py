"""The two FP32 producer banks must work directly with the v2 training path."""

import sys
from importlib import import_module

import numpy as np
import pytest
import torch

from r0.modules.episodes import CompactPredictorView, Feature
from r0.modules.model import TabICLv2, TabICLv2Config


@pytest.mark.parametrize("classification", [False, True])
def test_prepared_bank_matches_predictions_and_gradients(
    classification: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "path", ["scripts", *sys.path])
    source = import_module("graph_supply.source")
    transport = import_module("graph_supply.transport")
    net = TabICLv2(
        TabICLv2Config(profile="cpu", v2_layout=True), rng=torch.Generator().manual_seed(410)
    )
    rng = np.random.default_rng(1168)
    width = 512
    slots = transport.Slots(2, 32, width)
    records: list[dict[str, int]] = []
    views: list[CompactPredictorView] = []
    for i in range(2):
        k = 2 + i if classification else 0
        y = np.arange(32, dtype=np.int64) % k if k else rng.normal(size=32).astype(np.float32)
        x = rng.normal(size=(32, width)).astype(np.float32)
        x[:, 0] = np.arange(32) % 3
        x[7, 0] = x[29, 4] = np.nan
        codes = (3,) + (0,) * (width - 1)
        prepared = source.prepare(x, y, codes, k, 24)
        slots.write(0, i, prepared, k)
        records.append(dict(classes=k))
        tags = np.ones_like(x, dtype=np.uint8)
        tags[:, 0] = 3
        tags[np.isnan(x)] = 0
        views.append(
            CompactPredictorView(
                ("binary" if k == 2 else "multiclass") if k else "regression",
                tuple(
                    Feature(str(j), "categorical" if j == 0 else "continuous") for j in range(width)
                ),
                np.nan_to_num(x),
                tags,
                ("0", "1", "2"),
                tuple(map(str, range(len(x)))),
                24,
                tuple(map(str, y[:24])) if k else tuple(y[:24].tolist()),
                tuple(map(str, range(k))),
                "declared" if k else None,
            )
        )
    batch = slots.view(0, records)
    values = torch.as_tensor(batch.values)
    support = torch.as_tensor(batch.support)
    prior = torch.stack([p.raw for p in net.forward_tables(views)])
    prior.square().mean().backward()  # pyright: ignore[reportUnknownMemberType] -- upstream torch stub
    gradients = {k: p.grad.clone() for k, p in net.named_parameters() if p.grad is not None}
    net.zero_grad(set_to_none=True)
    actual = net.forward_prepared_tables(values, support)
    torch.testing.assert_close(actual, prior, rtol=0, atol=0)
    actual.square().mean().backward()  # pyright: ignore[reportUnknownMemberType] -- upstream torch stub
    for name, p in net.named_parameters():
        if name in gradients:
            torch.testing.assert_close(p.grad, gradients[name], rtol=0, atol=0)
        else:
            assert p.grad is None
    slots.close()


def test_prepared_tables_require_a_valid_split_and_matching_head() -> None:
    net = TabICLv2(
        TabICLv2Config(profile="cpu", task="regression", v2_layout=True),
        rng=torch.Generator().manual_seed(441),
    )
    features = torch.zeros(2, 32, 8)
    for targets in (
        torch.zeros(2, 32),
        torch.zeros(1, 24),
        torch.zeros(2, 24, 1),
        torch.ones(2, 24, dtype=torch.long),
    ):
        with pytest.raises(ValueError, match="invalid prepared|missing task head"):
            net.forward_prepared_tables(features, targets)


def test_prepared_tables_are_independent() -> None:
    net = TabICLv2(
        TabICLv2Config(profile="cpu", v2_layout=True), rng=torch.Generator().manual_seed(74)
    )
    rng = torch.Generator().manual_seed(745)
    values = torch.randn(2, 24, 11, generator=rng)
    support = torch.randint(0, 5, (2, 18), generator=rng)
    with torch.no_grad():
        raw = net.forward_prepared_tables(values, support)
        support[1].fill_(9)
        values[1].mul_(-4.0)
        changed = net.forward_prepared_tables(values, support)
    torch.testing.assert_close(raw[0], changed[0], rtol=0, atol=0)
    assert not torch.equal(raw[1], changed[1])
    support[1, 2] = 10
    with pytest.raises(ValueError, match="class"):
        net.forward_prepared_tables(values, support)
