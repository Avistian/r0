"""The isolated upstream diagnostics must leave the caller's random streams alone."""

import hashlib
import random
import sys
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch


@pytest.fixture
def diagnostics(monkeypatch: pytest.MonkeyPatch) -> None:
    location = Path(__file__).parents[2] / "docs/verification/issue367/tabicl"
    monkeypatch.setattr(sys, "path", [str(location), *sys.path])


def snapshot() -> tuple[Any, ...]:
    name, keys, pos, have, cached = np.random.get_state(legacy=True)  # noqa: NPY002
    return (
        random.getstate(),
        name,
        hashlib.sha256(keys.tobytes()).digest(),
        pos,
        have,
        cached,
        hashlib.sha256(torch.get_rng_state().numpy().tobytes()).digest(),
    )


@pytest.mark.parametrize("fail", [False, True])
def test_graph_prior_consumes_only_its_assigned_streams(
    diagnostics: None, monkeypatch: pytest.MonkeyPatch, fail: bool
) -> None:
    graph = import_module("typed_graph")
    req = graph.proposal(17, int(fail))
    draws: list[tuple[float, float, float]] = []

    def external(shape: Any) -> Any:
        draws.append((random.random(), np.random.random(), torch.rand(()).item()))  # noqa: NPY002
        if fail:
            raise RuntimeError("interrupted sample")
        return SimpleNamespace(tensors={key: torch.zeros(4) for key in shape.feature_specs})

    def sampler(context: Any) -> Any:
        return SimpleNamespace(sample=external)

    vendor = SimpleNamespace(
        Context=SimpleNamespace,
        DatasetProperties=SimpleNamespace,
        FeatureSpec=SimpleNamespace,
        PriorConfig=SimpleNamespace,
        RandomDataset=sampler,
    )
    for name in ("_base", "_config", "_dataset"):
        monkeypatch.setitem(sys.modules, f"tabicl.prior.graph_lib.{name}", vendor)
    before = snapshot()
    for _ in range(2):
        if fail:
            with pytest.raises(RuntimeError, match="interrupted sample"):
                graph.generate(req)
        else:
            graph.generate(req)
        assert before == snapshot()
    # TabICL uses legacy MT19937. Also check the exact historical stream.
    expected = (
        random.Random(req.seed).random(),
        np.random.RandomState(req.seed).random_sample(),  # noqa: NPY002
        torch.rand((), generator=torch.Generator().manual_seed(req.seed)).item(),
    )
    assert draws == [expected, expected]


def test_failing_reference_construction_preserves_rng(
    diagnostics: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    backbone = import_module("check_backbone")

    def fail(config: Any) -> None:
        torch.rand(())
        raise RuntimeError("missing reference")

    monkeypatch.setattr(backbone, "upstream", fail)
    before = snapshot()
    with pytest.raises(RuntimeError, match="missing reference"):
        backbone.check("classification", "cpu", 3344, 7)
    assert before == snapshot()
