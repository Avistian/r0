"""Only labeled context may drive a curriculum decision."""

from importlib import import_module
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("pretrain_scripts")


def witness(
    classes: int, *, noise: bool = False, seed: int = 3
) -> tuple[Any, SimpleNamespace, dict[str, Any]]:
    adaptive = import_module("graph_supply.adaptive")

    rng = np.random.default_rng(seed)
    y = rng.integers(classes, size=384) if classes else rng.normal(size=384).astype("f")
    x = rng.normal(size=(512, 8)).astype("f")
    if not noise:
        x[:384, :4] = y[:, None]
    row = dict(group="native", classes=classes, rows=512, width=8, categories=2, active=8)
    return adaptive, SimpleNamespace(values=x, support=y), row


@pytest.mark.parametrize("classes", [0, 2, 4])
def test_separate_predictability_from_noise_without_query_access(classes: int) -> None:
    adaptive, clear, row = witness(classes)
    _, noise, _ = witness(classes, noise=True)
    signal = adaptive.describe(clear, row)
    assert signal[0] > 0.75
    assert adaptive.describe(noise, row)[0] < 0.1
    clear.values[384:] = np.nan
    clear.labels = object()
    assert adaptive.describe(clear, row) == signal


def test_fit_labels_exclude_the_held_out_part(monkeypatch: pytest.MonkeyPatch) -> None:
    forest = import_module("graph_supply.forest")

    adaptive, example, row = witness(2)
    original = forest._predict
    observed: list[int] = []

    def spy(x: Any, y: Any, train: int) -> Any:
        assert len(y) <= 384
        assert train < len(y)
        assert np.all(y[train:] == y[0])
        observed.append(train)
        return original(x, y, train)

    monkeypatch.setattr(forest, "_predict", spy)
    adaptive.describe(example, row)
    assert observed


def test_zero_variance_teacher_is_ineligible() -> None:
    adaptive, example, row = witness(0)
    example.support.fill(4)
    assert adaptive.describe(example, row)[0] <= 0
