"""The probability tables for variable groups may be searched once per draw."""

import sys
from collections.abc import Iterator
from importlib import import_module
from itertools import islice

import numpy as np
import pytest


@pytest.mark.parametrize(
    ("recipe", "cap"),
    [
        ("M", 4096),
        ("L", 4096),
        ("C", 4096),
        ("D", 4096),
        ("C1024", 4096),
        ("C", 25000),
        ("C", 60000),
    ],
)
def test_fast_sampler_preserves_exact_rng_sequence_and_rejections(
    monkeypatch: pytest.MonkeyPatch, recipe: str, cap: int
) -> None:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    v = import_module("graph_supply.variable")
    law = v.size_law
    p, q = law.heights(recipe, cap), law.widths(recipe)
    expected: list[tuple[int, int, int]] = []

    def size(n: int, f: int) -> int:
        return 2 + (n + f) % 8

    rng = np.random.default_rng(9987)
    while len(expected) < 20:
        n = int(rng.choice(len(p), p=p))
        f = int(rng.choice(len(q), p=q))
        batch = size(n, f)
        if not expected:
            expected.append((n, f, int(rng.integers(1, batch + 1))))
        elif rng.random() * batch < 1:
            expected.append((n, f, batch))
    after = rng.random()

    class Count:
        def __init__(self) -> None:
            self.rng = np.random.default_rng(9987)
            self.integers = self.rng.integers
            self.random = self.rng.random
            self.calls = 0

        def choice(self, n: int, *, p: np.ndarray[tuple[int], np.dtype[np.float64]]) -> int:
            self.calls += 1
            return int(self.rng.choice(n, p=p))

    probe = Count()
    stream: Iterator[tuple[int, int, int]] = v._shapes(recipe, probe, size, cap)
    assert list(islice(stream, len(expected))) == expected
    assert probe.random() == after
    assert probe.calls == 0
