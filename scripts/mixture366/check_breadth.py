"""Small independent checks for signal routing, paired composition and matched scores."""

import unittest
from itertools import product

import numpy as np
import pytest
from breadth_confirm import transform
from breadth_draw import signal
from breadth_frontier import label
from breadth_rank import BASE
from breadth_screen import KEYS, PROBES, SIZES, inclusive_neighbors, score, select
from response import N
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist


class Breadth(unittest.TestCase):
    def test_query_changes_do_not_change_context_score_or_routing(self):
        rng = np.random.default_rng(16)
        x = rng.normal(size=(1024, 8))
        y = (x[:, 1] > 0).astype(int)
        value = signal(x, y)
        assert value > 0.75
        x[N:] = rng.normal(size=x[N:].shape) * 100
        y[N:] = 1 - y[N:]
        assert signal(x, y) == value
        a, b, op = transform(x, y, 11, "graph-augmented", 0, (10, 1, 0), value)
        assert op == "native"
        assert a is x
        assert b is y
        assert transform(x, y, 11, "graph-augmented", 0, (200, 1, 0), value)[2] == "curved"

    def test_exact_distance_boundary(self):
        x = np.random.default_rng(42).random((1, 4))
        origin = np.zeros((1, 4))
        radius = cKDTree(x).query(origin)[0]
        assert list(inclusive_neighbors(x, origin, radius)[0]) == [0]
        assert not len(inclusive_neighbors(x, origin, np.nextafter(radius, 0))[0])

    def test_constant_context_falls_back(self):
        x = np.ones((1024, 8))
        y = np.zeros(1024)
        y[N:] = 1
        assert signal(x, y) == -1

    def test_reloaded_unchanged_arm_does_not_override_noise(self):
        row = {"identity": "a", "family": "periodic"}
        noisy = {"identity": "c"}
        control = (row, None, [row, row.copy(), {"identity": "b"}], noisy, 1)
        assert select(control, 10, 1, 25) == noisy
        assert select(control, 10, 2, 25)["identity"] == "b"

    def test_same_size_and_reused_baseline(self):
        assert label(BASE, BASE) == "pool/2111112/relative/1008"
        with pytest.raises(ValueError, match="unmatched budgets"):
            label(BASE, (*BASE[:-1], 1080))

    def test_packed_scores_match_direct_distances(self):
        rng = np.random.default_rng(21)

        def rows(n):
            return [
                dict(
                    address=i,
                    features=dict(zip(KEYS, rng.normal(size=8), strict=True)),
                    scores=dict(zip(PROBES, rng.normal(size=4), strict=True)),
                )
                for i in range(n)
            ]

        anchor, pool = rows(47), rows(515)
        ranks = np.stack([rng.permutation(len(pool))[:480] for _ in range(2)])
        for behavior in (False, True):

            def values(data, behavior=behavior):
                keys = PROBES if behavior else KEYS
                x = np.array(
                    [[r["scores" if behavior else "features"][k] for k in keys] for r in data]
                )
                return np.clip(x, -1, 1) if behavior else x

            scores = score(anchor, pool, ranks, 39, behavior)
            for i, j, k in product(range(2), range(len(SIZES)), (0, 19)):
                seed = 366 + k
                a = values(anchor)[np.random.default_rng(seed).permutation(47)[:39]]
                chosen = np.sort(ranks[i, : SIZES[j] // 3])
                b = values(pool)[np.random.default_rng(seed).permutation(chosen)[:39]]
                scale = a.std(0)
                if not behavior:
                    scale[0] = max(scale[0], 1)
                radius = np.sort(cdist(a / scale, a / scale), axis=1)[:, 3]
                nearest = cdist(a / scale, b / scale).min(axis=1)
                assert scores[i, j, k] == np.mean(nearest <= radius)


if __name__ == "__main__":
    unittest.main()
