"""Independent checks for bounded selection and actual delivery accounting."""

import unittest

import numpy as np
import pytest
from diversity366 import FLOORS, KEYS, order, selections
from diversity_audit import delivered
from report import summary


def fixture():
    rng = np.random.default_rng(42)
    return [
        dict(
            address=i,
            task="classification" if i % 3 else "regression",
            features=dict(zip(KEYS, rng.normal(size=len(KEYS)), strict=True)),
            scores={"gbdt": 0.8},
            accepted=True,
            delivered=True,
            seconds=1.0,
            rss_kib=1,
            audit_rss_kib=1,
            ceiling=None,
            raw_ceiling=None,
        )
        for i in range(2400)
    ]


class Diversity(unittest.TestCase):
    def test_delivery_charges_unused_draws(self):
        rows = fixture()
        s = summary(delivered(rows, rows[:1008]))
        assert (s["attempts"], s["accepted"], s["delivered"]) == (2400, 2400, 1008)
        assert s["delivered_per_worker_s"] == 0.42

    def test_exact_greedy_gains(self):
        x = np.random.default_rng(365).normal(size=(41, 8))
        z = x / np.maximum(np.std(x, axis=0), FLOORS)
        squared = ((z[:, None] - z[None, :]) ** 2).sum(axis=-1)
        widths = np.sort(squared, axis=1)[:, 12]
        kernel = np.exp(-squared / widths[:, None])
        kernel[kernel < 0.001] = 0
        best = np.zeros(len(z))
        chosen = set()
        for i in order(x, "relative"):
            gains = np.maximum(kernel, best[:, None]).sum(axis=0)
            assert i not in chosen
            assert abs(gains[i] - gains.max()) < 1e-9
            chosen.add(i)
            best = np.maximum(best, kernel[:, i])
        assert len(chosen) == len(z)

    def test_no_scores_in_selection(self):
        rows = fixture()
        without = [{k: r[k] for k in ("task", "accepted", "address", "features")} for r in rows]

        def addresses(data):
            return [r["address"] for r in dict(selections(data, "relative"))[1008]]

        selected = addresses(rows)
        assert selected == addresses(without)
        assert sum(i % 3 == 0 for i in selected) == 336
        assert len(set(selected)) == 1008

    def test_refuse_duplicate_or_rejected(self):
        rows = fixture()
        with pytest.raises(ValueError, match="unexpected population"):
            delivered(rows, [rows[0]] * 1008)
        rows[0]["accepted"] = False
        with pytest.raises(ValueError, match="rejected delivery"):
            delivered(rows, rows[:1008])


if __name__ == "__main__":
    unittest.main()
