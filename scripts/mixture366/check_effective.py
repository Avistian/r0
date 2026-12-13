"""Small oracles for the effective breadth diagnostic."""

import unittest
from itertools import combinations

import numpy as np
import pytest
from effective import clusters, distribution, partition, validate


class Effective(unittest.TestCase):
    def test_bounded_clusters_do_not_chain(self):
        points = np.array([[0, 0], [0.04, 0], [0.08, 0], [0.08, 0.2]])
        labels = clusters(points, 0.05)
        assert len(set(labels)) == 3
        for i, j in combinations(range(len(points)), 2):
            assert labels[i] != labels[j] or max(abs(points[i] - points[j])) <= 0.05
        assert list(clusters(points[:1], 0.05)) == [1]
        assert len(set(clusters(np.array([[0.0], [0.05]]), 0.05))) == 1

    def test_exact_discovery_without_replacement(self):
        values = ["a", "a", "b", "c"]
        result = distribution(values, [1, 2, 3, 4])
        for n in range(1, 5):
            expected = np.mean([len(set(draw)) for draw in combinations(values, n)])
            assert result["curve"][str(n)] == pytest.approx(expected, abs=1e-5)
        assert result["collision"] == pytest.approx(8 / 3, abs=1e-5)
        assert result["largest"] == 0.5
        assert result["entropy"] == pytest.approx(np.sqrt(8), abs=1e-5)

    def test_split_is_independent_of_outcomes_and_observation(self):
        r = dict(family="periodic", task="regression", width=32)
        assert partition(r) == partition(dict(r, accepted=False, operation="noisy", address=4))
        assert partition(r) == "reserved"
        assert partition(dict(r, width=16)) == "fit"

    def test_reject_selection_duplicates_and_leaks(self):
        rows = [
            dict(address=i, identity=str(i), accepted=i != 1, delivered=i == 0, sha256=str(i))
            for i in range(3)
        ]
        validate(rows)
        for changes in (
            dict(address=0),
            dict(identity="0"),
            dict(sha256="0"),
            dict(delivered=True),
        ):
            with pytest.raises(ValueError, match="duplicate|rejected"):
                validate([rows[0], dict(rows[1], **changes), rows[2]])


if __name__ == "__main__":
    unittest.main()
