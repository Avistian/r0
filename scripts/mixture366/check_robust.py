"""Small offline counterexamples for the three-panel protocol."""

import unittest
from unittest.mock import patch

import numpy as np
import pytest
from report import KEYS, TASKS, support
from response import FAMILIES, N
from robust_draws import curved
from robust_search import CENSUS, LAWS, REPEATS, compose, coverage, grid, rank


class RobustTests(unittest.TestCase):
    def test_arena_has_separate_tasks_and_class_counts(self):
        from arena366 import audit

        def row(n, task, ok=True):
            return dict(features={"width": 8}, classes=n, task=task, accepted=ok)

        targets = [
            dict(did=i, predictors=w, classes=c)
            for i, (w, c) in enumerate([(5, 2), (8, 3), (9, 2), (8, 0)])
        ]
        data = audit(
            targets,
            {"profile": [row(2, TASKS[0])] * 5 + [row(3, TASKS[0], False), row(0, TASKS[1])]},
        )
        clf, reg = [data[t]["profiles"]["profile"] for t in TASKS]
        assert clf["mean_support"] == [5, 0, 0]
        assert clf["five"] == reg["one"] == 1
        assert reg["five"] == 0
        assert reg["distance_tv"] == 0
        assert clf["distance_tv"] == pytest.approx(2 / 3)

    def test_split_rejects_misaligned_width_and_duplicate_address(self):
        from robust_tasks import split

        a = dict(task=TASKS[0], width=8, address=1)
        b = dict(task=TASKS[1], width=8, address=2)
        assert split([a, b], [dict(a, address=3), b]) == [a, b]
        with pytest.raises(ValueError, match="unmatched"):
            split([a], [dict(a, width=9)])
        with pytest.raises(ValueError, match="repeated"):
            split([a, b], [a, dict(b, address=1)])

    def test_no_promotion_from_only_one_measure(self):
        from robust_final import choose

        def item(q, primary):
            return dict(
                counts=dict(clf=10, clf_pass=10, weak=0, worker_s=1, delivered=10),
                sensitivity={t: dict(q10=q, mean=q) for t in TASKS},
                after={TASKS[0]: dict(coverage=primary)},
            )

        old = item(0.82, 0.84)
        assert choose(dict(old=old, split=item(0.83, 0.84)), "old") == "old"
        assert choose(dict(old=old, split=item(0.81, 0.88)), "old") == "old"
        assert choose(dict(old=old, split=item(0.83, 0.85)), "old") == "split"

    def test_equal_sampling(self):
        rng = np.random.default_rng(42)

        def row(i):
            return dict(
                family=FAMILIES[i % 7],
                task=TASKS[i % 2],
                accepted=i % 11 != 0,
                features=dict(zip(KEYS, rng.normal(size=len(KEYS)), strict=True)),
                scores={"gbdt": 0.65},
            )

        anchor = [row(i) for i in range(75)]
        native = [row(i) for i in range(60)]
        pools = {law: [row(i) for i in range(120)] for law in LAWS}
        for j in (2, 4, 8, 10):
            pools["curved"][j]["accepted"] = False
        codes = ["0000000", "2222222", "2010122"]
        for task in TASKS:
            result = coverage(anchor, native, pools, task, codes)
            for i, code in enumerate(codes):
                rows = compose({"none": pools}, f"none/{code}")
                for j in (0, REPEATS - 1):
                    scalar = support(
                        dict(native=native, candidate=rows), anchor, {}, True, seed=366 + j
                    )
                    assert round(result[i, j], 6) == scalar["candidate"][task]["coverage"]

    def test_grid(self):
        assert len(set(grid())) * len(CENSUS) == 2916
        assert all(len(code) == 7 and code[0] != "1" and code[-1] != "1" for code in grid())

    def test_response_does_not_fit_on_query(self):
        rng = np.random.default_rng(8)
        x = rng.normal(size=(1024, 16))
        y = rng.integers(10, size=1024)
        other = x.copy()
        other[N:] = 100
        labels = y.copy()
        labels[N:] = 3
        for f in FAMILIES:
            for i in (0, 1):
                a = curved(x, y, i, f)
                b = curved(other, labels, i, f)
                np.testing.assert_equal(a[:N], b[:N])
                if i:
                    assert 0 <= min(a) <= max(a) < 10

    def test_worst_panel_overrides_mean(self):
        good = dict(low_clf=0.86, low_reg=0.87, et=0.98, weak=0.01, mean_clf=0.87, seconds=0.6)
        bad = dict(good, low_clf=0.84, mean_clf=0.9)
        assert rank([good, good]) > rank([good, bad])

    def test_no_confirmation_in_freeze(self):
        import robust_search

        seen = []

        def record(root, seed):
            seen.append(seed)
            return {
                "only": dict(
                    low_clf=0.85, low_reg=0.8, et=0.9, weak=0.03, mean_clf=0.9, seconds=0.1
                )
            }

        with (
            patch.object(robust_search, "screen", record),
            pytest.raises(ValueError, match="incomplete"),
        ):
            robust_search.freeze(None)
        assert seen == [36710, 36720]


if __name__ == "__main__":
    unittest.main()
