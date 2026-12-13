"""Fresh width experiments must stay separate from the regular experiment."""

import unittest
from collections import Counter

from wide_joint import jobs


class Wide(unittest.TestCase):
    def test_balanced_widths(self):
        all_ids = set()
        for j in range(48):
            rows = jobs(j)
            assert len(rows) == 120
            assert Counter((i % 3 == 0, w) for i, _, _, w in rows) == {
                (t, w): 10 if t else 20 for t in (True, False) for w in [96, 192, 384, 512]
            }
            all_ids.update(i for i, _, _, _ in rows)
        assert len(all_ids) == 48 * 120
        assert min(all_ids) >= 547200

    def test_width_budget_preserves_task_and_role(self):
        import numpy as np
        from wide_score import TASKS, pick, role

        rows = {}
        extra = {}
        for j, t in enumerate(TASKS):
            rows[t] = []
            for group, n in enumerate(((280, 96, 296), (224, 0, 112))[j]):
                rows[t].extend(
                    dict(
                        task=t,
                        address=10000 * j + group * 1000 + i,
                        family="graph-augmented" if group < 2 else "quadratic",
                        operation="native" if group == 0 else "curved",
                    )
                    for i in range(n)
                )
            extra[t] = [
                dict(task=t, address=20000 + 1000 * j + i, family="periodic", operation="curved")
                for i in range(40)
            ]
        chosen = pick(rows, extra, 60)
        assert np.bincount([role(r) for r in chosen]).tolist() == [504, 96, 408]
        assert Counter(r["task"] for r in chosen if r["address"] >= 20000) == dict(
            classification=40, regression=20
        )
