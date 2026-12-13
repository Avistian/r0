"""Small counterexamples for the offline #367 challenger handoff."""

import unittest

import pytest
from open_challengers import delivery


class DeliveryTest(unittest.TestCase):
    def test_missing_and_repeated_choices_fail_closed(self):
        rows = [
            dict(
                address=i,
                sha256=str(i),
                identity=str(i),
                task="classification" if i < 672 else "regression",
                accepted=True,
            )
            for i in range(2400)
        ]
        assert sum(r["delivered"] for r in delivery(rows, rows[:1008])) == 1008
        for chosen in (
            rows[:1007],
            rows[:1008] + rows[:1],
            rows[:1007] + [dict(rows[1007], identity="absent")],
        ):
            with pytest.raises(ValueError, match="unmatched delivery"):
                delivery(rows, chosen)

    def test_exact_floors_pass_but_lower_quantile_breach_is_visible(self):
        from open_report import missed

        row = dict(clf=0.85, clf_q10=0.85, reg=0.8, reg_q10=0.8)
        assert not missed(row)
        assert missed(dict(row, reg_q10=0.79999, clf=0.84)) == ["clf", "reg_q10"]

    def test_tied_leaders_are_retained(self):
        from open_report import leaders

        rows = [dict(name=k, panels=32, a=2, b=3) for k in ("x", "y")]
        rows.append(dict(name="z", panels=32, a=2, b=2))
        assert leaders(rows, ["a", "b"]) == dict(
            leaders=dict(a=["x", "y", "z"], b=["x", "y"]), frontier=["x", "y"]
        )

    def test_published_membership_counts_reproduce_every_catalog_mean(self):
        from collections import Counter

        from open_report import CATALOG, NAMES, PAIRED, csv_rows

        folder = PAIRED / "open-challengers"
        summary = {row["name"]: row for row in csv_rows(folder / "summary.csv")}
        assert set(summary) == {*NAMES, "native"}
        totals = Counter()
        members = set()
        for path in (folder / "catalog").glob("*.csv"):
            group = "_".join(path.stem.split("-")[:2])
            for row in csv_rows(path):
                key = group, row["dataset"]
                assert key not in members
                members.add(key)
                for name in summary:
                    count = int(row[name])
                    assert 0 <= count <= 3200
                    totals[group, name] += count
        assert len(members) == 762
        for group in CATALOG:
            for name in summary:
                assert totals[group, name] / 3200 == float(summary[name][group])
