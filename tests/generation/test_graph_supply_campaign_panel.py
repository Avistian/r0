"""Variable-size checks must preserve the requested width and both campaign boundaries."""

import sys
from collections import Counter
from importlib import import_module

import pytest


def test_pre_admission_panel_has_distinct_seeds_and_full_roles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    x = import_module("graph_supply_audit.campaign_panel")
    rows = list(x.panel())
    assert Counter(stage for stage, _, _ in rows) == {"A": 1870, "B": 400, "C": 400}
    assert len({q.address for _, q, _ in rows}) == len(rows)
    assert all(2**31 <= q.address < 2**32 for _, q, _ in rows)
    for stage in ("A", "B", "C"):
        part = [(q, w) for k, q, w in rows if k == stage]
        assert {q.group for q, _ in part} == {"typed", "native", "history", "nine-wide"}
        assert len({w for _, w in part}) >= 6
        assert all(1 <= w <= 512 for _, w in part)


def test_variable_comparisons_still_require_the_declared_width(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    profile = import_module("graph_supply_audit.profile")
    row = dict(
        width=7,
        columns=7,
        status="ok",
        fit_rows=45,
        original=True,
        optimized=True,
        failed_columns=0,
        max_ks=0.0,
        target_ks=0.0,
        class_gap=0.0,
        passed=True,
        identical=True,
        pvalue=0.0,
        new_pvalue=0.0,
    )
    assert profile.parity([row])["failed"] == 1
    assert profile.parity([row], variable_width=True)["failed"] == 0
    assert profile.parity([dict(row, columns=6)], variable_width=True)["failed"] == 1
    assert profile.parity([dict(row, width=513, columns=513)], variable_width=True)["failed"] == 1
