"""Short-table signal tests use only the labeled synthetic prefix."""

import sys
from importlib import import_module
from typing import Any

import numpy as np
import pytest


@pytest.fixture
def audit(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(
        sys,
        "path",
        ["scripts", "scripts/mixture366", "docs/verification/issue367/tabicl", *sys.path],
    )
    return import_module("graph_supply_audit.quality")


def test_disjoint_reproducible_context_samples_and_nested_archive_slices(audit: Any) -> None:
    key = "1234567890abcdef"
    full = audit.slices(3072, 3072, key)
    trimmed = audit.slices(3072, 225, key)
    expected = np.random.default_rng([36776, int(key, 16)]).permutation(3072).reshape(3, 1024)
    assert np.array_equal(expected, full)
    assert np.array_equal(trimmed, full[:, :75])
    short = audit.slices(227, 227, key)
    assert short.shape == (3, 75)
    assert np.unique(short).size == 225
    assert 0 <= short.min() <= short.max() < 227
    for args in [(3200, 170), (227, 3072), (60, 60)]:
        with pytest.raises(ValueError, match="support"):
            audit.slices(*args, key)


@pytest.mark.parametrize("classes", [0, 2, 5])
def test_matched_full_samples_reproduce_frozen_loss_and_short_null_destroys_signal(
    audit: Any, classes: int
) -> None:
    reference = import_module("contrast_probes")
    random = np.random.default_rng(128)
    x = random.normal(size=(1024, 3))
    x[:, 2] = np.nan
    x[:600, 0] = np.nan
    y = (np.arange(1024) % max(classes, 2)).astype(float)
    x[:, 1] = y
    types = [False, True, False]
    original = reference.evaluate(x, y, classes, types)
    assert audit.evaluate(x, y, classes, types) == pytest.approx(original)
    short = audit.evaluate(x[:160], y[:160], classes, types)
    null = audit.evaluate(x[:160], y[:160], classes, types, shuffle=42)
    assert short["reduction"] > 0.75
    assert short["baseline"] == pytest.approx(null["baseline"])
    assert null["reduction"] < 0.15
    if classes == 2:
        assert short["split"] == 1
        assert null["split"] < 0.15


def test_absent_class_and_undefined_probes_stay_visible(audit: Any) -> None:
    x = np.arange(64)[:, None]
    y = np.arange(64) % 2
    y[40:] = 2
    r = audit.evaluate(x, y, 3, [False])
    assert r["baseline"] > 0
    assert r["loss"] > 0
    z = audit.evaluate(x, y * 0, 2, [False])
    assert z["baseline"] == 0
    assert z["reduction"] is None
    assert z["split"] is None
    with pytest.raises(ValueError, match="vocabulary"):
        audit.evaluate(x, y, 2, [False])
    with pytest.raises(ValueError, match="sample"):
        audit.evaluate(x, y[:-1], 3, [False])


def test_pair_same_source_task_and_balance_with_only_the_one_documented_transfer(
    audit: Any,
) -> None:
    def reference(arm: str, classes: int, minor: int, width: int) -> tuple[Any, ...]:
        item = {"identity": f"{arm}-{classes}-{width}"}
        base = dict(classes=classes, minority=minor, features=dict(width=width))
        return item, arm, base, False

    def request(group: str, k: int, balance: str | None, width: int) -> dict[str, Any]:
        return dict(group=group, classes=k, balance=balance, width=width)

    archive = [
        reference("fresh", 2, 20, 32),
        reference("rare", 2, 940, 24),
        reference("fresh", 2, 20, 44),
        reference("history", 0, 0, 24),
        reference("equal-weight", 0, 0, 12),
    ]
    new = {
        0: request("fresh", 2, "rare", 128),
        2: request("fresh", 2, "rare", 64),
        1: request("supplement", 2, "other", 17),
        4: request("equal", 0, None, 2),
        3: request("equal", 0, None, 5),
    }
    mapped = audit.match(archive, new)
    assert mapped[0] == archive[2]
    assert mapped[2] == archive[0]
    assert mapped[1] == archive[1]
    assert len({v[0]["identity"] for v in mapped.values()}) == 5
    assert audit.match(archive[::-1], new) == mapped
    assert sum(v[1] == "history" for i, v in mapped.items() if i in (3, 4)) == 1
    with pytest.raises(ValueError, match="quota"):
        audit.match(archive, {**new, 0: dict(new[0], balance="other")})
    with pytest.raises(ValueError, match="duplicate"):
        audit.match(archive + archive[:1], new)


def test_primary_statistic_cannot_see_the_third_sample_or_queries(audit: Any) -> None:
    key = "1234567890abcdef"
    x = np.arange(600, dtype=float)[:, None]
    y = np.arange(600, dtype=float)
    a = audit.measure(x, y, 0, [False], support=600, key=key, slot=9)
    y[audit.slices(600, 600, key)[2]] *= -1
    b = audit.measure(x, y, 0, [False], support=600, key=key, slot=9)
    assert a["reduction"] == b["reduction"]
    assert a["both_useful"] == b["both_useful"]
    with pytest.raises(ValueError, match="labeled"):
        audit.measure(x, y[:599], 0, [False], support=599, key=key, slot=9)


def test_declared_but_constant_categories_do_not_count_as_active_on_short_support(
    audit: Any,
) -> None:
    key = "1234567890abcdef"
    x = np.zeros((3072, 3))
    x[:, 0] = np.arange(3072)
    x[:, 1] = 2
    x[:, 2] = np.nan
    ids = audit.slices(3072, 96, key)
    x[ids[:, 0], 2] = 3
    x[ids[:, 1], 2] = 2
    hidden = next(i for i in range(len(x)) if i not in ids)
    x[hidden, 1] = 1
    x[hidden, 0] = np.nan
    observed = audit.features(x[ids.ravel()], [False, True, True])
    assert observed["columns"] == 3
    assert observed["active"] == 2
    assert observed["categorical"] == 2
    assert observed["active_categories"] == 1
    assert observed["missing"]
    assert audit.features(x, [False, True, True])["active_categories"] == 2
    subset = audit.features(x[ids[:, 2:].ravel()], [False, True, True])
    assert subset["active"] == 1
    assert subset["active_categories"] == 0
