"""Local verification for matched_design."""

import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture
def study(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    root = Path(__file__).parents[2]
    paths = [
        "docs/verification/issue367/tabicl",
        "scripts/mixture366",
        "scripts/mixture367",
        "scripts",
    ]
    monkeypatch.setattr(sys, "path", [*(str(root / p) for p in paths), *sys.path])
    return import_module("matched_design")


def option(
    study: ModuleType,
    i: int,
    *,
    arm: str = "fresh",
    slot: int | None = None,
    width: int = 20,
    score: float = 0.4,
    simple: bool = False,
    minority: int = 960,
) -> object:
    obs = dict(
        source_sha256=f"{i:064x}",
        identity=f"{100 + i:064x}",
        classes=2,
        categorical=2,
        features=dict(width=width, missing=0.0),
        minority=minority,
        support_missing=0,
    )
    quality = dict(
        reduction=score, both_useful=True, both_hard=score < 0.15, simple=simple, targets=2
    )
    return study.Option(arm, slot, "x", obs, quality, None)


def test_fixed_roles_preserve_exact_multiclass_capacity(study: ModuleType) -> None:
    typed = import_module("mixture367.typed_schedule")
    roles = study.fixed_counts()
    for k in (0, *range(2, 11)):
        assert sum(v for (_, c), v in roles.items() if k == c) == sum(
            typed.class_count(n) == k for n in typed.addresses()
        )
    for role, counts in study.blend.COUNTS.items():
        assert roles[role, 2] == counts[0]
        assert roles[role, 0] == counts[2]
        assert sum(roles[role, k] for k in range(3, 11)) == counts[1]


def test_assignment_matches_without_replacement(study: ModuleType) -> None:
    targets = [option(study, 1, width=8), option(study, 2, width=64)]
    narrow = option(study, 3, width=8)
    wide = option(study, 4, width=64)
    simple = option(study, 5, width=8, simple=True)
    assert study.match(targets, [wide, simple, narrow]) == [narrow, wide]
    with pytest.raises(ValueError, match="capacity"):
        study.match(targets, [narrow])


def test_assign_slots_preserves_original_and_allows_only_matched_pairs(study: ModuleType) -> None:
    a = option(study, 1, slot=768)
    b = option(study, 2, arm="native")
    c = option(study, 3, arm="history")
    rows = study.place([("NNH", (b, b, c)), ("common", (a, a, a))], [768, 771])
    assert rows[768][1] == (a, a, a)
    assert rows[771][1] == (b, b, c)
    with pytest.raises(ValueError, match="class"):
        study.place([("NNH", (b, b, c))], [769])
    with pytest.raises(ValueError, match="repeated"):
        study.place([("common", (a, a, a)), ("common", (a, a, a))], [768, 771])


def test_graph_quota_is_rare_aware_and_retains_all_positions(study: ModuleType) -> None:
    rows = [option(study, j, minority=100 if j < 5 else 1100) for j in range(9)]
    selected = study.take_common(rows, 5, 3, False, False)
    assert len(selected) == 5
    assert sum(r.imbalanced for r in selected) == 3
    with pytest.raises(ValueError, match="capacity"):
        study.take_common(rows, 5, 0, False, False)
