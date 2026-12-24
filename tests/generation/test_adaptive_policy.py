"""Only supported, current, sealed synthetic evidence may steer these draws."""

import copy
from collections.abc import Iterator
from importlib import import_module
from typing import Any

import pytest

pytestmark = pytest.mark.usefixtures("pretrain_scripts")


def examples(*, reverse: bool = False, n: int = 400) -> Iterator[dict[str, Any]]:
    for k in (0, 2, 4):
        for i in range(n):
            hard = bool(i % 2) != reverse
            z = [0.6, float(i % 2), 1.0, 0.6, 0.8, 0.25, 0, 4, 8, k, 1, 0, 0]
            yield dict(descriptors=z, teacher=0.6, student=0.2 if hard else 0.65)


def test_current_weakness_changes_the_selected_cell() -> None:
    adaptive = import_module("graph_supply.adaptive")
    curriculum_fit = import_module("pretrain.curriculum_fit")

    rows = list(examples())
    before = curriculum_fit.fit(rows)
    after = curriculum_fit.fit(list(examples(reverse=True)))
    for i, row in enumerate(rows):
        vector = row["descriptors"]
        assert adaptive.priority(before, vector) == bool(i % 2)
        assert adaptive.priority(after, vector) != bool(i % 2)
        assert not adaptive.priority(before, [-0.1, *vector[1:]])
        assert not adaptive.priority(before, [0.99, *vector[1:]])


def test_low_evidence_or_unlearnable_noise_cannot_activate() -> None:
    curriculum_fit = import_module("pretrain.curriculum_fit")

    with pytest.raises(ValueError, match="insufficient learnable"):
        curriculum_fit.fit(list(examples(n=5)))
    rows = list(examples())
    for row in rows:
        row.update(teacher=0.01, student=-0.9)
    with pytest.raises(ValueError, match="insufficient learnable"):
        curriculum_fit.fit(rows)


@pytest.mark.parametrize("bad", ["teacher", "student", "descriptors"])
def test_nonfinite_calibration_rejected(bad: str) -> None:
    curriculum_fit = import_module("pretrain.curriculum_fit")

    rows = list(examples())
    rows[0][bad] = [float("nan")] * 13 if bad == "descriptors" else float("inf")
    with pytest.raises(ValueError, match="invalid synthetic measurements"):
        curriculum_fit.fit(rows)


def packet() -> dict[str, Any]:
    return dict(
        arm="pretrain",
        policy="metered-45m-v1",
        cores=64,
        first=7570000,
        stage="A",
        tables=1080000,
        campaign=dict(total=45000000, version="pretrain-91-7-2-v1"),
    )


def test_bind_to_this_allocation_and_current_checkpoint_only() -> None:
    adaptive = import_module("graph_supply.adaptive")
    curriculum_fit = import_module("pretrain.curriculum_fit")

    p = packet()
    models = curriculum_fit.fit(list(examples()))
    spec = adaptive.policy(p, models, 6490000, "a" * 64, "b" * 64)
    assert adaptive.require(p, spec) == models
    for field in ("version", "models", "checkpoint", "evidence", "through", "tables", "first"):
        bad = copy.deepcopy(spec)
        bad[field] = None
        with pytest.raises(ValueError, match="invalid synthetic curriculum"):
            adaptive.require(p, bad)
    for k, v in (("stage", "B"), ("cores", 8), ("first", 8650000), ("policy", None)):
        with pytest.raises(ValueError, match="metered campaign|invalid synthetic curriculum"):
            adaptive.require({**p, k: v}, spec)
    for through in (0, p["first"] + 1):
        with pytest.raises(ValueError, match="invalid synthetic curriculum"):
            adaptive.policy(p, models, through, "a" * 64, "b" * 64)


def test_resealed_unbounded_tree_or_nonfinite_cut_refused() -> None:
    adaptive = import_module("graph_supply.adaptive")
    curriculum_fit = import_module("pretrain.curriculum_fit")

    models = curriculum_fit.fit(list(examples()))
    for kind in ("threshold", "leaf", "feature", "trees"):
        bad = copy.deepcopy(models)
        if kind == "threshold":
            bad[0]["threshold"] = float("nan")
        elif kind == "leaf":
            bad[0]["trees"][0] = 100.0
        elif kind == "feature":
            bad[0]["trees"][0] = [99, 0.0, 0.01, 0.02]
        else:
            bad[0]["trees"] *= 2
        with pytest.raises(ValueError, match="JSON compliant|invalid synthetic curriculum"):
            adaptive.policy(packet(), bad, 6490000, "a" * 64, "b" * 64)
