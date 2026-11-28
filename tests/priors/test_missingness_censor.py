"""Tail boundaries, category membership and conditional mask draw oracles."""

import json
from dataclasses import asdict

import numpy as np
import pytest

from r0.modules import priors as p
from r0.modules.priors.lib.generator_snapshot import snapshot_generator


@pytest.mark.parametrize(
    ("kind", "values", "eligible"),
    [
        ("lower", (0.0,), [True, False, False, False]),
        ("upper", (1.0,), [False, False, False, True]),
        ("inside", (0.0, 1.0), [False, True, True, False]),
        ("outside", (0.0, 1.0), [True, False, False, True]),
        ("categories", (0.0, 2.0), [False, True, False, True]),
    ],
)
@pytest.mark.parametrize("other", [False, True])
def test_censor_predicates_and_rng(
    kind: str, values: tuple[float, ...], eligible: list[bool], other: bool
) -> None:
    x = np.array([[-1.0, -1.0, 9.0], [0.0, 0.0, 9.0], [1.0, 1.0, 9.0], [2.0, 2.0, 9.0]])
    rule = p.MissingnessCensor(kind, values, driver=1 if other else None)
    plan = p.MissingnessPlan("censor", (0, 2), probability=0.6, censoring=rule)
    draw = p.draw_missingness(plan, x, rng=np.random.default_rng(27))
    expected = np.zeros((4, 2))
    expected[:, 0] = np.asarray(eligible) * 0.6
    expected[:, 1] = expected[:, 0] if other else (0.6 if kind in ("upper", "outside") else 0.0)
    oracle = np.random.default_rng(27)
    np.testing.assert_array_equal(draw.mask[:, (0, 2)], oracle.random((4, 2)) < expected)
    np.testing.assert_array_equal(draw.probabilities[:, (0, 2)], expected)
    assert not draw.mask[:, 1].any()
    assert draw.final == snapshot_generator(oracle)
    assert p.missingness_plan_from_dict(json.loads(json.dumps(asdict(plan)))) == plan


def test_invalid_controls_and_legacy_serialization() -> None:
    legacy = p.MissingnessPlan("mcar", (0,), probability=0.5)
    assert "censoring" not in p.missingness_plan_record(legacy)
    with pytest.raises(ValueError, match="unmasked"):
        p.MissingnessPlan(
            "censor", (0,), probability=1, censoring=p.MissingnessCensor("upper", (1.0,), driver=0)
        )
    with pytest.raises(ValueError, match="ordered"):
        p.MissingnessCensor("outside", (2.0, 1.0))
    with pytest.raises(ValueError, match="integer codes"):
        p.MissingnessCensor("categories", (0.5,))
    with pytest.raises(ValueError, match="unused"):
        p.MissingnessPlan(
            "mcar", (0,), probability=0.5, censoring=p.MissingnessCensor("upper", (0.0,))
        )


def test_driver_bounds_preserve_random_stream_and_category_schema_is_explicit() -> None:
    rng = np.random.default_rng(37)
    before = snapshot_generator(rng)
    plan = p.MissingnessPlan(
        "censor", (0,), probability=1, censoring=p.MissingnessCensor("upper", (0.0,), driver=2)
    )
    with pytest.raises(ValueError, match="outside"):
        p.draw_missingness(plan, np.ones((4, 2)), rng=rng)
    assert snapshot_generator(rng) == before
    categorical = p.MissingnessCensor("categories", (1.0,))
    with pytest.raises(ValueError, match="declared encoded"):
        categorical.validate_schema((p.TrainingFeature(),), (0,))
    with pytest.raises(ValueError, match="valid codes"):
        categorical.validate_schema((p.TrainingFeature("categorical", ("only",)),), (0,))
