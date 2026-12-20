"""Queue inputs for real local windows with explicitly modeled GPU times."""

import sys
from importlib import import_module
from typing import Any

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(sys, "path", ["scripts", "scripts/mixture366", *sys.path])
    return import_module("graph_supply_audit.window_wait")


def test_hold_out_each_complete_gpu_trial_and_separate_cold_start(study: Any) -> None:
    samples = [
        (128, 3, 200),
        (256, 512, 5),
        (667, 33, 65),
        (313, 12, 107),
        (322, 11, 101),
        (2407, 119, 4),
        (351, 25, 48),
        (227, 333, 10),
        (134, 187, 4),
    ]
    design = np.array([study.features(*s) for s in samples])
    params = np.array([0.2, 0.3, 0.1, 0.4, 0.2])
    matrix = np.column_stack((design, design @ params))
    fit = np.vstack([matrix[:5], matrix])
    fit[:5, -1] += 2
    inputs = {k: fit.copy() for k in ("a", "b", "c")}
    held, weights = study.validate_fit(inputs)
    np.testing.assert_allclose(weights, params)
    for check in held:
        assert check["warm_groups"] == 9
        assert check["error_pct"] == pytest.approx(0, abs=1e-8)
        assert check["cold_extra_s"] == pytest.approx(10)
    inputs["a"][5:, -1] *= 2
    changed, _ = study.validate_fit(inputs)
    assert changed[0]["error_pct"] == pytest.approx(-50)
    assert changed[0]["absolute_error_pct"] == pytest.approx(50)


def test_refuse_an_unidentifiable_timing_model(study: Any) -> None:
    with pytest.raises(ValueError, match="fit"):
        study.validate_fit({k: np.ones((20, 6)) for k in ("a", "b", "c")})
    with pytest.raises(ValueError, match="shape"):
        study.features(60000, 12, 4)


def test_calibration_charges_refusals_and_preserves_a_measured_floor(study: Any) -> None:
    local = dict(rare=dict(cpu_s=2, delivered=10), native=dict(cpu_s=8, delivered=5))
    gpu = dict(rare=dict(service_s=3, delivered=10), native=dict(service_s=4, delivered=5))
    weights = study.ratios(local, gpu)
    assert weights == {"rare": 1.5, "native": 0.5}
    local["rare"]["delivered"] = 9
    with pytest.raises(ValueError, match="control"):
        study.ratios(local, gpu)
    assert study.stress_floor(30, 20) == 1
    assert study.stress_floor(30, 60) == 2
    with pytest.raises(ValueError, match="time"):
        study.stress_floor(0, 20)


def test_admission_outcomes_stay_visible_after_rescaling(study: Any) -> None:
    r = dict(
        group="typed",
        balance="rare",
        cpu=2.0,
        wall=2.2,
        status="refused",
        reason="constant_target",
        attempt=1,
        slot=1,
        gid=0,
        address=55,
    )
    projected = study.service(r, {"rare": 1.5})
    assert projected["status"] == "refused"
    assert projected["wall"] == 3
    assert projected["attempt"] == 1
    assert r["wall"] == 2.2
    with pytest.raises(ValueError, match="service"):
        study.service(dict(r, cpu=float("nan")), {"rare": 1.5})
