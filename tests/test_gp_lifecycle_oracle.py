"""The GP verification oracle rejects wrong outputs rather than merely decoding them."""

import importlib.util
import math
from dataclasses import replace
from pathlib import Path

from r0.modules import priors as p


def load():
    path = Path(__file__).resolve().parents[1] / "scripts/verify_gp_lifecycle/oracle.py"
    spec = importlib.util.spec_from_file_location("gp_lifecycle_oracle", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_conditional_gp_oracle_detects_wrong_values():
    draw = p.build_gp_columns(
        ((0.0,), (math.sqrt(2 * math.log(2)),)),
        ((2.0,), (0.0,)),
        kernels=(p.GPColumnKernel(length_scale=1.0),),
    )
    assert load().gp_draw(draw)["passed"]
    assert not load().gp_draw(replace(draw, values=((2.0,), (2.0,))))["passed"]


def test_target_oracle_keeps_orientation_and_both_quadratic_cross_terms():
    oracle = load()
    linear = p.GPColumnTarget("linear", ((2.0,), (3.0,)), (1.0,))
    assert oracle.values(linear, ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0))).tolist() == [
        [1.0],
        [3.0],
        [4.0],
    ]
    quadratic = p.GPColumnTarget(
        "quadratic", ((0.0,), (0.0,)), (0.0,), quadratic=(((1.0, 2.0), (4.0, 5.0)),)
    )
    assert oracle.values(quadratic, ((1.0, 1.0),)).tolist() == [[12.0]]
