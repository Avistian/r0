"""Deployment requires evidence on separate matched synthetic examples."""

from importlib import import_module
from types import SimpleNamespace
from typing import Any

import pytest

pytestmark = pytest.mark.usefixtures("pretrain_scripts")


def _packet() -> dict[str, Any]:
    return dict(
        first=7570000,
        stage="A",
        tables=1080000,
        cores=64,
        arm="pretrain",
        campaign=dict(total=45000000, version="pretrain-91-7-2-v1"),
    )


def test_preview_only_binds_an_exact_metered_policy() -> None:
    launch = import_module("pretrain.launch")
    adaptive = import_module("graph_supply.adaptive")
    p = _packet()
    launch.configure(p, SimpleNamespace())
    assert p == _packet()
    args = SimpleNamespace(campaign45=True, adaptive=None)
    launch.configure(p, args)
    assert p["policy"] == "metered-45m-v1"
    assert "adaptive" not in p
    models = [dict(trees=[0.1] * 16, threshold=0.1) for _ in range(3)]
    args.adaptive = adaptive.policy(p, models, 6490000, "a" * 64, "b" * 64)
    launch.configure(p, args)
    assert p["adaptive"] == args.adaptive
    args.campaign45 = False
    with pytest.raises(ValueError, match="curriculum"):
        launch.configure(_packet(), args)
    args.campaign45 = True
    with pytest.raises(ValueError, match="curriculum"):
        launch.configure(dict(_packet(), first=8650000), args)


def _report() -> dict[str, Any]:
    return dict(
        matches=2020,
        exhausted=28,
        priority=1440,
        limit=580,
        control=dict(witness_rate=0.05, signal_rate=0.7, solved_rate=0.2),
        selected=dict(witness_rate=0.08, signal_rate=0.75, solved_rate=0.1),
        gap_gain=0.004,
        gap_gain_low=0.0007,
        gap_gain_high=0.007,
    )


def test_need_held_out_gain_and_actual_exposure() -> None:
    gate = import_module("pretrain.curriculum_gate")
    assert gate.decide(_report()) == []
    for changes in [
        dict(matches=300),
        dict(priority=1200, limit=820),
        dict(limit=3),
        dict(exhausted=512),
        dict(gap_gain_low=-0.001),
        dict(gap_gain=float("nan")),
    ]:
        assert gate.decide({**_report(), **changes})
    for key, value in (("witness_rate", 0.05), ("signal_rate", 0.69), ("solved_rate", 0.25)):
        r = _report()
        r["selected"][key] = value
        assert gate.decide(r)


def test_pair_proof_requires_distinct_trials_and_existing_rejections() -> None:
    gate = import_module("pretrain.curriculum_gate")
    challenges = import_module("pretrain.challenges")

    def score(skill: float) -> dict[str, Any]:
        return dict(teacher=0.43, student=0.36, descriptors=[skill, *([0.0] * 8), 2, 0, 0, 0])

    models = [dict(trees=[0.1] * 16, threshold=0.01)] * 3
    r = dict(
        index=0,
        role=["A", 11, "native", 2, None, 256, 7],
        attempts=4,
        redraws=1,
        original=challenges.address(109, 0, 0),
        address=challenges.address(109, 0, 3),
        outcome="priority",
        control=score(-0.1),
        selected=score(0.5),
    )
    gate.decision(109, r, models)
    for change in (
        dict(original=challenges.address(9, 0, 0)),
        dict(redraws=0),
        dict(outcome="limit"),
        dict(redraws=3),
        dict(control=score(0.2)),
        dict(original=r["address"]),
        dict(selected=score(0.03)),
    ):
        with pytest.raises(ValueError, match="matched"):
            gate.decision(109, {**r, **change}, models)


def test_no_curriculum_code_or_review_inputs_in_worker_archive() -> None:
    launch = import_module("pretrain.launch")
    assert "scripts/graph_supply" in launch.PAYLOAD
    assert ":(exclude)scripts/graph_supply/dev_worker.py" in launch.PAYLOAD
    for name in ("challenges", "calibrate", "curriculum_fit", "curriculum_gate"):
        assert f"scripts/pretrain/{name}.py" not in launch.PAYLOAD
