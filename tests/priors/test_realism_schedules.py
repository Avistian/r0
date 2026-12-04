"""Linear/cosine batch schedules expose exact progress and distinct coupling modes."""

import math
from dataclasses import replace

from r0.modules import priors as p


def controls():
    low = p.RealismProfile(
        "LOW",
        missing_rate=(0.0, 0.0),
        tail_scale=(0.0, 0.0),
        confounding=(0.0, 0.0),
        shortcut_fraction=(0.0, 0.0),
        shortcut_strength=(0.0, 0.0),
        shift=(0.0, 0.0),
    )
    hard = replace(low, name="HARD", shift=(0.0, 4.0))
    layout = p.RealismLayout(
        columns=(0,),
        shortcut_columns=(1,),
        student_df=3.0,
        query_multiplier=-0.5,
        shortcut_noise=0.1,
    )
    return low, hard, layout


def test_linear_cosine_and_step_progress_and_numeric_ranges():
    low, hard, layout = controls()
    for kind, expected in (("linear", 0.25), ("cosine", (1 - math.sqrt(0.5)) / 2), ("step", 0.0)):
        schedule = p.RealismSchedule(
            low, hard, horizon=4, kind=kind, coupling="range-interpolation"
        )
        _, receipt = p.realize_realism_schedule(schedule, layout, seed=7, batch_index=1)
        assert math.isclose(receipt["alpha"], expected, rel_tol=0, abs_tol=1e-15)
        assert math.isclose(
            receipt["realization"]["profile"]["shift"][1], 4 * expected, rel_tol=0, abs_tol=1e-15
        )
        assert p.realize_realism_schedule(schedule, layout, seed=7, batch_index=0)[1]["alpha"] == 0
        assert p.realize_realism_schedule(schedule, layout, seed=7, batch_index=99)[1]["alpha"] == 1


def test_profile_mixture_is_distinct_from_range_interpolation_and_replays():
    import copy

    import pytest

    low, hard, layout = controls()
    schedule = p.RealismSchedule(low, hard, horizon=4, kind="linear", coupling="profile-mixture")
    sequence, receipt = p.realize_realism_schedule(schedule, layout, seed=7, batch_index=1)
    expected = hard if receipt["profile_selection_uniform"] < 0.25 else low
    assert receipt["realization"]["profile"]["shift"] == expected.shift
    assert p.validate_realism_schedule(receipt) == sequence
    changed = copy.deepcopy(receipt)
    changed["alpha"] = 0.75
    with pytest.raises(ValueError, match="replay differs"):
        p.validate_realism_schedule(changed)
    assert (
        p.realize_realism_schedule(schedule, layout, seed=7, batch_index=0)[1]["realization"][
            "profile"
        ]["name"]
        == "LOW"
    )
    assert (
        p.realize_realism_schedule(schedule, layout, seed=7, batch_index=4)[1]["realization"][
            "profile"
        ]["name"]
        == "HARD"
    )
    with pytest.raises(ValueError, match="horizon"):
        p.RealismSchedule(low, hard, horizon=True, kind="linear", coupling="profile-mixture")
