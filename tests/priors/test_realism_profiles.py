"""Authored profile ranges compile to existing observation controls without hidden defaults."""

from r0.modules import priors as p


def test_profile_endpoints_compile_exact_controls():
    profile = p.RealismProfile(
        "LOW",
        missing_rate=(0.1, 0.1),
        tail_scale=(0.2, 0.2),
        confounding=(0.3, 0.3),
        shortcut_fraction=(1.0, 1.0),
        shortcut_strength=(0.5, 0.5),
        shift=(0.6, 0.6),
    )
    layout = p.RealismLayout(
        columns=(0,),
        shortcut_columns=(1,),
        student_df=3.0,
        query_multiplier=-0.5,
        shortcut_noise=0.1,
    )
    sequence, receipt = p.realize_realism_profile(profile, layout, seed=7, batch_index=2)
    assert receipt["sampled"] == dict(
        missing_rate=0.1,
        tail_scale=0.2,
        confounding=0.3,
        shortcut_fraction=1.0,
        shortcut_strength=0.5,
        shift=0.6,
    )
    assert receipt["shortcut_columns"] == [1]
    assert [s.kind for s in sequence.stages] == [
        "moments",
        "measurements",
        "confounding",
        "support-shortcut",
        "query-shifts",
        "mask",
    ]
    assert sequence == p.realize_realism_profile(profile, layout, seed=7, batch_index=2)[0]


def test_profile_receipt_replays_draws_and_refuses_changed_controls():
    import copy

    import pytest

    profile = p.RealismProfile(
        "HARD",
        missing_rate=(0.0, 0.3),
        tail_scale=(0.0, 0.2),
        confounding=(0.0, 0.3),
        shortcut_fraction=(0.0, 1.0),
        shortcut_strength=(0.0, 1.0),
        shift=(0.0, 0.6),
    )
    layout = p.RealismLayout(
        columns=(0,),
        shortcut_columns=(1,),
        student_df=3.0,
        query_multiplier=-0.5,
        shortcut_noise=0.1,
    )
    sequence, receipt = p.realize_realism_profile(profile, layout, seed=7, batch_index=2)
    for i, field in enumerate(
        (
            "missing_rate",
            "tail_scale",
            "confounding",
            "shortcut_fraction",
            "shortcut_strength",
            "shift",
        )
    ):
        lo, hi = getattr(profile, field)
        assert receipt["sampled"][field] == lo + (hi - lo) * receipt["uniforms"][i]
    assert p.validate_realism_realization(receipt) == sequence
    changed = copy.deepcopy(receipt)
    changed["sampled"]["shift"] += 1
    with pytest.raises(ValueError, match="replay differs"):
        p.validate_realism_realization(changed)
    assert (
        p.realize_realism_profile(profile, layout, seed=7, batch_index=3)[1]["identity"]
        != receipt["identity"]
    )


def test_bundle_requires_nested_named_supports_and_preserves_zero_profile():
    from dataclasses import replace

    import pytest

    low = p.RealismProfile(
        "LOW",
        missing_rate=(0.0, 0.0),
        tail_scale=(0.0, 0.0),
        confounding=(0.0, 0.0),
        shortcut_fraction=(0.0, 0.0),
        shortcut_strength=(0.0, 0.0),
        shift=(0.0, 0.0),
    )
    mild = replace(low, name="MILD", missing_rate=(0.0, 0.1))
    hard = replace(mild, name="HARD", missing_rate=(0.0, 0.2))
    bundle = p.RealismProfiles(low, mild, hard)
    assert bundle.low == low
    with pytest.raises(ValueError, match="nested"):
        p.RealismProfiles(low, replace(mild, missing_rate=(0.0, 0.3)), hard)
    layout = p.RealismLayout(
        columns=(0,),
        shortcut_columns=(1,),
        student_df=3.0,
        query_multiplier=-0.5,
        shortcut_noise=0.1,
    )
    sequence, receipt = p.realize_realism_profile(low, layout, seed=7, batch_index=2)
    assert [s.kind for s in sequence.stages] == ["moments"]
    assert receipt["shortcut_columns"] == []
