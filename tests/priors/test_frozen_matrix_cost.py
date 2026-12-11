"""Public point realizations retain raw float bits without scalar callbacks."""

import cProfile

import numpy as np

from r0.modules import priors as p


def test_point_matrix_freezing_preserves_raw_bits_with_row_bounded_callbacks() -> None:
    context = p.JointSamplingContext(np.random.default_rng(28), mode="global")
    plan = p.sample_joint_points(context, "cloud", count=32, dimension=32, vector_family="uniform")
    capture = p.RawDrawLedger()
    profile = cProfile.Profile()
    with profile:
        cloud = p.materialize_joint_points(
            plan, context.freeze(), rng=np.random.default_rng(17), capture=capture
        )
    records = {record.role: record for record in capture.freeze()}
    for role, value in (
        ("point-centers", cloud.centers),
        ("point-factors", cloud.factors),
        ("point-innovations", cloud.innovations),
    ):
        record = records[role]
        expected = np.asarray(record.values, dtype=np.float64).reshape(record.shape)
        actual = np.asarray(value, dtype=np.float64)
        np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))
    retained_rows = len(cloud.centers) + sum(map(len, cloud.factors)) + len(cloud.innovations)
    callbacks = sum(
        stat.callcount
        for stat in profile.getstats()
        if not isinstance(stat.code, str)
        and stat.code.co_filename.endswith("/joint_point_realization.py")
        and stat.code.co_qualname.startswith("frozen_matrix.<locals>")
    )
    assert callbacks <= 3 * retained_rows + 100
