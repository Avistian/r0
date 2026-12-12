from collections import Counter

import pytest

from r0.modules import generation as g


def test_control_crosses_every_family_with_each_shape_and_task() -> None:
    plan = g.TrainingMixture("control")
    panel = [plan.proposal(i) for i in range(576)]
    counts = Counter((p.family, p.width, p.classes == 0) for p in panel)
    assert len(counts) == 48 * 4 * 2
    assert {v for (_, _, reg), v in counts.items() if reg} == {1}
    assert {v for (_, _, reg), v in counts.items() if not reg} == {2}


def test_reconstructed_i2_restores_outer_laws() -> None:
    plan = g.TrainingMixture("reference")
    proposal = plan.proposal(1)
    controls = proposal.component()["mechanism"]["construction"]["controls"]["request"]
    assert controls["proposals"]["filter_unpredictable_graphs"]
    assert controls["proposals"]["max_nodes"] == 32
    assert controls["geometry"]["topology"]["nodes"] == 32
    assert controls["geometry"]["calibration_rows"] == 1024
    assert (
        g.production_family_components()["graph/source-i2"]["mechanism"]["construction"][
            "controls"
        ]["request"]["proposals"]["max_nodes"]
        == 8
    )


def test_argmax_and_observation_depend_only_on_context() -> None:
    import numpy as np

    plan = g.TrainingMixture("compact", rows=128, context=80)
    draw = plan.proposal(1)
    rng = np.random.default_rng(42)
    x = rng.normal(size=(128, 16))
    prob = np.tile([0.75, 0.25], (128, 1))
    prob[1::2] = [0.3, 0.7]
    y = np.zeros(128, dtype=int)
    first = plan.observe(1, x, y, prob)
    assert first.y.tolist() == [0, 1] * 64
    assert first.ceiling == 1
    assert first.original_ceiling == pytest.approx(0.725)
    x[80:] *= 50
    prob[80:] = [0.99, 0.01]
    second = plan.observe(1, x, y, prob)
    np.testing.assert_equal(first.x[:80], second.x[:80])
    assert first.pvalue == second.pvalue
    assert first.accepted == second.accepted
    assert draw.family in plan.weights


def test_replay_and_official_core_fail_closed() -> None:
    plan = g.TrainingMixture("compact")
    first = plan.draw(1)
    assert first.identity == plan.draw(1).identity
    with pytest.raises(ValueError, match="external"):
        g.TrainingMixture("reference", core="official").draw(1)


def test_weighted_core_and_rejected_draws() -> None:
    import numpy as np

    plan = g.TrainingMixture("diverse", core="official")
    core = [i for i in range(1200) if plan.proposal(i).family == "graph/source-i2-tabiclv2"]
    assert len(core) == 660
    index = next(i for i in core if i % 3)
    table = plan.observe(index, np.ones((1024, 2)), np.zeros(1024))
    assert table.reason == "constant target"
    with pytest.raises(ValueError, match="rejected"):
        table.episode()


def test_temperature_and_original_sampling_are_distinct_replayable_modes() -> None:
    import numpy as np

    x = np.arange(128, dtype=float)[:, None]
    y = np.zeros(128, dtype=int)
    probs = np.tile([0.1, 0.9], (128, 1))
    original = g.TrainingMixture("compact", rows=128, context=80, temperature=None)
    cold = g.TrainingMixture("compact", rows=128, context=80, temperature=0.5)
    assert original.observe(1, x, y, probs).y.tolist() == y.tolist()
    draw = cold.observe(1, x, y, probs)
    assert draw.ceiling == pytest.approx(81 / 82)
    assert draw.identity == cold.observe(1, x, y, probs).identity
    with pytest.raises(ValueError, match="invalid probabilities"):
        cold.observe(1, x, y, probs * 2)
    with pytest.raises(ValueError, match="temperature"):
        g.TrainingMixture("diverse", temperature=-0.01)
