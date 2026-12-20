"""Wider FP32 controls retain the original recipe limits."""

import pytest

from r0.modules import priors as p


def test_fp32_analytic_limits_do_not_change_original_recipe() -> None:
    old = p.LinearRecipe(features=128, active_features=128, signal_features=128)
    with pytest.raises(ValueError, match="64"):
        p.FourierRecipe(task=old, family="periodic", terms=128)
    wide = p.LinearRecipe(
        features=512, active_features=512, signal_features=512, version="linear-fp32-v1"
    )
    p.FourierRecipe(task=wide, family="periodic", terms=512)
    with pytest.raises(ValueError, match="512"):
        p.FourierRecipe(task=wide, family="periodic", terms=513)
    p.GroupedLinearRecipe(task=wide, group_size=512)
