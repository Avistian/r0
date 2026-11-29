"""Probability averaging preserves backend ties before selecting a hard label."""

import torch

from r0.modules import priors


def test_probability_mean_sums_before_dividing_to_preserve_class_tie() -> None:
    # Minimized from three sklearn RF leaves: averaging each leaf separately
    # makes class 1 larger by one ULP, whereas sklearn's total has a 0/1 tie.
    values = ((1 / 14, 11 / 14, 2 / 14), (1.0, 0.0, 0.0), (0.0, 2 / 7, 5 / 7))
    trees = tuple(
        priors.FittedSplitTable((-2,), (-2.0,), (-1,), (-1,), (value,)) for value in values
    )
    function = priors.FrozenFittedTreeFunction(
        1, (priors.FittedTreeOutput(trees, "probability_mean", (2, 7, 9)),)
    )
    inputs = torch.zeros((1, 1), dtype=torch.float64)
    assert priors.evaluate_frozen_function(function, inputs).item() == 2
    scores = priors.inspect_fitted_tree_scores(function, inputs)[0]
    assert scores[0, 0].item() == scores[0, 1].item()
