"""An internal matrix used three times in a construction still requires independent replay."""

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from r0.modules import priors


def test_compute_one_value_per_frozen_matrix_and_recompute_during_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context = priors.JointSamplingContext(np.random.default_rng(42))
    plan = priors.sample_joint_function(
        context,
        "equation",
        input_width=8,
        output_width=12,
        calibration_rows=16,
        prior=priors.JointFunctionPrior(
            functions="quad", matrix=priors.JointMatrixPrior(families=("gaussian",))
        ),
    )
    decisions = context.freeze()
    materialize = priors.NormalizedWeights.materialize
    calls: list[int] = []

    def measured(matrix: priors.NormalizedWeights) -> Any:
        calls.append(id(matrix))
        return materialize(matrix)

    monkeypatch.setattr(priors.NormalizedWeights, "materialize", measured)
    fn = priors.materialize_joint_function(plan, decisions, rng=np.random.default_rng(83))
    assert isinstance(fn, priors.JointMatrixFunctionRealization)
    expected = [id(m) for m in fn.matrix.matrices]
    assert len(set(expected)) == 12
    assert calls == expected
    assert isinstance(fn.function, priors.FrozenQuadraticFunction)
    assert fn.matrix.materialize() == fn.function.matrices
    assert calls == expected * 2
    forged = replace(fn.function, matrices=tuple(reversed(fn.function.matrices)))
    with pytest.raises(ValueError, match="equation differs"):
        replace(fn, function=forged)
    assert calls == expected * 3

    again = priors.materialize_joint_function(plan, decisions, rng=np.random.default_rng(83))
    assert again == fn
    assert isinstance(again, priors.JointMatrixFunctionRealization)
    assert calls[36:] == [id(m) for m in again.matrix.matrices]
