"""Independent conditional equations for the explicitly authored observation profiles."""

import json
import math
from typing import Any

import numpy as np
import torch

from r0.modules import priors as p


def compare(profile: str, clean: p.TrainingTask, observed: p.TrainingTask) -> dict[str, Any]:
    expected = clean.inputs.detach().numpy().copy()
    probability_ok = mask_ok = True
    if profile in ("affine", "ordered-support"):
        expected[:, 0] = np.asarray([-2 * float(v) + 3 for v in expected[:, 0]])
        if profile == "ordered-support":
            support = [float(expected[int(i), 0]) for i in clean.context_indices]
            mean = math.fsum(support) / len(support)
            scale = max(math.sqrt(math.fsum((x - mean) ** 2 for x in support) / len(support)), 1e-8)
            expected[:, 0] = np.asarray([(float(v) - mean) / scale for v in expected[:, 0]])
    elif profile == "mcar":
        assert observed.observation_truth is not None
        record = json.loads(observed.observation_truth.record_json)
        state = record["initial"]
        if state["engine"] != "PCG64":
            raise ValueError("conditional MCAR oracle requires its declared PCG64 engine")
        bit_generator = np.random.PCG64()
        bit_generator.state = json.loads(state["payload"])
        draws = np.random.Generator(bit_generator).random((len(expected), 1))
        mask = np.zeros(expected.shape, dtype=np.bool_)
        mask[:, 0] = draws[:, 0] < 0.25
        probabilities = np.zeros(expected.shape)
        probabilities[:, 0] = 0.25
        probability_ok = np.array_equal(
            probabilities, observed.observation_truth.probabilities.numpy()
        )
        mask_ok = observed.missing_mask is not None and np.array_equal(
            mask, observed.missing_mask.numpy()
        )
        expected[mask] = np.nan
    else:
        raise ValueError("oracle does not cover this observation profile")
    actual = observed.inputs.detach().numpy()
    finite = np.isfinite(expected)
    max_error = float(np.max(np.abs(actual[finite] - expected[finite])))
    numeric_ok = bool(np.allclose(actual, expected, rtol=1e-10, atol=1e-10, equal_nan=True))
    unchanged = torch.equal(clean.targets, observed.targets) and torch.equal(
        clean.scores, observed.scores
    )
    return {
        "passed": numeric_ok and probability_ok and mask_ok and unchanged,
        "max_input_error": max_error,
        "mask_probability_law": probability_ok,
        "conditional_mask_draws": mask_ok,
        "targets_scores_unchanged": unchanged,
        "scope": "authored observation equations conditional on source arrays and saved RNG state",
    }
