"""Retries must change row innovations without depending on execution order."""

from typing import Any

import numpy as np
import pytest

from r0.modules.priors.lib.tabicl_addressing import TabICLAddressing
from r0.modules.priors.lib.tabicl_retry_addressing import (
    retry_mechanism_address,
    retry_postprocess_rng,
)


@pytest.mark.parametrize("engine", ["PCG64", "PCG64DXSM", "Philox", "SFC64", "MT19937"])
def test_retry_identities_survive_resume_and_reordering(engine: str):
    original = TabICLAddressing(2**40 + 7, 7, 3, 2, engine).address(
        2**35 + 6, episode_seed=2**63 - 2
    )
    assert retry_mechanism_address(original, 0) is original
    addresses = [retry_mechanism_address(original, i) for i in range(100)]
    assert len({item.episode_seed for item in addresses}) == 100
    assert all(item.coordinates == original.coordinates for item in addresses)
    assert all(item.task_id == original.task_id for item in addresses)
    samples = [item.rng("weight").bit_generator.random_raw(8) for item in addresses]
    assert len({sample.tobytes() for sample in samples}) == 100
    for i in (99, 1, 50, 0, 2):
        resumed = retry_mechanism_address(original, i)
        np.testing.assert_array_equal(resumed.rng("weight").bit_generator.random_raw(8), samples[i])
        repaired = retry_postprocess_rng(original, i).bit_generator.random_raw(8)
        np.testing.assert_array_equal(
            repaired, retry_postprocess_rng(original, i).bit_generator.random_raw(8)
        )
        assert not np.array_equal(repaired, samples[i])


@pytest.mark.parametrize("attempt", [-1, 100, True, 1.0, None])
def test_invalid_attempt_is_rejected(attempt: Any):
    address = TabICLAddressing(0).address(0, episode_seed=0)
    with pytest.raises(ValueError, match="attempt"):
        retry_mechanism_address(address, attempt)
    with pytest.raises(ValueError, match="attempt"):
        retry_postprocess_rng(address, attempt)
