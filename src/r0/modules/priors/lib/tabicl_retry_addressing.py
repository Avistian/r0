"""Retry-only mechanism addresses; shared source controls keep their original address."""

from dataclasses import replace

import numpy as np

from r0.modules.priors.lib.tabicl_addressing import TabICLTaskAddress


def retry_entropy(address: TabICLTaskAddress, attempt: int, domain: int) -> list[int]:
    if type(address) is not TabICLTaskAddress or type(attempt) is not int or not 0 <= attempt < 100:
        raise ValueError("retry address requires a source identity and attempt in 0..99")
    address.policy.__post_init__()
    address.__post_init__()
    entropy = [domain, 1]
    for value in (address.policy.seed, address.episode_seed, address.task_id, attempt):
        entropy.extend((value & 0xFFFFFFFF, value >> 32))
    return entropy


def retry_mechanism_address(address: TabICLTaskAddress, attempt: int) -> TabICLTaskAddress:
    entropy = retry_entropy(address, attempt, 0x54524154)
    if attempt == 0:
        return address
    words = np.random.SeedSequence(entropy).generate_state(2, dtype=np.uint32)
    construction_seed = (int(words[0]) | int(words[1]) << 32) & (2**63 - 1)
    # Distinct episode identities also change keyed per-row innovations. No group,
    # shape or class controls are ever drawn from this mechanism-only address.
    return replace(
        address,
        policy=replace(address.policy, seed=construction_seed),
        episode_seed=(address.episode_seed + attempt) % 2**63,
    )


def retry_postprocess_rng(address: TabICLTaskAddress, attempt: int) -> np.random.Generator:
    entropy = retry_entropy(address, attempt, 0x54525050)
    return np.random.Generator(
        getattr(np.random, address.policy.engine)(np.random.SeedSequence(entropy))
    )
