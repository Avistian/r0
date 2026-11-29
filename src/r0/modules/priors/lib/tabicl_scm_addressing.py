"""Tree-only domain separation; published MLP and group addressing stay unchanged."""

import numpy as np

from r0.modules.priors.lib.tabicl_addressing import TabICLTaskAddress
from r0.modules.priors.lib.tabicl_subgroup_tree import TREE_STREAMS


def tabicl_tree_rng(address: TabICLTaskAddress, role: str) -> np.random.Generator:
    if type(address) is not TabICLTaskAddress or role not in TREE_STREAMS:
        raise ValueError("tree stream requires a known role and logical address")
    # All fields occupy two uint32 words. Namespace is distinct from existing MLP.
    entropy = [0x53434D54, 1, TREE_STREAMS.index(role)]
    for value in (address.policy.seed, address.episode_seed, address.task_id):
        entropy.extend((value & 0xFFFFFFFF, value >> 32))
    return np.random.Generator(
        getattr(np.random, address.policy.engine)(np.random.SeedSequence(entropy))
    )
