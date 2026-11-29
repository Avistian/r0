"""Logical source batches remain independent of execution shards and workers."""

from dataclasses import dataclass

import numpy as np

_ENGINES = ("PCG64", "PCG64DXSM", "Philox", "SFC64", "MT19937")
_ROLES = (
    "group",
    "subgroup",
    "class-count",
    "named",
    "weight",
    "noise",
    "root-model",
    "root-selection",
    "population",
    "activation",
    "conversion",
)


@dataclass(frozen=True, slots=True)
class TabICLAddressing:
    seed: int
    logical_batch_size: int = 256
    group_size: int = 4
    subgroup_size: int | None = None
    engine: str = "PCG64"
    version: str = "tabicl-logical-addressing-r0-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "tabicl-logical-addressing-r0-v1"
            or type(self.seed) is not int
            or not 0 <= self.seed < 2**63
            or any(
                type(v) is not int or not 1 <= v <= 2**31
                for v in (self.logical_batch_size, self.group_size)
            )
            or self.subgroup_size is not None
            and (type(self.subgroup_size) is not int or not 1 <= self.subgroup_size <= 2**31)
            or self.engine not in _ENGINES
        ):
            raise ValueError("invalid TabICL logical addressing controls")

    def address(self, task_id: int, *, episode_seed: int) -> "TabICLTaskAddress":
        return TabICLTaskAddress(self, task_id, episode_seed)


@dataclass(frozen=True, slots=True)
class TabICLTaskAddress:
    policy: TabICLAddressing
    task_id: int
    episode_seed: int
    version: str = "tabicl-task-address-r0-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "tabicl-task-address-r0-v1"
            or type(self.policy) is not TabICLAddressing
            or any(
                type(v) is not int or not 0 <= v < 2**63 for v in (self.task_id, self.episode_seed)
            )
        ):
            raise ValueError("invalid TabICL logical task identity")

    @property
    def coordinates(self) -> tuple[int, int, int]:
        batch, position = divmod(self.task_id, self.policy.logical_batch_size)
        group_size = min(self.policy.group_size, self.policy.logical_batch_size)
        subgroup_size = min(self.policy.subgroup_size or group_size, group_size)
        group, within = divmod(position, group_size)
        return batch, group, within // subgroup_size

    @property
    def group_id(self) -> int:
        batch, group, _ = self.coordinates
        size = min(self.policy.group_size, self.policy.logical_batch_size)
        groups = (self.policy.logical_batch_size + size - 1) // size
        return batch * groups + group

    def rng(self, role: str) -> np.random.Generator:
        if role not in _ROLES:
            raise ValueError("unknown TabICL owned stream role")
        batch, group, subgroup = self.coordinates
        coordinates = (
            (batch, group)
            if role == "group"
            else (batch, group, subgroup)
            if role == "subgroup"
            else (self.task_id,)
        )
        # Source has no global addressing protocol. This is versioned r0
        # domain separation; fixed two-word fields prevent large integer seeds
        # from shifting boundaries in SeedSequence entropy.
        entropy = [0x54414241, _ROLES.index(role), len(coordinates)]
        for value in (self.policy.seed, self.episode_seed, *coordinates):
            entropy.extend((value & 0xFFFFFFFF, value >> 32))
        engine = getattr(np.random, self.policy.engine)
        return np.random.Generator(engine(np.random.SeedSequence(entropy)))
