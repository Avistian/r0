"""Replayable group/subgroup custody for TabICL's hierarchical controls."""

from dataclasses import dataclass

import numpy as np

from r0.modules.priors.lib.exact_frozen_record import exact_frozen_equal
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot, snapshot_generator
from r0.modules.priors.lib.network_scalar_priors import NetworkScalarLaw, NetworkScalarValue
from r0.modules.priors.lib.raw_draw_capture import RawDrawLedger
from r0.modules.priors.lib.raw_draw_records import RawDrawLimits, RawDrawRecord
from r0.modules.priors.lib.tabicl_activation_choice import TabICLActivationChoice
from r0.modules.priors.lib.tabicl_group_sampling import CHOICES, group_values, subgroup_values
from r0.modules.priors.lib.tabicl_population_network import TabICLActivationOptions

_OPTIONS = TabICLActivationOptions()
_RAW = RawDrawLimits()


def _identity(value: int) -> None:
    if type(value) is not int or not 0 <= value < 2**63:
        raise ValueError("TabICL group identity must be a nonnegative bounded integer")


def _raw(raw: tuple[RawDrawRecord, ...]) -> None:
    if (
        type(raw) is not tuple
        or len(raw) > 64
        or any(type(v) is not RawDrawRecord for v in raw)
        or sum(len(v.values) for v in raw) > 256
    ):
        raise ValueError("TabICL group raw controls exceed bounded geometry")


@dataclass(frozen=True, slots=True)
class TabICLGroupPrior:
    group_id: int
    options: TabICLActivationOptions
    is_causal: bool
    switches: tuple[tuple[str, tuple[float, ...], int], ...]
    activation_choice: TabICLActivationChoice
    scalar_laws: tuple[tuple[str, NetworkScalarLaw], ...]
    dropout_shapes: tuple[float, ...]
    initial: GeneratorSnapshot
    final: GeneratorSnapshot
    raw: tuple[RawDrawRecord, ...]
    raw_limits: RawDrawLimits = _RAW
    version: str = "tabicl-9530bd6-group-prior-v1"

    def __post_init__(self) -> None:
        _identity(self.group_id)
        if (
            self.version != "tabicl-9530bd6-group-prior-v1"
            or type(self.options) is not TabICLActivationOptions
            or type(self.is_causal) is not bool
            or type(self.raw_limits) is not RawDrawLimits
        ):
            raise ValueError("invalid TabICL group controls")
        self.validate_replay()

    def validate_replay(self) -> None:
        _raw(self.raw)
        if type(self.initial) is not GeneratorSnapshot or type(self.final) is not GeneratorSnapshot:
            raise ValueError("TabICL group requires exact stream snapshots")
        rng = self.initial.restore(byte_limit=self.raw_limits.state_bytes)
        ledger = RawDrawLedger(limits=self.raw_limits)
        with ledger.transactions({"group": rng}) as (streams, capture):
            actual = group_values(self.options, streams["group"], capture)
            final = snapshot_generator(streams["group"], byte_limit=self.raw_limits.state_bytes)
        if (
            not exact_frozen_equal(
                actual,
                (self.switches, self.activation_choice, self.scalar_laws, self.dropout_shapes),
            )
            or not exact_frozen_equal(ledger.freeze(), self.raw)
            or not exact_frozen_equal(final, self.final)
        ):
            raise ValueError("TabICL group differs from exact hyperparameter replay")

    def switch(self, name: str) -> str | bool:
        choices = dict(CHOICES)
        slot = next((slot for role, _, slot in self.switches if role == name), None)
        if slot is None or name not in choices:
            raise ValueError("unknown TabICL group switch")
        return choices[name][slot]


@dataclass(frozen=True, slots=True)
class TabICLSubgroup:
    group: TabICLGroupPrior
    subgroup_id: int
    values: tuple[NetworkScalarValue, ...]
    dropout: float
    mechanism: str
    initial: GeneratorSnapshot
    final: GeneratorSnapshot
    raw: tuple[RawDrawRecord, ...]
    version: str = "tabicl-9530bd6-subgroup-v1"

    def __post_init__(self) -> None:
        _identity(self.subgroup_id)
        if type(self.group) is not TabICLGroupPrior or self.version != "tabicl-9530bd6-subgroup-v1":
            raise ValueError("invalid TabICL subgroup controls")
        self.validate_replay()

    def validate_replay(self) -> None:
        self.group.validate_replay()
        _raw(self.raw)
        if type(self.initial) is not GeneratorSnapshot or type(self.final) is not GeneratorSnapshot:
            raise ValueError("TabICL subgroup requires exact stream snapshots")
        rng = self.initial.restore(byte_limit=self.group.raw_limits.state_bytes)
        ledger = RawDrawLedger(limits=self.group.raw_limits)
        with ledger.transactions({"subgroup": rng}) as (streams, capture):
            actual = subgroup_values(self.group, streams["subgroup"], capture)
            final = snapshot_generator(
                streams["subgroup"], byte_limit=self.group.raw_limits.state_bytes
            )
        if (
            not exact_frozen_equal(actual, (self.values, self.dropout, self.mechanism))
            or not exact_frozen_equal(ledger.freeze(), self.raw)
            or not exact_frozen_equal(final, self.final)
        ):
            raise ValueError("TabICL subgroup differs from shared-law replay")

    def value(self, name: str) -> float:
        for value in self.values:
            if value.role == name:
                return value.value
        raise ValueError("unknown TabICL subgroup scalar")


def sample_tabicl_group_prior(
    group_id: int,
    *,
    rng: np.random.Generator,
    options: TabICLActivationOptions = _OPTIONS,
    is_causal: bool = False,
    raw_limits: RawDrawLimits = _RAW,
) -> TabICLGroupPrior:
    _identity(group_id)
    if type(options) is not TabICLActivationOptions or type(is_causal) is not bool:
        raise ValueError("invalid TabICL group sampling controls")
    ledger = RawDrawLedger(limits=raw_limits)
    with ledger.transactions({"group": rng}) as (streams, capture):
        active = streams["group"]
        initial = snapshot_generator(active, byte_limit=raw_limits.state_bytes)
        switches, activation, laws, shapes = group_values(options, active, capture)
        return TabICLGroupPrior(
            group_id,
            options,
            is_causal,
            switches,
            activation,
            laws,
            shapes,
            initial,
            snapshot_generator(active, byte_limit=raw_limits.state_bytes),
            capture.freeze(),
            raw_limits,
        )


def sample_tabicl_subgroup(
    group: TabICLGroupPrior, subgroup_id: int, *, rng: np.random.Generator
) -> TabICLSubgroup:
    _identity(subgroup_id)
    if type(group) is not TabICLGroupPrior:
        raise ValueError("TabICL subgroup requires its retained group hyperlaws")
    group.validate_replay()
    ledger = RawDrawLedger(limits=group.raw_limits)
    with ledger.transactions({"subgroup": rng}) as (streams, capture):
        active = streams["subgroup"]
        initial = snapshot_generator(active, byte_limit=group.raw_limits.state_bytes)
        values, dropout, mechanism = subgroup_values(group, active, capture)
        return TabICLSubgroup(
            group,
            subgroup_id,
            values,
            dropout,
            mechanism,
            initial,
            snapshot_generator(active, byte_limit=group.raw_limits.state_bytes),
            capture.freeze(),
        )
