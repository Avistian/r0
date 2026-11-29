"""Retain the table-owned class draw separately from mechanism/conversion streams."""

from dataclasses import dataclass
from typing import Any

import numpy as np

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.exact_frozen_record import exact_frozen_equal
from r0.modules.priors.lib.fitted_tree_decoding import fitted_object
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot, snapshot_generator
from r0.modules.priors.lib.raw_draw_capture import RawDrawLedger
from r0.modules.priors.lib.raw_draw_records import RawDrawLimits, RawDrawRecord
from r0.modules.priors.lib.sampled_graph_decoding import construction_matches
from r0.modules.priors.lib.tabicl_conversion_sampling import sample_tabicl_class_count

_RAW = RawDrawLimits()


def _maximum(maximum: int) -> None:
    if type(maximum) is not int or maximum != 0 and not 2 <= maximum <= 1024:
        raise ValueError("class maximum must be zero for regression or between 2 and 1024")


@dataclass(frozen=True, slots=True)
class TabICLClassCount:
    maximum: int
    classes: int
    initial: GeneratorSnapshot
    final: GeneratorSnapshot
    raw: tuple[RawDrawRecord, ...]
    raw_limits: RawDrawLimits = _RAW
    version: str = "tabicl-table-class-count-v1"

    def __post_init__(self) -> None:
        self.validate_replay()

    def validate_replay(self) -> None:
        _maximum(self.maximum)
        if (
            self.version != "tabicl-table-class-count-v1"
            or type(self.classes) is not int
            or type(self.raw_limits) is not RawDrawLimits
            or type(self.raw) is not tuple
            or len(self.raw) > 2
            or any(type(v) is not RawDrawRecord or len(v.values) != 1 for v in self.raw)
        ):
            raise ValueError("invalid retained table class count")
        rng = self.initial.restore(byte_limit=self.raw_limits.state_bytes)
        ledger = RawDrawLedger(limits=self.raw_limits)
        with ledger.transactions({"classes": rng}) as (streams, capture):
            expected = (
                sample_tabicl_class_count(self.maximum, streams["classes"], capture)
                if self.maximum
                else 0
            )
            final = snapshot_generator(streams["classes"], byte_limit=self.raw_limits.state_bytes)
        if expected != self.classes or not exact_frozen_equal(
            (ledger.freeze(), final), (self.raw, self.final)
        ):
            raise ValueError("table class count differs from source-law replay")


def sample_tabicl_class_count_record(
    maximum: int, *, rng: np.random.Generator, raw_limits: RawDrawLimits = _RAW
) -> TabICLClassCount:
    _maximum(maximum)
    ledger = RawDrawLedger(limits=raw_limits)
    with ledger.transactions({"classes": rng}) as (streams, capture):
        active = streams["classes"]
        initial = snapshot_generator(active, byte_limit=raw_limits.state_bytes)
        classes = sample_tabicl_class_count(maximum, active, capture) if maximum else 0
        return TabICLClassCount(
            maximum,
            classes,
            initial,
            snapshot_generator(active, byte_limit=raw_limits.state_bytes),
            capture.freeze(),
            raw_limits,
        )


def tabicl_class_count_from_dict(data: dict[str, Any], *, limits: CausalLimits) -> TabICLClassCount:
    admit_function_metadata(data, limits)
    fields = fitted_object(data, TabICLClassCount)
    raw = RawDrawLimits(**fitted_object(fields["raw_limits"], RawDrawLimits))
    initial = GeneratorSnapshot(**fitted_object(fields["initial"], GeneratorSnapshot))
    result = sample_tabicl_class_count_record(
        fields["maximum"], rng=initial.restore(byte_limit=raw.state_bytes), raw_limits=raw
    )
    if not construction_matches(result, data):
        raise ValueError("table class count archive differs from replay")
    return result
