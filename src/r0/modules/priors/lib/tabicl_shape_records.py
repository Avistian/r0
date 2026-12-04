"""Replayable scalar shape outcomes, including source rounding-invalid outcomes."""

from dataclasses import dataclass

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.exact_frozen_record import exact_frozen_equal
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot, snapshot_generator
from r0.modules.priors.lib.joint_function_admission import function_record_cost
from r0.modules.priors.lib.linear import LinearRecipe
from r0.modules.priors.lib.raw_draw_capture import RawDrawLedger
from r0.modules.priors.lib.raw_draw_records import RawDrawRecord
from r0.modules.priors.lib.tabicl_addressing import TabICLTaskAddress
from r0.modules.priors.lib.tabicl_shape_options import TabICLShapeOptions


@dataclass(frozen=True, slots=True)
class TabICLSequenceShape:
    unrounded_rows: int
    unrounded_context_rows: int
    rows: int
    context_rows: int
    max_features: int
    initial: GeneratorSnapshot
    final: GeneratorSnapshot
    raw: tuple[RawDrawRecord, ...]
    version: str = "tabicl-9530bd6-sequence-shape-v1"


@dataclass(frozen=True, slots=True)
class TabICLFeatureShape:
    features: int
    initial: GeneratorSnapshot
    final: GeneratorSnapshot
    raw: tuple[RawDrawRecord, ...]
    version: str = "tabicl-9530bd6-feature-shape-v1"


@dataclass(frozen=True, slots=True)
class TabICLShapeRecord:
    options: TabICLShapeOptions
    address: TabICLTaskAddress
    sequence: TabICLSequenceShape
    subgroup: TabICLFeatureShape
    version: str = "tabicl-addressed-shape-r0-v1"

    @property
    def rows(self):
        return self.sequence.rows

    @property
    def context_rows(self):
        return self.sequence.context_rows

    @property
    def features(self):
        return self.subgroup.features

    @property
    def max_features(self):
        return self.sequence.max_features

    def __post_init__(self) -> None:
        self.validate_replay()

    def validate_replay(self) -> None:
        from r0.modules.priors.lib.tabicl_shape_sampling import (
            feature_value,
            sequence_values,
            tabicl_shape_rng,
        )

        if (
            self.version != "tabicl-addressed-shape-r0-v1"
            or type(self.options) is not TabICLShapeOptions
            or type(self.address) is not TabICLTaskAddress
            or type(self.sequence) is not TabICLSequenceShape
            or type(self.subgroup) is not TabICLFeatureShape
            or self.sequence.version != "tabicl-9530bd6-sequence-shape-v1"
            or self.subgroup.version != "tabicl-9530bd6-feature-shape-v1"
        ):
            raise ValueError("invalid addressed shape record")
        function_record_cost(self, CausalLimits())
        self.options.__post_init__()
        self.address.policy.__post_init__()
        self.address.__post_init__()
        for role, record in (("sequence", self.sequence), ("features", self.subgroup)):
            rng = tabicl_shape_rng(self.options, self.address, role)
            initial = snapshot_generator(rng, byte_limit=self.options.raw_limits.state_bytes)
            ledger = RawDrawLedger(limits=self.options.raw_limits)
            with ledger.transactions({role: rng}) as (streams, capture):
                if role == "sequence":
                    actual = sequence_values(self.options, streams[role], capture)
                    expected = (
                        self.sequence.unrounded_rows,
                        self.sequence.unrounded_context_rows,
                        self.rows,
                        self.context_rows,
                        self.max_features,
                    )
                else:
                    actual = (
                        feature_value(self.options, self.max_features, streams[role], capture),
                    )
                    expected = (self.features,)
                final = snapshot_generator(
                    streams[role], byte_limit=self.options.raw_limits.state_bytes
                )
            if not exact_frozen_equal(
                (actual, initial, final, ledger.freeze()),
                (expected, record.initial, record.final, record.raw),
            ):
                raise ValueError("shape values or stream custody differ from source replay")

    def carrier_task(self, *, split: int = 0) -> LinearRecipe:
        """Explicit carrier admission; never repair, clip, or redraw source outcomes."""
        self.validate_replay()
        if not 1 <= self.features <= self.max_features <= 256:
            raise ValueError("sampled shape exceeds task carrier feature bounds")
        return LinearRecipe(
            rows=self.rows,
            context_rows=self.context_rows,
            features=self.features,
            signal_features=self.features,
            active_features=self.features,
            split=split,
            version=(
                "tabicl-large-row-carrier-v1"
                if self.options.version == "tabicl-9530bd6-shape-large-rows-v1"
                else "linear-v1"
            ),
        )
