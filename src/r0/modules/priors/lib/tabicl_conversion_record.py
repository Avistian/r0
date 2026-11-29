"""Retained raw conversion draws, bound to the complete pre-conversion table."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from r0.modules.priors.lib.exact_frozen_record import exact_frozen_equal
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot, snapshot_generator
from r0.modules.priors.lib.joint_function_admission import function_record_cost
from r0.modules.priors.lib.raw_draw_capture import RawDrawLedger
from r0.modules.priors.lib.raw_draw_records import RawDrawRecord
from r0.modules.priors.lib.representatives import record_fingerprint
from r0.modules.priors.lib.tabicl_conversion_options import TabICLConversionOptions
from r0.modules.priors.lib.tabicl_conversion_sampling import (
    admit_conversion_inputs,
    realize_tabicl_conversion,
)
from r0.modules.priors.lib.weight_geometry import Matrix


def _input_id(inputs: NDArray[np.float64], scores: NDArray[np.float64]) -> str:
    return record_fingerprint((inputs.tolist(), scores.tolist()))


def _frozen(features: NDArray[np.float64], targets: NDArray[np.float64] | NDArray[np.int64]):
    return tuple(tuple(map(float, row)) for row in features), tuple(targets.tolist())


@dataclass(frozen=True, slots=True)
class SampledTabICLConversion:
    options: TabICLConversionOptions
    input_id: str
    features: Matrix
    targets: tuple[float | int, ...]
    initial: GeneratorSnapshot
    final: GeneratorSnapshot
    raw: tuple[RawDrawRecord, ...]
    version: str = "sampled-tabicl-conversion-v1"

    def validate_replay(self, inputs: NDArray[np.float64], scores: NDArray[np.float64]) -> None:
        admit_conversion_inputs(inputs, scores, self.options)
        if (
            self.version != "sampled-tabicl-conversion-v1"
            or type(self.options) is not TabICLConversionOptions
            or self.input_id != _input_id(inputs, scores)
        ):
            raise ValueError("TabICL conversion input identity differs")
        count, storage = function_record_cost(self, self.options.limits)
        if (
            count > self.options.limits.parameters
            or 4 * storage > self.options.limits.working_bytes
        ):
            raise ValueError("TabICL conversion retained record exceeds aggregate limits")
        rng = self.initial.restore(byte_limit=self.options.raw_limits.state_bytes)
        capture = RawDrawLedger(limits=self.options.raw_limits)
        with capture.transactions({"conversion": rng}) as (streams, ledger):
            expected = realize_tabicl_conversion(
                inputs, scores, self.options, streams["conversion"], ledger
            )
            final = snapshot_generator(
                streams["conversion"], byte_limit=self.options.raw_limits.state_bytes
            )
        if (
            not exact_frozen_equal(_frozen(*expected), (self.features, self.targets))
            or not exact_frozen_equal(capture.freeze(), self.raw)
            or not exact_frozen_equal(final, self.final)
        ):
            raise ValueError("TabICL conversion differs from complete table replay")


def sample_tabicl_conversion(
    inputs: NDArray[np.float64],
    scores: NDArray[np.float64],
    options: TabICLConversionOptions,
    *,
    rng: np.random.Generator,
) -> SampledTabICLConversion:
    if type(options) is not TabICLConversionOptions:
        raise ValueError("TabICL conversion requires its frozen options")
    admit_conversion_inputs(inputs, scores, options)
    capture = RawDrawLedger(limits=options.raw_limits)
    with capture.transactions({"conversion": rng}) as (streams, ledger):
        active = streams["conversion"]
        initial = snapshot_generator(active, byte_limit=options.raw_limits.state_bytes)
        values = realize_tabicl_conversion(inputs, scores, options, active, ledger)
        result = SampledTabICLConversion(
            options,
            _input_id(inputs, scores),
            *_frozen(*values),
            initial,
            snapshot_generator(active, byte_limit=options.raw_limits.state_bytes),
            ledger.freeze(),
        )
        result.validate_replay(inputs, scores)
        return result
