"""Finite-array adaptation of pinned TabICL constant removal and split repair.

Source: soda-inria/tabicl 9530bd65a7b806f6ad4f9f4335af745577e9d3cc,
``src/tabicl/prior/_dataset.py`` lines 282–383. NumPy permutations replace
Torch RNG draws; ten independent permutations always address ORIGINAL rows.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.exact_frozen_record import exact_frozen_equal
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot, snapshot_generator
from r0.modules.priors.lib.joint_function_admission import function_record_cost
from r0.modules.priors.lib.raw_draw_capture import RawDrawLedger
from r0.modules.priors.lib.raw_draw_records import RawDrawLimits, RawDrawRecord
from r0.modules.priors.lib.representatives import record_fingerprint

type Targets = NDArray[np.float64] | NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class TabICLPostprocessOptions:
    active_features: int
    context_rows: int
    regression: bool
    limits: CausalLimits = CausalLimits()
    raw_limits: RawDrawLimits = RawDrawLimits()
    version: str = "tabicl-postprocess-options-v1"

    def __post_init__(self) -> None:
        if (
            self.version
            not in ("tabicl-postprocess-options-v1", "tabicl-postprocess-options-context-v2")
            or any(
                type(v) is not int or not 0 <= v < 2**63
                for v in (self.active_features, self.context_rows)
            )
            or type(self.regression) is not bool
            or type(self.limits) is not CausalLimits
            or type(self.raw_limits) is not RawDrawLimits
        ):
            raise ValueError("invalid postprocess options")
        self.limits.__post_init__()
        self.raw_limits.__post_init__()


def _admit(inputs: NDArray[np.float64], targets: Targets, options: TabICLPostprocessOptions):
    if type(options) is not TabICLPostprocessOptions:
        raise ValueError("postprocess requires exact options")
    options.__post_init__()
    if (
        type(inputs) is not np.ndarray
        or inputs.dtype != np.float64
        or inputs.ndim != 2
        or min(inputs.shape) < 1
        or type(targets) is not np.ndarray
        or targets.dtype not in (np.dtype("float64"), np.dtype("int64"))
        or targets.shape != (inputs.shape[0],)
        or options.active_features > inputs.shape[1]
    ):
        raise ValueError("postprocess requires float64 matrix and numeric target vector")
    rows, width = inputs.shape
    if 128 * rows * (width + 1) > options.limits.working_bytes:
        raise ValueError("postprocess input working limit exceeded")
    if not np.isfinite(inputs).all() or not np.isfinite(targets).all():
        raise ValueError("postprocess requires finite inputs")
    return rows, width


def _identity(inputs: NDArray[np.float64], targets: Targets) -> str:
    return record_fingerprint((inputs.tolist(), str(targets.dtype), targets.tolist()))


def valid_class_split(targets: Targets, context_rows: int) -> bool:
    """Equal occupied classes, not a prescribed requested-class count."""
    if not 0 < context_rows < len(targets):
        return False
    context, query = np.unique(targets[:context_rows]), np.unique(targets[context_rows:])
    return len(context) >= 2 and np.array_equal(context, query)


def _realize(
    inputs: NDArray[np.float64],
    targets: Targets,
    options: TabICLPostprocessOptions,
    rng: np.random.Generator,
    ledger: RawDrawLedger,
):
    rows, _ = _admit(inputs, targets, options)
    context_only = options.version == "tabicl-postprocess-options-context-v2"
    if context_only and not 0 < options.context_rows < rows:
        raise ValueError("context-only postprocess requires a nonempty context/query split")
    inspected = inputs[: options.context_rows] if context_only else inputs
    columns = tuple(
        i for i in range(options.active_features) if np.unique(inspected[:, i]).size > 1
    )
    identity = tuple(range(rows))
    attempts: list[tuple[int, ...]] = []
    if not columns:
        return columns, tuple(attempts), identity, False, "no-features"
    if context_only:
        valid = options.regression or np.unique(targets[: options.context_rows]).size >= 2
        return (
            columns,
            tuple(attempts),
            identity,
            valid,
            ("valid" if valid else "collapsed-context-classes"),
        )
    if options.regression or valid_class_split(targets, options.context_rows):
        return columns, tuple(attempts), identity, True, "valid"
    for attempt in range(10):
        order = ledger.draw(
            rng,
            owner=("tabicl-postprocess",),
            role=f"split-{attempt}",
            distribution="permutation",
            shape=(rows,),
            parameters=(("count", rows),),
        ).astype(np.int64)
        frozen = tuple(map(int, order))
        attempts.append(frozen)
        if valid_class_split(targets[order], options.context_rows):
            return columns, tuple(attempts), frozen, True, "valid"
    return columns, tuple(attempts), identity, False, "class-split"


@dataclass(frozen=True, slots=True)
class TabICLPostprocessRecord:
    options: TabICLPostprocessOptions
    input_id: str
    selected_columns: tuple[int, ...]
    attempted_permutations: tuple[tuple[int, ...], ...]
    row_permutation: tuple[int, ...]
    active_features: int
    valid: bool
    reason: str
    initial: GeneratorSnapshot
    final: GeneratorSnapshot
    raw: tuple[RawDrawRecord, ...]
    version: str = "tabicl-postprocess-v1"

    def validate_replay(self, inputs: NDArray[np.float64], targets: Targets) -> None:
        _admit(inputs, targets, self.options)
        if self.version != "tabicl-postprocess-v1" or self.input_id != _identity(inputs, targets):
            raise ValueError("postprocess input identity differs")
        count, storage = function_record_cost(self, self.options.limits)
        if (
            count > self.options.limits.parameters
            or 4 * storage > self.options.limits.working_bytes
        ):
            raise ValueError("postprocess retained record exceeds limits")
        rng = self.initial.restore(byte_limit=self.options.raw_limits.state_bytes)
        capture = RawDrawLedger(limits=self.options.raw_limits)
        with capture.transactions({"postprocess": rng}) as (streams, ledger):
            expected = _realize(inputs, targets, self.options, streams["postprocess"], ledger)
            final = snapshot_generator(
                streams["postprocess"], byte_limit=self.options.raw_limits.state_bytes
            )
        actual = (
            self.selected_columns,
            self.attempted_permutations,
            self.row_permutation,
            self.valid,
            self.reason,
        )
        if not exact_frozen_equal(
            (expected, len(expected[0]), final, capture.freeze()),
            (actual, self.active_features, self.final, self.raw),
        ):
            raise ValueError("postprocess differs from complete replay")

    def apply(
        self, inputs: NDArray[np.float64], targets: Targets
    ) -> tuple[NDArray[np.float64], Targets]:
        self.validate_replay(inputs, targets)
        result = np.zeros_like(inputs)
        order = np.asarray(self.row_permutation, dtype=np.int64)
        result[:, : self.active_features] = inputs[order][:, self.selected_columns]
        return result, targets[order].copy()


def sample_tabicl_postprocess(
    inputs: NDArray[np.float64],
    targets: Targets,
    options: TabICLPostprocessOptions,
    *,
    rng: np.random.Generator,
) -> TabICLPostprocessRecord:
    _admit(inputs, targets, options)
    capture = RawDrawLedger(limits=options.raw_limits)
    with capture.transactions({"postprocess": rng}) as (streams, ledger):
        active = streams["postprocess"]
        initial = snapshot_generator(active, byte_limit=options.raw_limits.state_bytes)
        columns, attempts, order, valid, reason = _realize(inputs, targets, options, active, ledger)
        result = TabICLPostprocessRecord(
            options,
            _identity(inputs, targets),
            columns,
            attempts,
            order,
            len(columns),
            valid,
            reason,
            initial,
            snapshot_generator(active, byte_limit=options.raw_limits.state_bytes),
            ledger.freeze(),
        )
        result.validate_replay(inputs, targets)
        return result
