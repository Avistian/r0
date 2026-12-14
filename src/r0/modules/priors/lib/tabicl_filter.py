"""Optional pinned TabICL filter; scientific benefit is NOT_MEASURED.

Source _dataset.py:1415–1469 at 9530bd65a7b806f6ad4f9f4335af745577e9d3cc.
Uses float32 targets/baseline arithmetic and float64 retained OOB predictions.
No fitting on replay. Default flags disable backend imports and all RNG use.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from r0.modules.priors.lib.activation_sampling import finite_number
from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.exact_frozen_record import exact_frozen_equal
from r0.modules.priors.lib.joint_function_admission import function_record_cost
from r0.modules.priors.lib.representatives import record_fingerprint
from r0.modules.priors.lib.tabicl_filter_backend import TabICLFilterForest
from r0.modules.priors.lib.tabicl_postprocess import Targets


@dataclass(frozen=True, slots=True)
class TabICLFilterOptions:
    remove_trivial_datasets: bool = False
    filter_unpredictable_datasets: bool = False
    trivial_dataset_threshold: float = 0.05
    limits: CausalLimits = CausalLimits()
    version: str = "tabicl-filter-options-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "tabicl-filter-options-v1"
            or type(self.remove_trivial_datasets) is not bool
            or type(self.filter_unpredictable_datasets) is not bool
            or not finite_number(self.trivial_dataset_threshold)
            or self.trivial_dataset_threshold < 0
            or type(self.limits) is not CausalLimits
        ):
            raise ValueError("invalid filter options")
        self.limits.__post_init__()

    @property
    def enabled(self) -> bool:
        return self.remove_trivial_datasets or self.filter_unpredictable_datasets


def admit_filter(
    inputs: NDArray[np.float64], targets: Targets, options: TabICLFilterOptions, is_classif: bool
) -> None:
    if type(options) is not TabICLFilterOptions:
        raise ValueError("filter requires exact options")
    options.__post_init__()
    if (
        type(is_classif) is not bool
        or type(inputs) is not np.ndarray
        or inputs.dtype != np.float64
        or inputs.ndim != 2
        or min(inputs.shape) < 1
        or type(targets) is not np.ndarray
        or targets.shape != (len(inputs),)
        or targets.dtype not in (np.dtype("float64"), np.dtype("int64"))
    ):
        raise ValueError("filter requires float64 inputs and numeric targets")
    if 128 * inputs.size > options.limits.working_bytes:
        raise ValueError("filter input working limit exceeded")
    if not np.isfinite(inputs).all() or not np.isfinite(targets).all():
        raise ValueError("filter requires finite arrays")


def filter_targets(targets: Targets, is_classif: bool, limits: CausalLimits) -> NDArray[np.float32]:
    if is_classif:
        if np.any(targets < 0) or np.any(targets >= 2**31):
            raise ValueError("filter one-hot labels exceed operational bounds")
        labels = targets.astype(np.int64)
        classes = int(labels.max()) + 1
        if classes > limits.node_channels or 8 * len(targets) * classes > limits.working_bytes:
            raise ValueError("filter one-hot working limit exceeded")
        values = np.zeros((len(labels), classes), dtype=np.float32)
        values[np.arange(len(labels)), labels] = 1.0
        return values[:, :1] if classes == 2 else values
    result = targets.astype(np.float32).reshape(-1, 1)
    if not np.isfinite(result).all():
        raise ValueError("filter float32 target overflow")
    return result


@dataclass(frozen=True, slots=True)
class TabICLFilterStatistics:
    baseline_mse: float
    forest_mse: float
    pvalue: float
    valid_rows: tuple[int, ...]
    filtered: bool
    reason: str


def filter_statistics(
    outputs: NDArray[np.float32],
    oob: NDArray[np.float32 | np.float64],
    options: TabICLFilterOptions,
    *,
    fp32: bool = False,
) -> TabICLFilterStatistics:
    """NaN-only OOB masking; fixed bootstrap seed/count and source gate ordering."""
    if (
        outputs.ndim != 2
        or oob.shape != outputs.shape
        or outputs.dtype != np.float32
        or oob.dtype != (np.float32 if fp32 else np.float64)
        or not np.isfinite(outputs).all()
        or np.isinf(oob).any()
    ):
        raise ValueError("invalid filter statistic arrays")
    options.__post_init__()
    if 16 * len(outputs) * (200 + outputs.shape[1]) > options.limits.working_bytes:
        raise ValueError("filter bootstrap working limit exceeded")
    mask = ~np.isnan(oob).any(axis=1)
    if not mask.any():
        raise ValueError("filter has no valid OOB rows; source bootstrap undefined")
    baseline = outputs.mean(axis=0, keepdims=True)
    base_errors = ((outputs[mask] - baseline) ** 2).sum(axis=1)
    model_errors = ((outputs[mask] - oob[mask]) ** 2).sum(axis=1)
    improvement = base_errors - model_errors
    indices = np.random.default_rng(0).integers(0, len(improvement), size=(200, len(improvement)))
    pvalue = float(
        np.mean(improvement[indices].mean(axis=1) <= 0.0, dtype=np.float32 if fp32 else np.float64)
    )
    base, model = float(base_errors.mean()), float(model_errors.mean())
    if not np.isfinite([base, model]).all():
        raise ValueError("filter error arithmetic overflow")
    reason = (
        "trivial"
        if options.remove_trivial_datasets
        and np.sqrt(model) <= options.trivial_dataset_threshold * np.sqrt(base)
        else "unpredictable"
        if options.filter_unpredictable_datasets and pvalue >= 0.05
        else "keep"
    )
    return TabICLFilterStatistics(
        base, model, pvalue, tuple(map(int, np.flatnonzero(mask))), reason != "keep", reason
    )


def filter_input_id(inputs: NDArray[np.float64], targets: Targets) -> str:
    return record_fingerprint((inputs.tolist(), str(targets.dtype), targets.tolist()))


@dataclass(frozen=True, slots=True)
class TabICLFilterRecord:
    options: TabICLFilterOptions
    is_classif: bool
    input_id: str
    forest: TabICLFilterForest | None
    statistics: TabICLFilterStatistics | None
    version: str = "tabicl-filter-v1"

    @property
    def filtered(self) -> bool:
        return self.statistics.filtered if self.statistics else False

    @property
    def reason(self) -> str:
        return self.statistics.reason if self.statistics else "disabled"

    def validate_replay(self, inputs: NDArray[np.float64], targets: Targets) -> None:
        admit_filter(inputs, targets, self.options, self.is_classif)
        if self.version != "tabicl-filter-v1" or self.input_id != filter_input_id(inputs, targets):
            raise ValueError("filter input identity differs")
        count, storage = function_record_cost(self, self.options.limits)
        if (
            count > self.options.limits.parameters
            or 4 * storage > self.options.limits.working_bytes
        ):
            raise ValueError("filter retained aggregate limit exceeded")
        if not self.options.enabled:
            if self.forest is not None or self.statistics is not None:
                raise ValueError("disabled filter retains unexpected fit")
            return
        if type(self.forest) is not TabICLFilterForest:
            raise ValueError("enabled filter requires frozen forest")
        outputs = filter_targets(targets, self.is_classif, self.options.limits)
        self.forest.validate(inputs, outputs)
        expected = filter_statistics(outputs, np.asarray(self.forest.oob), self.options)
        if not exact_frozen_equal(expected, self.statistics):
            raise ValueError("filter statistics differ from retained replay")


def sample_tabicl_filter(
    inputs: NDArray[np.float64], targets: Targets, options: TabICLFilterOptions, *, is_classif: bool
) -> TabICLFilterRecord:
    admit_filter(inputs, targets, options, is_classif)
    forest = statistics = None
    if options.enabled:
        outputs = filter_targets(targets, is_classif, options.limits)
        # Worst-case depth-six trees, full bootstrap rows and bootstrap diagnostic array.
        parameters = 25 * (127 * (5 + outputs.shape[1]) + len(inputs))
        working = 128 * parameters + 16 * len(inputs) * (200 + inputs.shape[1] + outputs.shape[1])
        if parameters > options.limits.parameters or working > options.limits.working_bytes:
            raise ValueError("filter pre-fit resource limit exceeded")
        if not np.isfinite(inputs.astype(np.float32)).all():
            raise ValueError("filter float32 input overflow")
        from r0.modules.priors.lib.tabicl_filter_backend import fit_filter_forest

        forest = fit_filter_forest(inputs, outputs)
        statistics = filter_statistics(outputs, np.asarray(forest.oob), options)
    result = TabICLFilterRecord(
        options, is_classif, filter_input_id(inputs, targets), forest, statistics
    )
    result.validate_replay(inputs, targets)
    return result
