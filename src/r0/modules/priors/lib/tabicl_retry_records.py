"""Retain whole-table attempts and validate shared controls without refitting."""

from dataclasses import dataclass, replace

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.exact_frozen_record import exact_frozen_equal
from r0.modules.priors.lib.generator_snapshot import snapshot_generator
from r0.modules.priors.lib.joint_function_admission import function_record_cost
from r0.modules.priors.lib.tabicl_addressed_source_output import generate_source_inner
from r0.modules.priors.lib.tabicl_causal_mlp import TabICLCausalMLP
from r0.modules.priors.lib.tabicl_class_count import (
    TabICLClassCount,
    sample_tabicl_class_count_record,
)
from r0.modules.priors.lib.tabicl_conversion_options import TabICLConversionOptions
from r0.modules.priors.lib.tabicl_converted_mlp import TabICLConvertedMLP
from r0.modules.priors.lib.tabicl_filter import TabICLFilterRecord
from r0.modules.priors.lib.tabicl_postprocess import (
    TabICLPostprocessOptions,
    TabICLPostprocessRecord,
)
from r0.modules.priors.lib.tabicl_retry_addressing import (
    retry_mechanism_address,
    retry_postprocess_rng,
)
from r0.modules.priors.lib.tabicl_retry_request import TabICLRetryRequest
from r0.modules.priors.lib.tabicl_shape_records import TabICLShapeRecord
from r0.modules.priors.lib.tabicl_shape_sampling import sample_tabicl_shape
from r0.modules.priors.lib.tabicl_source_binding import SourceInner, inner_binding, source_subgroup
from r0.modules.priors.lib.tabicl_subgroup_tree import TabICLSubgroupTree
from r0.modules.priors.lib.training_task import TrainingTask


def retry_stage_limits(retained: tuple[object, ...], limits: CausalLimits) -> CausalLimits:
    """Reserve retained evidence before any next model, array or backend work.

    Halve the remaining stage budget to cover simultaneous construction/replay;
    fourfold storage accounting follows the existing source envelope admission.
    The fixed reserve covers outer record field names and container overhead.
    This is a conservative admission estimate, not a measured RSS guarantee.
    """
    count, storage = function_record_cost(retained, limits)
    parameters = (limits.parameters - count - 64) // 2
    working = (limits.working_bytes // 4 - storage - 4096) // 2
    if min(parameters, working) <= 0:
        raise ValueError("retry retained evidence exhausts resource budget")
    return replace(limits, parameters=parameters, working_bytes=working)


@dataclass(frozen=True, slots=True)
class TabICLRetryAttempt:
    inner: SourceInner
    postprocess: TabICLPostprocessRecord
    filter_record: TabICLFilterRecord | None

    @property
    def accepted(self) -> bool:
        return self.postprocess.valid and (
            self.filter_record is None or not self.filter_record.filtered
        )


@dataclass(frozen=True, slots=True)
class TabICLRetriedSource:
    request: TabICLRetryRequest
    task_id: int
    episode_seed: int
    shape: TabICLShapeRecord
    class_count: TabICLClassCount
    attempts: tuple[TabICLRetryAttempt, ...]
    version: str = "tabicl-retried-source-r0-v1"

    @property
    def address(self):
        return self.request.source.addressing.address(self.task_id, episode_seed=self.episode_seed)

    @property
    def accepted(self) -> bool:
        return self.attempts[-1].accepted

    @property
    def exhausted(self) -> bool:
        return not self.accepted

    @property
    def task(self):
        # Raw carrier geometry; postprocessed active width is recorded separately.
        return self.attempts[-1].inner.task

    @property
    def limits(self):
        return self.request.source.limits

    @property
    def envelope(self) -> tuple[object, ...]:
        return self.request, self.task_id, self.episode_seed, self.shape, self.class_count

    def __post_init__(self) -> None:
        self.validate_custody()

    def validate_custody(self) -> TrainingTask:
        if (
            self.version != "tabicl-retried-source-r0-v1"
            or type(self.request) is not TabICLRetryRequest
            or type(self.shape) is not TabICLShapeRecord
            or type(self.class_count) is not TabICLClassCount
            or type(self.attempts) is not tuple
        ):
            raise ValueError("invalid retried source record")
        self.request.__post_init__()
        if not 1 <= len(self.attempts) <= self.request.max_attempts:
            raise ValueError("invalid retained retry count")
        address = self.address
        source = self.request.source
        shape = sample_tabicl_shape(source.shape_options, address)
        classes = sample_tabicl_class_count_record(
            source.max_classes, rng=address.rng("class-count"), raw_limits=source.raw_limits
        )
        if not exact_frozen_equal((shape, classes), (self.shape, self.class_count)):
            raise ValueError("retry shared shape/classes differ from original identity")
        subgroup = source_subgroup(source, address)
        maximum_graph_parameters = maximum_graph_bytes = 0
        selected_task: TrainingTask | None = None
        for index, attempt in enumerate(self.attempts):
            if type(attempt) is not TabICLRetryAttempt:
                raise ValueError("invalid retry attempt record")
            kind = (
                TabICLSubgroupTree
                if subgroup.mechanism == "tree"
                else TabICLCausalMLP
                if source.is_causal
                else TabICLConvertedMLP
            )
            if type(attempt.inner) is not kind:
                raise ValueError("retry changed source mechanism family")
            retained = (*self.envelope, self.attempts[:index])
            cap = retry_stage_limits(retained, self.limits)
            options = TabICLConversionOptions(
                shape.max_features,
                classes.classes,
                str(subgroup.group.switch("multiclass_type")),
                limits=cap,
                raw_limits=source.raw_limits,
            )
            mechanism = retry_mechanism_address(address, index)
            actual, carrier, conversion, identity, initial, wanted, graph = inner_binding(
                attempt.inner, mechanism
            )
            if not exact_frozen_equal(
                (actual, carrier, conversion, identity, initial),
                (
                    subgroup,
                    shape.carrier_task(),
                    options,
                    (mechanism.episode_seed, self.task_id),
                    wanted,
                ),
            ):
                raise ValueError("retry mechanism controls or streams differ")
            task = generate_source_inner(
                attempt.inner, seed=mechanism.episode_seed, task_id=self.task_id
            )
            selected_task = task
            inputs, targets = task.inputs.numpy(), task.targets.numpy()
            post = attempt.postprocess
            post_cap = retry_stage_limits((*retained, attempt.inner), self.limits)
            expected_post = TabICLPostprocessOptions(
                shape.features,
                shape.context_rows,
                classes.classes == 0,
                limits=post_cap,
                raw_limits=source.raw_limits,
                version=self.request.postprocess_version,
            )
            if type(post) is not TabICLPostprocessRecord or not exact_frozen_equal(
                (post.options, post.initial),
                (expected_post, snapshot_generator(retry_postprocess_rng(address, index))),
            ):
                raise ValueError("retry postprocess options or stream differ")
            x, y = post.apply(inputs, targets)
            if self.request.context_only:
                x, y = x[: shape.context_rows], y[: shape.context_rows]
            eligible = post.valid and index <= 5
            if eligible:
                filtered = attempt.filter_record
                filter_cap = retry_stage_limits((*retained, attempt.inner, post), self.limits)
                expected_filter = replace(self.request.filter_options, limits=filter_cap)
                if type(filtered) is not TabICLFilterRecord or not exact_frozen_equal(
                    (filtered.options, filtered.is_classif), (expected_filter, classes.classes != 0)
                ):
                    raise ValueError("retry filter controls differ")
                filtered.validate_replay(x, y)
            elif attempt.filter_record is not None:
                raise ValueError("ineligible retry retained a filter")
            if index < len(self.attempts) - 1 and attempt.accepted:
                raise ValueError("retry continued after an accepted table")
            cost = graph.admit()
            maximum_graph_parameters = max(maximum_graph_parameters, cost["parameters"])
            maximum_graph_bytes = max(maximum_graph_bytes, cost["estimated_working_bytes"])
        if not self.accepted and len(self.attempts) != self.request.max_attempts:
            raise ValueError("retry stopped before acceptance or exhaustion")
        count, storage = function_record_cost(self, self.limits)
        if (
            count + maximum_graph_parameters > self.limits.parameters
            or 4 * (storage + maximum_graph_bytes) > self.limits.working_bytes
        ):
            raise ValueError("retry aggregate resource limit exceeded")
        assert selected_task is not None
        return selected_task
