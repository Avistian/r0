"""Addressed source-shaped tables with explicit family and causal-mode custody."""

from dataclasses import dataclass

from r0.modules.priors.lib.exact_frozen_record import exact_frozen_equal
from r0.modules.priors.lib.joint_function_admission import function_record_cost
from r0.modules.priors.lib.tabicl_causal_mlp import TabICLCausalMLP
from r0.modules.priors.lib.tabicl_class_count import (
    TabICLClassCount,
    sample_tabicl_class_count_record,
)
from r0.modules.priors.lib.tabicl_converted_mlp import TabICLConvertedMLP
from r0.modules.priors.lib.tabicl_shape_records import TabICLShapeRecord
from r0.modules.priors.lib.tabicl_shape_sampling import sample_tabicl_shape
from r0.modules.priors.lib.tabicl_source_binding import (
    SourceInner,
    inner_binding,
    sample_source_inner,
    source_conversion,
    source_subgroup,
)
from r0.modules.priors.lib.tabicl_source_request import TabICLSourceRequest
from r0.modules.priors.lib.tabicl_subgroup_tree import TabICLSubgroupTree


@dataclass(frozen=True, slots=True)
class TabICLAddressedSource:
    request: TabICLSourceRequest
    task_id: int
    episode_seed: int
    shape: TabICLShapeRecord
    class_count: TabICLClassCount
    inner: SourceInner
    version: str = "tabicl-addressed-source-r0-v1"

    @property
    def address(self):
        return self.request.addressing.address(self.task_id, episode_seed=self.episode_seed)

    @property
    def task(self):
        return self.inner.task

    @property
    def limits(self):
        return self.request.limits

    @property
    def mechanism(self) -> str:
        return "tree" if type(self.inner) is TabICLSubgroupTree else "mlp"

    def __post_init__(self) -> None:
        self.validate_custody()

    def validate_custody(self) -> None:
        if (
            self.version != "tabicl-addressed-source-r0-v1"
            or type(self.request) is not TabICLSourceRequest
            or type(self.shape) is not TabICLShapeRecord
            or type(self.class_count) is not TabICLClassCount
            or type(self.inner) not in (TabICLConvertedMLP, TabICLCausalMLP, TabICLSubgroupTree)
        ):
            raise ValueError("invalid addressed source record")
        self.request.__post_init__()
        address = self.address
        shape = sample_tabicl_shape(self.request.shape_options, address)
        subgroup = source_subgroup(self.request, address)
        classes = sample_tabicl_class_count_record(
            self.request.max_classes,
            rng=address.rng("class-count"),
            raw_limits=self.request.raw_limits,
        )
        if not exact_frozen_equal((shape, classes), (self.shape, self.class_count)):
            raise ValueError("source shape/class count differ from logical identity")
        expected_kind = (
            TabICLSubgroupTree
            if subgroup.mechanism == "tree"
            else TabICLCausalMLP
            if self.request.is_causal
            else TabICLConvertedMLP
        )
        if type(self.inner) is not expected_kind:
            raise ValueError("source inner family or causal mode differs")
        actual_subgroup, carrier, options, identity, initial, wanted, graph = inner_binding(
            self.inner, address
        )
        expected_options = source_conversion(self.request, shape, classes, subgroup)
        if not exact_frozen_equal(
            (actual_subgroup, carrier, options, identity, initial),
            (
                subgroup,
                shape.carrier_task(),
                expected_options,
                (self.episode_seed, self.task_id),
                wanted,
            ),
        ):
            raise ValueError("source inner controls or initial streams differ from address")
        count, storage = function_record_cost(self, self.limits)
        cost = graph.admit()
        if (
            count + cost["parameters"] > self.limits.parameters
            or 4 * (storage + cost["estimated_working_bytes"]) > self.limits.working_bytes
        ):
            raise ValueError("addressed source aggregate limits exceeded")
        self.inner.validate_custody()


def sample_tabicl_addressed_source(
    request: TabICLSourceRequest, *, task_id: int, episode_seed: int
) -> TabICLAddressedSource:
    if type(request) is not TabICLSourceRequest:
        raise ValueError("source sampling requires its exact request")
    request.__post_init__()
    address = request.addressing.address(task_id, episode_seed=episode_seed)
    shape = sample_tabicl_shape(request.shape_options, address)
    shape.carrier_task()  # Reject unsupported outcomes before model work, never redraw.
    subgroup = source_subgroup(request, address)
    classes = sample_tabicl_class_count_record(
        request.max_classes, rng=address.rng("class-count"), raw_limits=request.raw_limits
    )
    options = source_conversion(request, shape, classes, subgroup)
    inner = sample_source_inner(subgroup, shape, options, address)
    return TabICLAddressedSource(request, task_id, episode_seed, shape, classes, inner)
