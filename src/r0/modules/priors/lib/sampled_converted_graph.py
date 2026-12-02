"""Complete typed converter construction archive and four-stream replay identity."""

from dataclasses import dataclass, replace

from r0.modules.priors.lib.categorical_converter_realization import CategoricalConverterRealization
from r0.modules.priors.lib.converted_causal_records import ConvertedCausalRecipe
from r0.modules.priors.lib.converted_graph_planning import ConvertedGraphPlan
from r0.modules.priors.lib.converted_graph_request import ConvertedGraphRequest
from r0.modules.priors.lib.generator_snapshot import GeneratorSnapshot
from r0.modules.priors.lib.joint_operation_registry import JointOperationRegistry
from r0.modules.priors.lib.joint_pipeline_realization import JointPipelineRealization
from r0.modules.priors.lib.joint_root_realization import (
    JointRootRealization,
    RootFunctionRealization,
)
from r0.modules.priors.lib.linear import LinearRecipe
from r0.modules.priors.lib.parent_function_realization import (
    ParentCalibrationReceipt,
    ParentFunctionRealization,
)
from r0.modules.priors.lib.raw_draw_records import RawDrawLimits, RawDrawRecord


@dataclass(frozen=True, slots=True)
class SampledConvertedGraph:
    request: ConvertedGraphRequest
    plan: ConvertedGraphPlan
    registry: JointOperationRegistry
    realizations: tuple[
        JointRootRealization | RootFunctionRealization | ParentFunctionRealization, ...
    ]
    pipelines: tuple[JointPipelineRealization, ...]
    converters: tuple[CategoricalConverterRealization, ...]
    calibrations: tuple[ParentCalibrationReceipt, ...]
    raw: tuple[RawDrawRecord, ...]
    recipe: ConvertedCausalRecipe
    initial: tuple[GeneratorSnapshot, ...]
    final: tuple[GeneratorSnapshot, ...]
    raw_limits: RawDrawLimits
    version: str = "sampled-converted-graph-v1"

    @property
    def task(self) -> LinearRecipe:
        return self.recipe.task

    def validate_replay(self) -> None:
        from r0.modules.priors.lib.converted_graph_sampling import sample_converted_graph

        if self.version != "sampled-converted-graph-v1" or len(self.initial) != 4:
            raise ValueError("converted archive requires its version and four initial streams")
        streams = tuple(
            s.restore(byte_limit=self.request.raw_limits.state_bytes) for s in self.initial
        )
        replay = sample_converted_graph(
            self.request,
            named_rng=streams[0],
            raw_rng=streams[1],
            calibration_rng=streams[2],
            fit_rng=streams[3],
        )
        if replay != self:
            raise ValueError("converted construction differs from complete four-stream replay")

    def with_task(self, task: LinearRecipe) -> "SampledConvertedGraph":
        if replace(self.task, context_rows=task.context_rows, split=task.split) != task:
            raise ValueError("converted archive task replacement supports episode resplits only")
        return replace(
            self,
            request=replace(self.request, context_rows=task.context_rows, split=task.split),
            recipe=replace(self.recipe, task=task),
        )


@dataclass(frozen=True, slots=True)
class MaterializedConvertedGraph(SampledConvertedGraph):
    """Typed construction whose named scope belongs to its outer I2 envelope."""

    version: str = "materialized-converted-graph-v1"

    def validate_replay(self) -> None:
        raise ValueError("materialized converted graph requires enclosing source custody")
