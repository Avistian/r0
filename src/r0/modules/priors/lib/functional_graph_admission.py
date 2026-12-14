"""Shared array-free DAG validation and conservative graph workspace admission."""

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.frozen_function_evaluation import function_geometry
from r0.modules.priors.lib.frozen_parent_function import FrozenParentFunction
from r0.modules.priors.lib.functional_causal_node import FunctionalCausalNode
from r0.modules.priors.lib.graph_workspace import evaluation_bytes
from r0.modules.priors.lib.joint_function_admission import function_record_cost
from r0.modules.priors.lib.prototype_root_base import PrototypeRootBase
from r0.modules.priors.lib.sampled_source_root_admission import admit_sampled_source_root
from r0.modules.priors.lib.sampled_source_root_base import SampledSourceRootBase


def validate_functional_nodes(
    nodes: tuple[FunctionalCausalNode, ...], limits: CausalLimits
) -> None:
    if type(limits) is not CausalLimits:
        raise ValueError("functional graph requires CausalLimits")
    if type(nodes) is not tuple or not nodes:
        raise ValueError("functional graph requires a nonempty node tuple")
    if len(nodes) > limits.nodes:
        raise ValueError("functional graph node count limit exceeded")
    for index, node in enumerate(nodes):
        if type(node) is not FunctionalCausalNode or any(p >= index for p in node.parents):
            raise ValueError("functional nodes must be in acyclic parent-before-child order")
        if isinstance(node.function, FrozenParentFunction) and (
            not node.parents
            or tuple(c.input_width for c in node.function.children)
            != tuple(nodes[p].function.output_width for p in node.parents)
        ):
            raise ValueError("parent composition slices differ from ordered parent widths")
        if node.parents and node.function.input_width != sum(
            nodes[p].function.output_width for p in node.parents
        ):
            raise ValueError("function input width must match concatenated parent state widths")


def admit_functional_graph(
    nodes: tuple[FunctionalCausalNode, ...],
    limits: CausalLimits,
    *,
    rows: int,
    metadata: tuple[object, ...],
    features: int = 0,
    outputs: int = 0,
    target_calibration: bool = False,
) -> dict[str, int]:
    """Callers validate rows/DAG first and supply their complete retained metadata."""
    parameters, storage = function_record_cost(metadata, limits)
    if target_calibration:
        extra = 3 * outputs + 1
        parameters += extra
        storage += 64 * extra + 1024
        if parameters > limits.parameters:
            raise ValueError("target calibration parameter limit exceeded")
    geometries = [function_geometry(node.function) for node in nodes]
    widest = max(max(widths) for widths, _, _ in geometries)
    total = sum(node.function.output_width for node in nodes)
    if widest > limits.node_channels or total > limits.total_channels:
        raise ValueError("functional graph channel limit exceeded")
    fan_in = max(node.function.input_width for node in nodes)
    roots = max((node.root.width for node in nodes if node.root), default=0)
    rows = max(
        rows,
        max(floor for _, _, floor in geometries),
        256 if any(n.exogenous.inputs.bound is not None for n in nodes) else 0,
    )
    pipeline_work = max((n.pipeline.working_extra_channels for n in nodes if n.pipeline), default=0)
    source_bound = sum(
        (n.root.width if n.root else 0)
        + (
            n.function.output_width
            if any(n.noise_scale) and (n.noise_response.offset or n.noise_response.strength)
            else 0
        )
        for n in nodes
    )
    # State and readout certificates can each retain every preceding source.
    # Charge Python set entries separately from numeric evaluation buffers.
    analysis_bytes = 256 * total * source_bound + 256 * total
    working = (
        evaluation_bytes(
            rows=rows,
            total=total,
            fan_in=fan_in,
            features=features,
            outputs=outputs,
            function_work=max(work for _, work, _ in geometries),
            roots=roots,
            pipeline_work=pipeline_work,
            target_calibration=target_calibration,
        )
        + analysis_bytes
        + 128 * parameters
        + 2 * (storage - 64 * parameters)
    )
    # Replaying a sampled root's independent construction is additional live work.
    # Include every root, conservatively retaining all metadata while replay runs.
    for node in nodes:
        root = node.root
        if type(root) is PrototypeRootBase:
            extra_parameters, extra_working = root.admit(rows, limits)
            parameters += extra_parameters
            working += extra_working
        if type(root) is SampledSourceRootBase:
            report = admit_sampled_source_root(
                root.profile.profile,
                root.law,
                root.modes,
                root.calibration_rows,
                limits,
                root.raw_limits,
            )
            parameters += report["parameters"]
            working += report["estimated_working_bytes"]
    from r0.modules.priors.lib.recursive_forest_function import recursive_function_members

    for node in nodes:
        for function in recursive_function_members(node.function):
            recursive_report = function.admit(rows, limits)
            working += recursive_report["estimated_working_bytes"]
            parameters += recursive_report["parameters"]
    from r0.modules.priors.lib.feature_conv_function_admission import convolution_replay_cost

    for node in nodes:
        extra_parameters, extra_working = convolution_replay_cost(node.function, limits)
        parameters += extra_parameters
        working += extra_working
    if parameters > limits.parameters:
        raise ValueError("aggregate sampled root graph parameter limit exceeded")
    if working > limits.working_bytes:
        raise ValueError("estimated functional graph working memory exceeds declared limit")
    return {
        "nodes": len(nodes),
        "largest_node_channels": widest,
        "total_channels": total,
        "parameters": parameters,
        "estimated_analysis_bytes": analysis_bytes,
        "estimated_working_bytes": working,
    }
