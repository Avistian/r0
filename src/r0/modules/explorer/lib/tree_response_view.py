"""Bounded exact component response samples, with explicit split-boundary probes."""

import math
from typing import Any

import numpy as np
import torch

from r0.modules import priors as p
from r0.modules.explorer.lib.tree_response_components import response_components
from r0.modules.explorer.lib.tree_workbench import inspect_tree_workbench


def inspect_tree_response(
    task: p.TrainingTask,
    *,
    row: int,
    component: str | None = None,
    axes: list[dict[str, Any]] | None = None,
    points: int = 9,
    limits: p.CausalLimits | None = None,
) -> dict[str, Any]:
    """List available components or sample one on a fixed original component-input row.

    This is not a downstream causal intervention and does not resample target emissions.
    Boundary coordinates supplement the grid; no interpolation is performed.
    """
    cap = p.CausalLimits() if limits is None else limits
    if type(cap) is not p.CausalLimits:
        raise ValueError("response requires caller-owned CausalLimits")
    if (
        type(row) is not int
        or not 0 <= row < len(task.inputs)
        or type(points) is not int
        or not 2 <= points <= 17
    ):
        raise ValueError("response requires an original row and 2..17 points per axis")
    diagrams = inspect_tree_workbench(task, [row], limits=cap)
    source = task
    if task.observation_truth is not None:
        source = p.restore_observation_source(task)
        # inspect_tree_workbench already verifies unchanged row/split identities.
    components = response_components(source, row, cap)
    notice = (
        "Exact component-input samples, not observed-feature interventions or "
        "interpolated surfaces. All other component channels stay at the original row. "
        "No downstream graph or task adapter is evaluated."
    )
    if source is not task:
        notice = "Privileged clean-source inputs, not masked learner inputs. " + notice
    result: dict[str, Any] = {
        "episode_id": task.episode_id,
        "source_task_id": task.source_task_id,
        "clean_source_episode_id": source.episode_id if source is not task else None,
        "clean_source_task_id": source.source_task_id if source is not task else None,
        "row": row,
        "notice": notice,
        "components": [
            {
                "name": name,
                "input_width": len(item["input"]),
                "baseline_input": item["input"].tolist(),
                "kind": item["kind"],
                "semantics": item["semantics"],
            }
            for name, item in components.items()
        ],
        "unavailable": (
            "Unbound nested functions and bare historical soft networks have no "
            "proven component binding/source receipt."
        )
        if not components
        else None,
    }
    if component is None:
        return result
    if component not in components:
        raise ValueError("component has no validated original input binding and exact evaluator")
    selected = components[component]
    baseline = selected["input"]
    if not isinstance(axes, list) or not 1 <= len(axes) <= 2:
        raise ValueError("choose one or two component input axes")
    coordinates: list[list[float]] = []
    boundaries: list[dict[str, Any]] = []
    axis_indices: list[int] = []
    matching = [
        tree
        for tree in diagrams["trees"]
        if (tree["name"] == component or tree["name"].startswith(component + " /"))
        and (any(path["row"] == row for path in tree["paths"]) or tree.get("flows"))
    ]
    for axis in axes:
        index, low, high = axis.get("index"), axis.get("low"), axis.get("high")
        if (
            type(index) is not int
            or not 0 <= index < len(baseline)
            or index in axis_indices
            or isinstance(low, bool)
            or not isinstance(low, (int, float))
            or isinstance(high, bool)
            or not isinstance(high, (int, float))
            or not math.isfinite(low)
            or not math.isfinite(high)
            or not low < high
        ):
            raise ValueError("axes require unique input indices and finite increasing bounds")
        axis_indices.append(index)
        values: set[float] = set(np.linspace(low, high, points).tolist())
        for tree in matching:
            for node in tree["nodes"]:
                threshold = None
                if node.get("feature") == index and node.get("left", -1) != -1:
                    threshold = node["threshold"]
                elif "weights" in node and node["weights"][index] != 0:
                    weights = np.asarray(node["weights"])
                    threshold = (
                        node["threshold"]
                        - float(weights @ baseline.numpy())
                        + weights[index] * float(baseline[index])
                    ) / weights[index]
                if threshold is None or not low <= threshold <= high:
                    continue
                fitted = "fitted" in selected.get("semantics", {}).get("version", "")
                xgboost = "xgboost" in selected.get("semantics", {}).get("version", "")
                dtype = np.float32 if fitted or xgboost else np.float64
                center = dtype(threshold)
                probes = [
                    float(np.nextafter(center, dtype(-np.inf))),
                    float(threshold),
                    float(np.nextafter(center, dtype(np.inf))),
                ]
                values.update(
                    value for value in probes if low <= value <= high and math.isfinite(value)
                )
                boundaries.append(
                    {
                        "tree": tree["name"],
                        "node": node["id"],
                        "axis": index,
                        "threshold": float(threshold),
                        "probes": [
                            value
                            for value in probes
                            if low <= value <= high and math.isfinite(value)
                        ],
                        "outside_range_probes": [
                            value
                            for value in probes
                            if not (low <= value <= high and math.isfinite(value))
                        ],
                        "routing": "float32 input/threshold cast; < left, equality right"
                        if xgboost
                        else "float32 input cast before <= comparison"
                        if fitted
                        else node.get("comparison", "<= left; > right"),
                        "scope": (
                            "other coordinates fixed at original row; "
                            "soft oblique crossing can move on a two-axis grid"
                        ),
                    }
                )
        coordinates.append(sorted(values))
    count = math.prod(len(values) for values in coordinates)
    if count > 289 or count * (len(baseline) + 32) * 8 > cap.working_bytes:
        raise ValueError(
            "response grid including every boundary probe exceeds 289 samples "
            "or caller workspace; narrow axes/range"
        )
    grid = torch.tensor(
        np.asarray(np.meshgrid(*coordinates, indexing="ij")).reshape(len(axes), -1).T.copy(),
        dtype=torch.float64,
    )
    inputs = baseline.expand(count, -1).clone()
    inputs[:, axis_indices] = grid
    output = selected["evaluate"](inputs)
    output = (
        output.detach().cpu().numpy() if isinstance(output, torch.Tensor) else np.asarray(output)
    )
    if not np.isfinite(output).all():
        raise ValueError("nonfinite component response")
    scores = None
    if isinstance(selected.get("function"), p.FrozenFittedTreeFunction):
        scores = [
            np.asarray(value.numpy()).tolist()
            for value in p.inspect_fitted_tree_scores(selected["function"], inputs)
        ]
    result.update(
        component=component,
        axes=axes,
        coordinates=coordinates,
        grid=np.asarray(grid.numpy()).tolist(),
        outputs=output.tolist(),
        fitted_output_scores=scores,
        boundaries=boundaries,
        baseline_input=baseline.tolist(),
        semantics=selected["semantics"],
        kind=selected["kind"],
        interpolation="none",
    )
    return result
