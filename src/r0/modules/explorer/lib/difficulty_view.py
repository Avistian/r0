"""Present the existing bounded context probe without changing source sampling."""

from dataclasses import asdict
from typing import Any

from r0.modules import generation as g
from r0.modules import priors as p


def inspect_difficulty_view(task: p.TrainingTask) -> dict[str, Any]:
    """Use the public fixed protocol; no tuning, filtering or query-label access."""
    curve_probe = getattr(g, "probe_learning_curve", None)
    curve_protocol = getattr(g, "LearningCurveProtocol", None)
    if callable(curve_probe) and callable(curve_protocol):
        return _learning_curve(task, curve_probe, curve_protocol)
    protocol = g.SyntheticProbeProtocol()
    view: dict[str, Any] = {
        "version": "explorer-context-difficulty-v1",
        "capability": "fixed_context_fallback",
        "source_task_id": task.source_task_id,
        "episode_id": task.episode_id,
        "task_type": task.task_type,
        "protocol": asdict(protocol),
        "seed": None,
        "reproducibility": "Deterministic alternating context split; no random probe seed.",
        "scope": "Context-only diagnostic; query labels and hidden source scores are not read.",
        "meaning": "Fixed-probe comparison; downstream foundation-model benefit NOT_MEASURED.",
        "sampling_effect": "None: this diagnostic neither rejects tasks nor changes the mixture.",
        "learning_curve": {
            "available": False,
            "reason": "Older backend: fixed context split; learning curve unavailable.",
        },
        "metric": (
            "Mean squared error / (training variance + squared error); lower is better."
            if task.task_type == "regression"
            else "Mean classification error; lower is better."
        ),
        "learners": [],
    }
    try:
        probe = g.probe_context(task, protocol)
    except ValueError as error:
        return {**view, "status": "unavailable", "reason": str(error)}
    view.update(status=probe["status"], reason=probe["reason"], probe=probe)
    if probe["status"] != "available":
        return view
    losses = probe["losses"]
    baseline = sum(losses["constant"]) / len(losses["constant"])
    view["fit_count"] = len(probe["fit_rows"])
    view["holdout_count"] = len(probe["holdout_rows"])
    names = {
        "constant": "Constant baseline",
        "linear": "Ridge linear" if task.task_type == "regression" else "Nearest class centroid",
        "stump": "Single-split stump",
    }
    view["learners"] = [
        {
            "learner": name,
            "label": names[name],
            "fit_count": view["fit_count"],
            "holdout_count": view["holdout_count"],
            "loss": sum(values) / len(values),
            "improvement_over_constant": baseline - sum(values) / len(values),
        }
        for name, values in losses.items()
    ]
    return view


def _learning_curve(
    task: p.TrainingTask, probe_function: Any, protocol_type: Any
) -> dict[str, Any]:
    protocol = protocol_type(
        train_sizes=(4, 8, 16, 32),
        validation_rows=8,
        repeats=2,
        max_rows=64,
        forest_trees=8,
        forest_depth=4,
        seed=0,
    )
    view: dict[str, Any] = {
        "version": "explorer-context-difficulty-v1",
        "capability": "context_learning_curve",
        "source_task_id": task.source_task_id,
        "episode_id": task.episode_id,
        "task_type": task.task_type,
        "protocol": asdict(protocol),
        "seed": protocol.seed,
        "reproducibility": "Seed 0; two repeated context holdouts with nested training sizes.",
        "scope": "Context-only diagnostic; query labels and hidden source scores are not read.",
        "meaning": "Fixed-probe comparison; downstream foundation-model benefit NOT_MEASURED.",
        "sampling_effect": "None: this diagnostic neither rejects tasks nor changes the mixture.",
        "learning_curve": {"available": True},
        "metric": (
            "Mean bounded squared error relative to holdout variance; lower is better."
            if task.task_type == "regression"
            else "Mean classification error; lower is better."
        ),
        "learners": [],
    }
    try:
        probe = probe_function(task, protocol)
    except (ValueError, ImportError) as error:
        return {**view, "status": "unavailable", "reason": str(error)}
    view.update(status=probe["status"], reason=probe["reason"], probe=probe)
    labels = {"constant": "Constant baseline", "linear": "Ridge linear", "forest": "Random forest"}
    view["learners"] = [
        {
            "learner": name,
            "label": labels[name],
            "fit_count": int(size),
            "holdout_count": protocol.validation_rows,
            "loss": result["mean_loss"],
            "improvement_over_constant": results["constant"]["mean_loss"] - result["mean_loss"],
            "available_repeats": result["available_repeats"],
            "requested_repeats": result["requested_repeats"],
        }
        for size, results in probe["summary"].items()
        for name, result in results.items()
    ]
    return view
