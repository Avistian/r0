"""Fixed learner comparison using only the public probe's context fold identities."""

from dataclasses import replace

import numpy as np
import torch
from sklearn.tree import DecisionTreeRegressor

from r0.modules import generation as g


def measure(task):
    report = g.probe_context(task, g.SyntheticProbeProtocol(max_rows=512))
    if report["status"] != "available":
        return report
    train, hold = report["fit_rows"], report["holdout_rows"]
    x, y = task.inputs[train].numpy(), task.targets[train].numpy()
    model = DecisionTreeRegressor(max_depth=4, min_samples_leaf=4, random_state=0).fit(x, y)
    observed = task.targets[hold].numpy()
    prediction = model.predict(task.inputs[hold].numpy())
    constant = np.full(len(hold), y.mean())
    denominator = float(np.mean((observed - constant) ** 2))
    report["tree_comparator"] = {
        "parameters": model.get_params(),
        "fit_rows": train,
        "holdout_rows": hold,
        "targets": observed.tolist(),
        "predictions": prediction.tolist(),
        "mse": float(np.mean((prediction - observed) ** 2)),
        "constant_mse": denominator,
        "skill_over_context_mean": None
        if denominator == 0
        else 1.0 - float(np.mean((prediction - observed) ** 2)) / denominator,
        "definition": "1-MSE(tree)/MSE(context-fit-mean); context holdout, not downstream benefit",
    }
    return report


def verify_query_independence(task, report):
    inputs, targets = task.inputs.clone(), task.targets.clone()
    inputs[task.query_indices] = 123456.0
    targets[task.query_indices] = -987654.0
    poisoned = replace(
        task, inputs=inputs, targets=targets, scores=torch.full_like(task.scores, 42.0)
    )
    if measure(poisoned) != report:
        raise AssertionError("context-only report changed after query/privileged-score mutation")
