"""Linear functions whose adjacent feature groups switch on together."""

from dataclasses import asdict, dataclass, field

import numpy as np
import torch

from r0.modules.priors.lib import row_chunks
from r0.modules.priors.lib.calibration import stable_calibration
from r0.modules.priors.lib.inputs import InputDistribution, sample_inputs
from r0.modules.priors.lib.linear import LinearRecipe
from r0.modules.priors.lib.linear_versions import FP32_LINEAR
from r0.modules.priors.lib.representatives import record_fingerprint
from r0.modules.priors.lib.task_output import complete_task
from r0.modules.priors.lib.training_task import TrainingTask


@dataclass(frozen=True, slots=True)
class GroupedLinearRecipe:
    task: LinearRecipe = field(default_factory=LinearRecipe)
    inputs: InputDistribution = field(default_factory=InputDistribution)
    group_size: int = 2
    calibration_rows: int = 4096
    version: str = "grouped-linear-v1"

    def __post_init__(self) -> None:
        if self.version != "grouped-linear-v1":
            raise ValueError("unsupported grouped linear version")
        limit = 512 if self.task.version == FP32_LINEAR else 256
        if type(self.group_size) is not int or not 1 <= self.group_size <= limit:
            raise ValueError(f"group_size must be an integer in 1..{limit}")
        if (
            self.task.signal_features % self.group_size
            or self.task.active_features % self.group_size
        ):
            raise ValueError(
                "signal_features and active_features must be whole multiples of group_size"
            )
        if type(self.calibration_rows) is not int or not 256 <= self.calibration_rows <= 16384:
            raise ValueError("calibration rows must be 256..16384")
        if (
            self.inputs.distribution == "student_t"
            and self.inputs.bound is None
            and self.inputs.df <= 2
        ):
            raise ValueError("linear variance requires second input moment: df > 2")


def generate_grouped_linear(
    recipe: GroupedLinearRecipe, *, seed: int, task_id: int, device: str = "cpu"
) -> TrainingTask:
    if any(type(v) is not int or not 0 <= v < 2**63 for v in (seed, task_id)):
        raise ValueError("seed and task_id must be integers in [0, 2**63)")
    if device not in ("cpu", "cuda") or (device == "cuda" and not torch.cuda.is_available()):
        raise ValueError("select an available CPU/CUDA device; no fallback")
    task = recipe.task
    fp32 = task.version == FP32_LINEAR
    dtype = np.float32 if fp32 else np.float64

    def rng(*keys: object) -> np.random.Generator:
        return np.random.default_rng(
            int(record_fingerprint((recipe.version, seed, task_id, keys)), 16)
        )

    groups = np.arange(task.signal_features).reshape(-1, recipe.group_size)
    selected = rng("groups").permutation(len(groups))[: task.active_features // recipe.group_size]
    active = groups[selected].ravel()
    outputs = task.classes if task.task_type == "multiclass" else 1
    weights = np.column_stack(
        [
            rng("weights", c).standard_normal(size=task.signal_features, dtype=dtype)
            for c in range(outputs)
        ]
    )
    weights[np.setdiff1d(np.arange(task.signal_features), active)] = 0
    weights /= np.linalg.norm(weights, axis=0)
    calibration = sample_inputs(
        recipe.inputs, recipe.calibration_rows, task.signal_features, rng, "calibration", fp32=fp32
    )
    with np.errstate(over="ignore", invalid="ignore"):
        raw = calibration @ weights
    center, scale = stable_calibration(raw)
    x = sample_inputs(recipe.inputs, task.rows, task.features, rng, "input", fp32=fp32)
    inputs = row_chunks.input_tensor(task, x, device)
    mechanism = {
        "family": "grouped_linear",
        "version": recipe.version,
        "groups": groups.tolist(),
        "selected_groups": selected.tolist(),
        "active": active.tolist(),
        "weights": weights.tolist(),
        "center": center.tolist(),
        "scale": scale.tolist(),
        "inputs": asdict(recipe.inputs),
        "calibration_rows": recipe.calibration_rows,
        "normalization": "estimated from an independent generating-distribution sample",
    }
    scores = row_chunks.analytic_scores(task, mechanism, inputs)
    return complete_task(
        task, asdict(recipe), mechanism, inputs, scores, seed=seed, task_id=task_id, rng=rng
    )
