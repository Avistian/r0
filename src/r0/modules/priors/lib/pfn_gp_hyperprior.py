"""PFN Appendix E raw GP covariance prior; no calibration or source-law truncation."""

import math
from dataclasses import asdict, dataclass, replace
from typing import Any, cast

import numpy as np
import torch

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.inputs import InputDistribution, sample_inputs
from r0.modules.priors.lib.kernels import StationaryKernel, kernel_covariance
from r0.modules.priors.lib.linear import LinearRecipe
from r0.modules.priors.lib.representatives import record_fingerprint
from r0.modules.priors.lib.task_output import complete_task
from r0.modules.priors.lib.training_task import TrainingTask

_VERSION = "pfn-gp-gamma-hyperprior-v1"


class PFNGammaDrawRefusal(ValueError):
    """Retain all attempted hyperparameters when binary64 cannot represent the law."""

    def __reduce__(self) -> tuple[object, ...]:
        """Reconstruct evidence with its original constructor across process workers."""
        return type(self), (self.draws,), self.__dict__

    def __init__(self, draws: tuple[float, ...]):
        self.draws = draws
        super().__init__(f"PFN Gamma draw nonpositive/nonfinite; no clipping or retry: {draws!r}")


@dataclass(frozen=True, slots=True)
class PFNGPHyperpriorRecipe:
    task: LinearRecipe
    inputs: InputDistribution
    draws: tuple[float, ...] = ()
    prior: str = "gamma-matern52"
    limits: CausalLimits = CausalLimits()
    version: str = _VERSION

    def __post_init__(self) -> None:
        if (
            self.version != _VERSION
            or self.prior not in ("gamma-matern52", "fixed-rbf")
            or type(self.task) is not LinearRecipe
            or type(self.inputs) is not InputDistribution
            or type(self.limits) is not CausalLimits
            or self.task.task_type != "regression"
            or self.task.noise_ratio != 0
            or self.task.active_features != self.task.features
            or self.task.signal_features != self.task.features
            or self.task.rows > 1024
        ):
            raise ValueError(
                "PFN GP requires regression, all active features, zero adapter noise, <=1024 rows"
            )
        if type(self.draws) is not tuple or (self.draws and len(self.draws) != 4):
            raise ValueError(
                "PFN GP retains noise Gamma(a+1), uniform, output variance and length scale"
            )
        if self.draws and any(
            type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in self.draws
        ):
            raise PFNGammaDrawRefusal(self.draws)
        if self.prior == "fixed-rbf" and self.draws:
            raise ValueError("fixed PFN GP has no hyperparameter draws")
        if self.draws and self.draws[1] >= 1:
            raise ValueError("noise augmentation uniform must be below one")
        self.admit(self.limits)

    def admit(self, limits: CausalLimits) -> None:
        n, d = self.task.rows, self.task.features
        numbers = 8 * n * n + 8 * n * d + 32 * n
        if numbers > limits.parameters or 128 * numbers > limits.working_bytes:
            raise ValueError("PFN GP covariance exceeds operational parameter/working limits")


def pfn_gamma_draws(rng: np.random.Generator) -> tuple[float, ...]:
    """Shape/rate source laws mapped to NumPy shape/scale, with all draws retained."""
    values = (
        float(rng.gamma(1.0001, 1.0)),
        float(rng.random()),
        float(rng.gamma(2.0, 1 / 0.15)),
        float(rng.gamma(3.0, 1 / 6.0)),
    )
    if any(not math.isfinite(v) or v <= 0 for v in values):
        raise PFNGammaDrawRefusal(values)
    return values


def pfn_gp_from_dict(data: dict[str, Any], limits: CausalLimits) -> PFNGPHyperpriorRecipe:
    raw = dict(data)
    task_fields: dict[str, Any] = dict(raw["task"])
    task_fields["class_offsets"] = tuple(task_fields.get("class_offsets", ()))
    raw["task"] = LinearRecipe(**task_fields)
    raw["inputs"] = InputDistribution(**raw["inputs"])
    retained = raw.get("draws", ())
    if type(retained) not in (tuple, list) or len(retained) not in (0, 4):
        raise ValueError("PFN archive requires zero or four scalar hyperparameter draws")
    raw["draws"] = tuple(cast(list[Any] | tuple[Any, ...], retained))
    raw["limits"] = CausalLimits(**raw.get("limits", {}))
    recipe = PFNGPHyperpriorRecipe(**raw)
    recipe.admit(limits)
    return recipe


def generate_pfn_gp(
    recipe: PFNGPHyperpriorRecipe, *, seed: int, task_id: int, device: str = "cpu"
) -> TrainingTask:
    if any(type(v) is not int or not 0 <= v < 2**63 for v in (seed, task_id)):
        raise ValueError("PFN GP requires integer task identity")
    if device not in ("cpu", "cuda") or (device == "cuda" and not torch.cuda.is_available()):
        raise ValueError("select an available CPU/CUDA device; no fallback")

    def rng(*keys: object) -> np.random.Generator:
        return np.random.default_rng(int(record_fingerprint((_VERSION, seed, task_id, keys)), 16))

    augmentation: dict[str, Any] | None = None
    if recipe.prior == "gamma-matern52":
        draws = pfn_gamma_draws(rng("hyperparameters"))
        if recipe.draws and recipe.draws != draws:
            raise ValueError("retained PFN hyperparameters disagree with keyed source draws")
        augmented_gamma, uniform, output_variance, length_scale = draws
        log_noise_variance = math.log(augmented_gamma) + math.log(uniform) / 0.0001
        noise_variance = math.exp(log_noise_variance)
        noise_std = math.exp(log_noise_variance / 2)
        augmentation = {
            "gamma_shape": 1.0001,
            "gamma_draw": augmented_gamma,
            "uniform": uniform,
            "log_variance": log_noise_variance,
            "variance_underflow": noise_variance == 0,
            "std_underflow": noise_std == 0,
            "policy": "binary64 zero-noise limit if exp(log_variance/2) underflows; no retries",
        }
        kernel_kind = "matern52"
    else:
        draws = ()
        output_variance, length_scale, noise_variance, noise_std = 1.0, 0.6, 1e-4, 0.01
        kernel_kind = "rbf"
    task = recipe.task
    x = sample_inputs(recipe.inputs, task.rows, task.features, rng, "input")
    covariance, _ = kernel_covariance(
        x,
        (StationaryKernel(kind=kernel_kind, length_scale=length_scale, weight=1.0),),
        "sum",
    )
    covariance *= output_variance
    if not np.isfinite(covariance).all():
        raise ValueError("nonfinite PFN covariance; no clipping or retry")
    eigenvalues, vectors = np.linalg.eigh(covariance)
    tolerance = 64 * np.finfo(np.float64).eps * task.rows * max(1.0, float(eigenvalues[-1]))
    if not math.isfinite(tolerance) or not np.isfinite(eigenvalues).all():
        raise ValueError("PFN eigensystem exceeds finite numerical range")
    if eigenvalues[0] < -tolerance:
        raise ValueError("PFN GP covariance indefinite beyond roundoff; no retry")
    factor = (vectors * np.sqrt(np.maximum(eigenvalues, 0))) @ vectors.T
    error = float(np.max(np.abs(factor @ factor.T - covariance)))
    if not np.isfinite(factor).all() or error > tolerance:
        raise ValueError("PFN GP covariance factor failed roundoff check")
    normals = rng("latent").normal(size=task.rows)
    scores = (factor @ normals)[:, None]
    mechanism = {
        "family": "pfn_gp_gamma",
        "version": _VERSION,
        "hyperparameters": {
            "noise_variance": noise_variance,
            "output_variance": output_variance,
            "length_scale": length_scale,
        },
        "prior": recipe.prior,
        "kernel": kernel_kind,
        "noise_augmentation": augmentation,
        "raw_hyperparameter_draws": draws,
        "gamma_shape_rate": ((0.0001, 1.0), (2.0, 0.15), (3.0, 6.0)) if draws else None,
        "covariance": covariance.tolist(),
        "standard_normal": normals.tolist(),
        "noise_standard_normal": rng("noise").normal(size=task.rows).tolist(),
        "noise_standard_deviation": noise_std,
        "factor_covariance_max_error": error,
        "roundoff_tolerance": tolerance,
        "normalization": "none; raw zero-mean GP",
        "input_law": "caller-explicit",
        "numerics": "symmetric eigen root; only negative roundoff eigenvalues set to zero",
    }
    return complete_task(
        replace(task, noise_ratio=noise_std),
        asdict(recipe),
        mechanism,
        torch.tensor(x, dtype=torch.float64, device=device),
        torch.tensor(scores, dtype=torch.float64, device=device),
        seed=seed,
        task_id=task_id,
        rng=rng,
    )
