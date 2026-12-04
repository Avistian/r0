"""Fresh posthoc target equations on current features, with replayable raw draws."""

from dataclasses import asdict
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.class_frequency import (
    ClassFrequencyPrior,
    apply_class_frequencies,
    fit_class_frequencies,
)
from r0.modules.priors.lib.function_metadata import admit_function_metadata
from r0.modules.priors.lib.kumo_relabel import KumoRelabelPlan
from r0.modules.priors.lib.raw_draw_capture import RawDrawLedger, recorded_draw
from r0.modules.priors.lib.raw_draw_records import RawDrawLimits


def draw_relabel_scores(
    plan: KumoRelabelPlan,
    values: NDArray[np.float64],
    family: str,
    rng: np.random.Generator,
    capture: RawDrawLedger,
    limits: CausalLimits,
):
    rows, width = values.shape

    def normal(role: str, shape: tuple[int, ...]):
        return recorded_draw(
            rng,
            capture,
            owner=("kumo-relabel", family),
            role=role,
            distribution="normal",
            shape=shape,
        )

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        if family == "linear":
            weights = normal("weights", (width,)) * plan.weight_scale / np.sqrt(width)
            bias = float(normal("bias", ())) * plan.bias_scale
            scores = values @ weights + bias
        elif family == "mlp":
            if (
                32 * rows * plan.hidden_width + 16 * width * plan.hidden_width
                > limits.working_bytes
            ):
                raise ValueError("Kumo MLP workspace exceeds declared limits")
            hidden = (
                normal("hidden-weights", (width, plan.hidden_width))
                * plan.weight_scale
                / np.sqrt(width)
            )
            bias = normal("hidden-bias", (plan.hidden_width,)) * plan.bias_scale
            output = (
                normal("output-weights", (plan.hidden_width,))
                * plan.weight_scale
                / np.sqrt(plan.hidden_width)
            )
            intercept = float(normal("output-bias", ())) * plan.bias_scale
            preactivation = values @ hidden + bias
            if not np.isfinite(preactivation).all():
                raise ValueError("nonfinite Kumo MLP preactivation")
            scores = np.tanh(preactivation) @ output + intercept
        elif family == "gp":
            if (
                rows > plan.max_gp_rows
                or 64 * rows * rows + 256 * rows * width > limits.working_bytes
            ):
                raise ValueError(
                    "exact Kumo GP population exceeds declared workspace; no approximation"
                )
            scaled = values / plan.gp_length_scale
            # Pairwise differences avoid cancellation in the squared-distance identity.
            distance = np.zeros((rows, rows), dtype=np.float64)
            for column in scaled.T:
                distance += (column[:, None] - column[None, :]) ** 2
            if not np.isfinite(distance).all():
                raise ValueError("nonfinite Kumo GP distances")
            covariance = np.float64(plan.gp_amplitude) ** 2 * np.exp(-0.5 * distance)
            covariance.flat[:: rows + 1] += plan.gp_nugget
            if not np.isfinite(covariance).all():
                raise ValueError("nonfinite Kumo GP covariance")
            try:
                factor = np.linalg.cholesky(covariance)
            except np.linalg.LinAlgError as error:
                raise ValueError(
                    "Kumo GP covariance is not positive definite; no jitter repair"
                ) from error
            scores = factor @ normal("standard-normal", (rows,))
        else:
            raise ValueError("unknown Kumo relabel family")
    if not np.isfinite(scores).all():
        raise ValueError("nonfinite Kumo relabel scores; no clipping or retry")
    return scores


def recompute_kumo_targets(
    plan: KumoRelabelPlan,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    probabilities: torch.Tensor | None,
    *,
    classes: int,
    rng: np.random.Generator,
    limits: CausalLimits,
) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, Any]]:
    plan.__post_init__()
    if (
        inputs.device.type != "cpu"
        or inputs.dtype != torch.float64
        or inputs.ndim != 2
        or not 2 <= len(inputs) <= 20_000
        or not 1 <= inputs.shape[1] <= 256
        or not torch.isfinite(inputs).all()
        or type(classes) is not int
        or not 0 <= classes <= 100
        or classes == 1
    ):
        raise ValueError(
            "Kumo relabel requires finite current CPU features and a valid class count"
        )
    rows, width = inputs.shape
    if rows * (width + max(classes, 1) + 16) * 128 > limits.working_bytes:
        raise ValueError("Kumo relabel table workspace exceeds limits")
    raw_limits = RawDrawLimits(
        numbers=min(1_000_000, limits.parameters), working_bytes=limits.working_bytes
    )
    ledger = RawDrawLedger(limits=raw_limits)
    with ledger.transactions({"raw": rng}) as (streams, capture):
        raw = streams["raw"]

        def draw(
            role: str,
            distribution: str,
            shape: tuple[int, ...],
            parameters: tuple[tuple[str, Any], ...] = (),
        ):
            return recorded_draw(
                raw,
                capture,
                owner=("kumo-relabel",),
                role=role,
                distribution=distribution,
                shape=shape,
                parameters=parameters,
            )

        gate = float(draw("table-gate", "random", ()))
        active = plan.training_stage >= 2 and gate < plan.probability
        fit: dict[str, Any] = {
            "version": plan.version,
            "active": active,
            "gate": gate,
            "source_qualification": (
                "K1 A.4 structural policy; authored parameter/family/threshold laws"
            ),
            "calibration_population": "complete synthetic current table, not a learner fit",
        }
        if not active:
            fit["raw"] = tuple(asdict(d) for d in capture.freeze())
            return targets, probabilities, fit
        count = (
            int(
                draw(
                    "feature-count",
                    "integers",
                    (),
                    (("high", min(plan.max_features, width)),),
                )
            )
            + 1
        )
        columns = tuple(
            int(v)
            for v in draw("feature-order", "permutation", (width,), (("count", width),))[:count]
        )
        weights = np.asarray(plan.family_weights, dtype=np.float64)
        weights /= weights.max()
        weights /= weights.sum()
        family_index = int(
            np.searchsorted(weights.cumsum(), float(draw("family", "random", ())), side="right")
        )
        if not 0 <= family_index < 3:
            raise ValueError("undefined Kumo family normalization; no repair")
        family = ("linear", "mlp", "gp")[family_index]
        scores = draw_relabel_scores(
            plan, inputs[:, list(columns)].numpy(), family, raw, capture, limits
        )
        fit.update(
            {
                "columns": columns,
                "family": family,
                "scores": scores.tolist(),
                "function_prior": asdict(plan),
                "rank_policy": "empirical-midrank-r0-v1",
            }
        )
        if classes:
            _, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
            ranks = ((counts.cumsum() - counts / 2) / rows)[inverse]
            # Threshold masses are sampled independently of original labels.
            frequency = fit_class_frequencies(
                ClassFrequencyPrior((plan.class_concentration,) * classes),
                ranks,
                rng=np.random.default_rng(
                    int(draw("class-frequency-seed", "integers", (), (("high", 2**63 - 1),)))
                ),
                limits=limits,
                raw_limits=raw_limits,
            )
            jitter = (
                (draw("rank-jitter", "random", (rows,)) * 2 - 1) * plan.rank_jitter
                if plan.rank_jitter
                else np.zeros(rows)
            )
            labels = apply_class_frequencies(frequency, ranks + jitter)
            y = torch.tensor(labels, dtype=torch.int64)
            p = None
            fit.update(
                {
                    "frequency_fit": asdict(frequency),
                    "ranks": ranks.tolist(),
                    "jitter": jitter.tolist(),
                    "probabilities_semantics": (
                        "not computed for recomputed targets; original posterior cleared"
                    ),
                }
            )
        else:
            y, p = torch.tensor(scores, dtype=torch.float64), None
            fit["rank_noise_status"] = "not-applicable-to-regression"
        fit["raw"] = tuple(asdict(d) for d in capture.freeze())
        admit_function_metadata(fit, limits)
        return y, p, fit
