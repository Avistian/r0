"""Ordered evaluators carry current schemas; hidden masked values never calibrate stages."""

import hashlib
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch

from r0.modules.priors.lib.generator_snapshot import snapshot_generator
from r0.modules.priors.lib.imputation import impute_observation
from r0.modules.priors.lib.kumo_coarsening import apply_kumo_coarsening
from r0.modules.priors.lib.kumo_high_cardinality import apply_kumo_high_cardinality
from r0.modules.priors.lib.kumo_relabel_evaluation import recompute_kumo_targets
from r0.modules.priors.lib.latent_confounding import apply_latent_confounding
from r0.modules.priors.lib.measurement_pipeline import draw_measurements
from r0.modules.priors.lib.missingness import draw_missingness
from r0.modules.priors.lib.observation_encoding import encode_observation_columns
from r0.modules.priors.lib.observation_envelope_admission import observation_metadata_cost
from r0.modules.priors.lib.observation_sequence import (
    ColumnProjectionObservationStage,
    ConfoundingObservationStage,
    EncodingObservationStage,
    FeatureRotationObservationStage,
    ImputationObservationStage,
    KumoCoarseningObservationStage,
    KumoHighCardinalityObservationStage,
    KumoRelabelObservationStage,
    MaskObservationStage,
    MeasurementObservationStage,
    MomentObservationStage,
    ObservationSequence,
    PaperCategorizationObservationStage,
    QuantileObservationStage,
    QueryShiftObservationStage,
    SampledBinsObservationStage,
    SubgroupObservationStage,
    SupportShortcutObservationStage,
    TargetNoiseObservationStage,
    TargetTransformObservationStage,
)
from r0.modules.priors.lib.paper_categorization import apply_paper_categorization
from r0.modules.priors.lib.quantile_observation import quantile_observation
from r0.modules.priors.lib.query_shift import apply_query_shifts
from r0.modules.priors.lib.representatives import encode
from r0.modules.priors.lib.sampled_bins import apply_sampled_bins
from r0.modules.priors.lib.subgroup_observation import apply_subgroup_observation
from r0.modules.priors.lib.support_moments import apply_support_moments
from r0.modules.priors.lib.support_shortcuts import apply_support_shortcuts
from r0.modules.priors.lib.target_noise import draw_target_noise
from r0.modules.priors.lib.target_transform_observation import transform_observed_targets
from r0.modules.priors.lib.training_features import TrainingFeature
from r0.modules.priors.lib.training_task import TrainingTask


@dataclass(slots=True)
class ObservationSequenceState:
    inputs: torch.Tensor
    targets: torch.Tensor
    probabilities: torch.Tensor | None
    schema: tuple[TrainingFeature, ...]
    mask: torch.Tensor
    mask_probabilities: torch.Tensor

    def binding(self) -> str:
        digest = hashlib.sha256(encode([asdict(s) for s in self.schema]).encode())
        for value in (
            self.inputs,
            self.targets,
            self.probabilities,
            self.mask,
            self.mask_probabilities,
        ):
            if value is None:
                digest.update(b"none")
            else:
                digest.update(str((value.dtype, tuple(value.shape))).encode())
                digest.update(value.detach().contiguous().numpy().tobytes())
        return digest.hexdigest()


def observation_stage_rng(
    seed: int, source_seed: int, task_id: int, occurrence: int
) -> np.random.Generator:
    values = (seed, source_seed, task_id, occurrence)
    if any(type(v) is not int or not 0 <= v < 2**63 for v in values):
        raise ValueError("observation stage coordinates must be bounded exact integers")
    words = [0x4F425351, 1, len(values)]
    for value in values:
        words.extend((value & 0xFFFFFFFF, value >> 32))
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(words)))


def evaluate_observation_sequence(
    source: TrainingTask,
    sequence: ObservationSequence,
    *,
    seed: int,
    source_seed: int,
    task_id: int,
    latent: torch.Tensor | None = None,
    latent_provenance: str | None = None,
    trace: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    trace_indices: tuple[int, ...] = (),
) -> tuple[ObservationSequenceState, list[dict[str, Any]]]:
    if trace is not None and (
        type(trace_indices) is not tuple
        or not 1 <= len(trace_indices) <= 16
        or any(type(i) is not int or not 0 <= i < len(source.inputs) for i in trace_indices)
    ):
        raise ValueError("observation trace requires bounded original row indices")
    sequence.__post_init__()
    limits = sequence.limits
    if (
        source.inputs.device.type != "cpu"
        or source.inputs.dtype != torch.float64
        or source.inputs.ndim != 2
        or not 2 <= len(source.inputs) <= 20000
        or not 1 <= source.inputs.shape[1] <= 256
        or source.observation_truth is not None
        or source.missing_mask is not None
    ):
        raise ValueError("ordered observation requires complete CPU float64 source")
    cells = source.inputs.numel()
    stages = len(sequence.stages)
    # Bound retained receipts plus evaluator and replay buffers before copying/scanning data.
    count, storage = observation_metadata_cost(sequence, limits)
    if (
        count + 8 * stages * cells > limits.parameters
        or 8 * storage + 512 * stages * cells + 131072 > limits.working_bytes
    ):
        raise ValueError("observation sequence aggregate workspace limit exceeded")
    if not torch.isfinite(source.inputs).all():
        raise ValueError("ordered observation requires finite source inputs")
    mask_stage = next((s for s in sequence.stages if isinstance(s, MaskObservationStage)), None)
    if mask_stage is not None and mask_stage.plan.mode == "mnar-latent":
        if (
            type(latent) is not torch.Tensor
            or latent.dtype != torch.float64
            or latent.device.type != "cpu"
            or latent.shape != (len(source.inputs),)
            or not torch.isfinite(latent).all()
            or type(latent_provenance) is not str
            or not 1 <= len(latent_provenance.strip()) <= 4096
        ):
            raise ValueError("latent mask requires finite original-row driver and provenance")
    elif latent is not None or latent_provenance is not None:
        raise ValueError("unused ordered observation latent driver")
    if latent_provenance is not None and latent_provenance.startswith("simulator-driver-v1:"):
        from r0.modules.priors.lib.simulator_driver import validate_simulator_driver

        assert latent is not None
        validate_simulator_driver(source, latent, latent_provenance, limits=limits)
    state = ObservationSequenceState(
        source.inputs.clone(),
        source.targets.clone(),
        None if source.probabilities is None else source.probabilities.clone(),
        source.feature_schema,
        torch.zeros_like(source.inputs, dtype=torch.bool),
        torch.zeros_like(source.inputs),
    )
    receipts: list[dict[str, Any]] = []
    private_mask_input: torch.Tensor | None = None
    recomputed_target = False
    for index, stage in enumerate(sequence.stages):
        rng = observation_stage_rng(seed, source_seed, task_id, index)
        initial = snapshot_generator(rng)
        before = state.binding()
        schema_before = state.schema
        fit: dict[str, Any]
        if isinstance(stage, FeatureRotationObservationStage):
            width = state.inputs.shape[1]
            shift = (
                int(rng.integers(width)) if stage.plan.shift is None else stage.plan.shift % width
            )
            order = [(i - shift) % width for i in range(width)]
            state.inputs = state.inputs[:, order]
            state.mask = state.mask[:, order]
            state.mask_probabilities = state.mask_probabilities[:, order]
            if state.schema:
                state.schema = tuple(state.schema[i] for i in order)
            if private_mask_input is not None:
                private_mask_input = private_mask_input[:, order]
            fit = {"shift": shift, "output_to_input": order, "fit_scope": "none"}
        elif isinstance(stage, ColumnProjectionObservationStage):
            columns = list(stage.plan.columns)
            width = state.inputs.shape[1]
            if any(c >= width for c in columns):
                raise ValueError("projection index exceeds current observation width")
            state.inputs = state.inputs[:, columns].clone()
            state.mask = state.mask[:, columns].clone()
            state.mask_probabilities = state.mask_probabilities[:, columns].clone()
            state.schema = tuple(state.schema[c] for c in columns) if state.schema else ()
            # Conservatively omit a conditional after any explicit projection.
            state.probabilities = None
            fit = {
                "source_width": width,
                "columns": columns,
                "posterior_cleared": True,
            }
        elif isinstance(stage, ImputationObservationStage):
            assert private_mask_input is not None
            state.inputs, state.mask, fit = impute_observation(
                stage.specs,
                private_mask_input,
                state.mask,
                source.context_indices,
                state.schema,
                rng=rng,
                limits=limits,
            )
            private_mask_input = None
        elif isinstance(stage, TargetTransformObservationStage):
            state.targets, fit = transform_observed_targets(
                stage.plan,
                state.targets,
                context_indices=source.context_indices,
                task_type=source.task_type,
                limits=limits,
                source_origin=source.target_origin,
                feature_width=state.inputs.shape[1],
            )
        elif isinstance(stage, TargetNoiseObservationStage):
            y, p, fit = draw_target_noise(
                stage.plan,
                state.targets.numpy(),
                classes=len(source.classes),
                probabilities=None if state.probabilities is None else state.probabilities.numpy(),
                rng=rng,
                limits=limits,
            )
            state.targets = torch.tensor(y)
            state.probabilities = None if p is None else torch.tensor(p)
        else:
            if state.mask.any() or not torch.isfinite(state.inputs).all():
                raise ValueError(
                    "feature stages after masking require complete immediate imputation"
                )
            if isinstance(stage, PaperCategorizationObservationStage):
                state.inputs, state.schema, fit = apply_paper_categorization(
                    stage.plan,
                    state.inputs,
                    source.context_indices,
                    state.schema,
                    rng=rng,
                    limits=limits,
                )
                if fit["applied"]:
                    state.probabilities = None
            elif isinstance(stage, KumoRelabelObservationStage):
                state.targets, state.probabilities, fit = recompute_kumo_targets(
                    stage.plan,
                    state.inputs,
                    state.targets,
                    state.probabilities,
                    classes=len(source.classes),
                    rng=rng,
                    limits=limits,
                )
                recomputed_target = recomputed_target or fit["active"]
            elif isinstance(stage, SampledBinsObservationStage):
                state.inputs, state.schema, fit = apply_sampled_bins(
                    stage.plan,
                    state.inputs,
                    source.context_indices,
                    state.schema,
                    rng=rng,
                    limits=limits,
                )
                # Lossy feature buckets do not preserve the source posterior conditional
                # on the newly observed features; source values remain in private truth.
                if source.task_type != "regression":
                    state.probabilities = None
            elif isinstance(stage, KumoCoarseningObservationStage):
                state.inputs, fit = apply_kumo_coarsening(
                    stage.plan,
                    state.inputs,
                    source.context_indices,
                    state.schema,
                    rng=rng,
                    limits=limits,
                )
                if fit["applied"]:
                    state.probabilities = None
            elif isinstance(stage, KumoHighCardinalityObservationStage):
                state.inputs, state.schema, fit = apply_kumo_high_cardinality(
                    stage.plan,
                    state.inputs,
                    source.context_indices,
                    state.schema,
                    rng=rng,
                    limits=limits,
                )
                if fit["applied"]:
                    state.probabilities = None
            elif isinstance(stage, MomentObservationStage):
                state.inputs, fit = apply_support_moments(
                    stage.specs, state.inputs, source.context_indices, state.schema, limits=limits
                )
            elif isinstance(stage, QuantileObservationStage):
                state.inputs, fit = quantile_observation(
                    stage.specs, state.inputs, source.context_indices, state.schema, limits
                )
            elif isinstance(stage, QueryShiftObservationStage):
                state.inputs, fit = apply_query_shifts(
                    stage.specs,
                    state.inputs,
                    source.context_indices,
                    source.query_indices,
                    state.schema,
                    limits=limits,
                )
            elif isinstance(stage, ConfoundingObservationStage):
                state.inputs, state.targets, fit = apply_latent_confounding(
                    stage.plan,
                    state.inputs,
                    state.targets,
                    source.context_indices,
                    rng=rng,
                    task_type=source.task_type,
                    schema=state.schema,
                    limits=limits,
                )
            elif isinstance(stage, SupportShortcutObservationStage):
                state.inputs, fit = apply_support_shortcuts(
                    stage.plan,
                    state.inputs,
                    source.targets,
                    source.context_indices,
                    source.query_indices,
                    rng=rng,
                    task_type=source.task_type,
                    schema=state.schema,
                    limits=limits,
                )
                # Y-conditioned features change the joint conditional. Source probabilities
                # remain only in observation truth, not a posterior for new observations.
                if source.task_type != "regression":
                    state.probabilities = None
            elif isinstance(stage, SubgroupObservationStage):
                state.inputs, state.targets, state.schema, fit = apply_subgroup_observation(
                    stage.plan,
                    state.inputs,
                    state.targets,
                    rng=rng,
                    task_type=source.task_type,
                    schema=state.schema,
                    limits=limits,
                )
            elif isinstance(stage, MeasurementObservationStage):
                if state.schema and any(
                    state.schema[c].kind != "continuous"
                    for s in stage.specs
                    for c in s.columns
                    if c < len(state.schema)
                ):
                    raise ValueError("measurements require continuous current columns")
                measured = draw_measurements(
                    stage.specs, state.inputs.numpy(), rng=rng, limits=limits
                )
                state.inputs = torch.tensor(measured.values)
                fit = {
                    "version": measured.version,
                    "binding": measured.binding,
                    "initial": asdict(measured.initial),
                    "final": asdict(measured.final),
                }
            elif isinstance(stage, EncodingObservationStage):
                encoded = encode_observation_columns(
                    stage.specs, state.inputs.numpy(), schema=state.schema, limits=limits
                )
                state.inputs, state.schema = torch.tensor(encoded.values), encoded.schema
                fit = {"binding": encoded.binding}
            else:
                if stage.plan.censoring is not None:
                    stage.plan.censoring.validate_schema(
                        state.schema or (TrainingFeature(),) * state.inputs.shape[1],
                        stage.plan.columns,
                    )
                sampled = draw_missingness(
                    stage.plan,
                    state.inputs.numpy(),
                    rng=rng,
                    limits=limits,
                    target=(state.targets if recomputed_target else source.targets)
                    .to(torch.float64)
                    .numpy()
                    if stage.plan.mode == "mnar-target"
                    else None,
                    latent=None if latent is None else latent.numpy(),
                )
                state.mask = torch.tensor(sampled.mask)
                state.mask_probabilities = torch.tensor(sampled.probabilities)
                private_mask_input = state.inputs.clone()
                state.inputs[state.mask] = float("nan")
                fit = {
                    "binding": sampled.binding,
                    "initial": asdict(sampled.initial),
                    "final": asdict(sampled.final),
                    "driver": (
                        "current-recomputed-target" if recomputed_target else "original-target"
                    )
                    if stage.plan.mode == "mnar-target"
                    else latent_provenance,
                }
                if recomputed_target and stage.plan.mode == "mnar-target":
                    fit["target_driver_values"] = [float(v) for v in state.targets]
        receipts.append(
            {
                "index": index,
                "kind": stage.kind,
                "input_binding": before,
                "output_binding": state.binding(),
                "schema_before": [asdict(s) for s in schema_before],
                "schema_after": [asdict(s) for s in state.schema],
                "initial": asdict(initial),
                "final": asdict(snapshot_generator(rng)),
                "fit": fit,
            }
        )
        if trace is not None:
            selected = list(trace_indices)
            trace.append((state.inputs[selected].clone(), state.targets[selected].clone()))
        _, retained = observation_metadata_cost(receipts, limits)
        if 8 * (storage + retained) + 512 * cells > limits.working_bytes:
            raise ValueError("observation sequence retained receipt budget exceeded")
    return state, receipts
