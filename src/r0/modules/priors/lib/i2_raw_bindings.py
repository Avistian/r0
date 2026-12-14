"""Bind frozen construction fields to source-owned raw draws without fitting functions."""

import copy
from dataclasses import dataclass, replace
from typing import Any, Protocol

import numpy as np

from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.exact_frozen_record import exact_frozen_equal
from r0.modules.priors.lib.graph_precision import graph_distribution, graph_numpy
from r0.modules.priors.lib.joint_graph_admission import JointGraphAdmission
from r0.modules.priors.lib.joint_matrix_realization import materialize_joint_matrix
from r0.modules.priors.lib.joint_operation_registry import JointOperationRegistry
from r0.modules.priors.lib.joint_rff_realization import materialize_joint_rff
from r0.modules.priors.lib.joint_weight_plans import materialize_joint_weights
from r0.modules.priors.lib.parent_function_realization import frozen_parent_weights
from r0.modules.priors.lib.raw_draw_capture import RawDrawLedger
from r0.modules.priors.lib.raw_draw_records import RawDrawLimits, RawDrawRecord


class _BindingRequest(Protocol):
    @property
    def limits(self) -> CausalLimits: ...


class _BindingAdmission(Protocol):
    @property
    def raw_limits(self) -> RawDrawLimits: ...


class RawBindingSource(Protocol):
    """Only frozen realizations and their owned primitive-stream context are needed."""

    @property
    def realizations(self) -> tuple[Any, ...]: ...
    @property
    def raw(self) -> tuple[RawDrawRecord, ...]: ...
    @property
    def registry(self) -> JointOperationRegistry: ...
    @property
    def request(self) -> _BindingRequest: ...
    @property
    def admission(self) -> _BindingAdmission: ...


@dataclass(frozen=True, slots=True)
class FrozenRawSource:
    request: _BindingRequest
    registry: JointOperationRegistry
    admission: JointGraphAdmission
    realizations: tuple[Any, ...]
    raw: tuple[RawDrawRecord, ...]


class FrozenRawBindings:
    """Every graph draw must serve a retained construction or a parent population."""

    def __init__(self, graph: RawBindingSource):
        self.graph = graph
        self.covered: set[int] = set()
        self.primitives: dict[int, tuple[str, Any, Any]] = {}
        for realization in graph.realizations:
            self._visit(realization)

    def _field(
        self,
        owner: tuple[str, ...],
        role: str,
        value: Any,
        stream: str,
        distribution: str,
        parameters: tuple[tuple[str, Any], ...] = (),
    ) -> None:
        matches = [
            (i, r) for i, r in enumerate(self.graph.raw) if r.owner == owner and r.role == role
        ]
        # Compare frozen scalars exactly. Casting incoming metadata to float32
        # first would hide a tampered value within the same rounding interval.
        array = np.asarray(value, dtype=object)
        if len(matches) != 1:
            raise ValueError("frozen construction requires one owned raw draw")
        index, draw = matches[0]
        if (
            draw.stream != stream
            or draw.distribution != graph_distribution(distribution)
            or draw.parameters != parameters
            or draw.shape != array.shape
            or not np.array_equal(np.asarray(draw.values, dtype=object).reshape(draw.shape), array)
        ):
            raise ValueError("frozen construction differs from its raw draw")
        self.covered.add(index)

    def _primitive(self, kind: str, plan: Any, expected: Any) -> None:
        indices = [
            i
            for i, r in enumerate(self.graph.raw)
            if r.owner[: len(plan.operation)] == plan.operation
        ]
        if not indices:
            raise ValueError("frozen primitive lacks its raw construction")
        self.primitives[indices[0]] = kind, plan, expected

    def _visit(self, realization: Any) -> None:
        plan = realization.plan
        owner = plan.operation
        version = realization.version
        if version == "parent-function-realization-v1":
            for member in (
                *((realization.joint,) if realization.joint else ()),
                *realization.children,
                *((realization.reducer,) if realization.reducer else ()),
            ):
                self._visit(member)
            if plan.aggregation == "weighted":
                matches = [
                    (i, r)
                    for i, r in enumerate(self.graph.raw)
                    if r.owner == owner and r.role == "r0-softmax-gaussian-logits-v1"
                ]
                if len(matches) != 1:
                    raise ValueError("parent weights lack raw logits")
                index, draw = matches[0]
                logits = np.asarray(draw.values, dtype=graph_numpy())
                if (
                    draw.stream != "raw"
                    or draw.distribution != graph_distribution("normal")
                    or draw.parameters != ()
                    or draw.shape
                    != (len(realization.children) + int(realization.joint is not None),)
                    or frozen_parent_weights(logits) != realization.function.weights
                ):
                    raise ValueError("parent frozen weights differ from raw logits")
                self.covered.add(index)
        elif version == "joint-root-realization-v1":
            base = realization.calibration.base
            if plan.family == "covariance":
                self._field(owner, "root-covariance-factor", base.gaussian_factor, "raw", "normal")
                self._primitive("weights", plan.weights, (base.weights,))
            self._field(
                owner,
                "root-base-values",
                realization.calibration.draws,
                "calibration",
                "random"
                if base.family == "uniform" or base.covariance_base == "uniform"
                else "normal",
            )
            if plan.family == "ball":
                self._field(
                    owner,
                    "root-base-radii",
                    realization.calibration.radial_uniform,
                    "calibration",
                    "random",
                )
            self._visit(realization.function)
        elif plan.family in ("lin", "quad"):
            if realization.permutation:
                self._field(
                    owner,
                    "quadratic-permutation",
                    realization.permutation,
                    "raw",
                    "permutation",
                    (("count", plan.input_width),),
                )
            self._primitive("matrix", realization.matrix.plan, realization.matrix)
        elif plan.family == "gp":
            self._primitive("rff", plan, realization)
        elif plan.family == "tree":
            weights = np.asarray(realization.feature_weights, dtype=graph_numpy())
            weights = weights / weights.max()
            weights = weights / weights.sum()
            self._field(
                owner,
                "tree-features",
                realization.features,
                "fit",
                "choice",
                (("count", plan.input_width), ("probabilities", tuple(map(float, weights)))),
            )
            self._field(
                owner,
                "tree-threshold-rows",
                realization.threshold_rows,
                "fit",
                "integers",
                (("high", plan.calibration_rows),),
            )
            self._field(owner, "tree-leaves", realization.leaf_gaussian, "raw", "normal")
        elif plan.family == "disc":
            if plan.calibration_rows > 1:
                self._field(
                    owner,
                    "center-permutation",
                    realization.permutation,
                    "fit",
                    "permutation",
                    (("count", plan.calibration_rows),),
                )
            self._primitive("matrix", realization.matrix.plan, realization.matrix)
        elif plan.family == "em":
            self._field(
                owner,
                "em-anchor-rows",
                realization.anchor_rows,
                "fit",
                "integers",
                (("high", plan.calibration_rows),),
            )
            self._field(owner, "em-jitter", realization.center_gaussian, "raw", "normal")
            self._field(owner, "em-spread", realization.spread_gaussian, "raw", "normal")
            self._primitive("matrix", realization.matrix.plan, realization.matrix)
        elif plan.family == "mlp":
            for matrix in realization.matrices:
                self._primitive("matrix", matrix.plan, matrix)
            for activation, child in zip(
                realization.function.activations, plan.activations, strict=True
            ):
                self._field(
                    child.operation,
                    "activation-shift-rows",
                    activation.shift_rows,
                    "fit",
                    "integers",
                    (("high", plan.calibration_rows),),
                )
        elif plan.family == "prod":
            self._visit(realization.left)
            self._visit(realization.right)
        else:
            raise ValueError("unsupported frozen realization raw binding")

    def validate_primitive(self, index: int, rng: np.random.Generator) -> None:
        if index not in self.primitives:
            return
        kind, plan, expected = self.primitives[index]
        clone = copy.deepcopy(rng)
        ledger = RawDrawLedger(limits=self.graph.admission.raw_limits)
        with ledger.transactions({"raw": clone}) as (streams, capture):
            if kind == "matrix":
                actual = materialize_joint_matrix(
                    plan,
                    self.graph.registry.decisions,
                    rng=streams["raw"],
                    limits=self.graph.request.limits,
                    capture=capture,
                )
            elif kind == "rff":
                actual = materialize_joint_rff(
                    plan,
                    self.graph.registry.decisions,
                    rng=streams["raw"],
                    limits=self.graph.request.limits,
                    capture=capture,
                )
            else:
                actual = materialize_joint_weights(
                    plan,
                    self.graph.registry.decisions,
                    rng=streams["raw"],
                    limits=self.graph.request.limits,
                    capture=capture,
                )
        records = tuple(replace(r, sequence=r.sequence + index) for r in ledger.freeze())
        if not exact_frozen_equal(actual, expected) or not exact_frozen_equal(
            records, self.graph.raw[index : index + len(records)]
        ):
            raise ValueError("frozen primitive differs from its raw construction")
        self.covered.update(range(index, index + len(records)))
