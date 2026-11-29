"""Probability-valued recursive leaves with distinct probability pooling rules."""

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from r0.modules.priors.lib.activation_sampling import finite_number
from r0.modules.priors.lib.causal_limits import CausalLimits
from r0.modules.priors.lib.generator_snapshot import snapshot_generator
from r0.modules.priors.lib.raw_draw_capture import RawDrawLedger
from r0.modules.priors.lib.raw_draw_records import RawDrawLimits
from r0.modules.priors.lib.recursive_forest_evaluation import inspect_recursive_forest
from r0.modules.priors.lib.recursive_forest_sampling import SampledRecursiveForest


@dataclass(frozen=True, slots=True)
class ProbabilityLeafPrior:
    classes: int = 2
    family: str = "dirichlet"
    parameters: tuple[float, ...] = (1.0, 1.0)
    scale: float = 1.0
    version: str = "probability-leaf-prior-r0-v1"

    def __post_init__(self) -> None:
        if (
            self.version
            != (
                "correlated-probability-leaf-r0-v2"
                if type(self) is CorrelatedProbabilityLeafPrior
                else "probability-leaf-prior-r0-v1"
            )
            or type(self.classes) is not int
            or not 2 <= self.classes <= 100
            or self.family not in ("dirichlet", "logistic-normal", "one-hot", "fixed")
            or type(self.parameters) is not tuple
            or len(self.parameters) != self.classes
            or any(not finite_number(v) for v in self.parameters)
            or not finite_number(self.scale)
            or self.scale < 0
            or self.family != "logistic-normal"
            and self.scale != 1
        ):
            raise ValueError("invalid probability leaf prior")
        if self.family == "dirichlet" and any(v <= 0 for v in self.parameters):
            raise ValueError("Dirichlet leaf concentrations must be positive")
        if self.family in ("fixed", "one-hot") and (
            any(v < 0 for v in self.parameters)
            or not math.isclose(math.fsum(self.parameters), 1, rel_tol=0, abs_tol=1e-12)
        ):
            raise ValueError("fixed/category leaf probabilities must sum to one")


@dataclass(frozen=True, slots=True)
class CorrelatedProbabilityLeafPrior(ProbabilityLeafPrior):
    """Shared Gaussian factors specify logit correlation within declared groups."""

    family: str = "logistic-normal"
    parameters: tuple[float, ...] = (0.0, 0.0)
    version: str = "correlated-probability-leaf-r0-v2"
    correlation: float = 0.5
    scope: str = "population"

    def __post_init__(self) -> None:
        ProbabilityLeafPrior.__post_init__(self)
        if (
            self.family != "logistic-normal"
            or not finite_number(self.correlation)
            or not 0 <= self.correlation <= 1
            or self.scope not in ("task", "population", "tree", "leaf-rank")
        ):
            raise ValueError("invalid correlated probability leaf law or grouping")


def _factor_key(scope: str, population: int, tree: int, rank: int) -> tuple[str, ...]:
    if scope == "task":
        return ("task",)
    if scope == "population":
        return ("population", str(population))
    if scope == "tree":
        return ("tree", str(population), str(tree))
    return ("leaf-rank", str(population), str(rank))


def pool_leaf_probabilities(
    members: NDArray[Any],
    weights: tuple[float, ...],
    reduction: str,
) -> NDArray[Any]:
    """Rows x trees x classes. Zero-weight trees have no numerical contribution."""
    if (
        type(members) is not np.ndarray
        or members.dtype != np.dtype("float64")
        or members.ndim != 3
        or not all(members.shape)
        or members.shape[2] < 2
        or not np.isfinite(members).all()
        or (members < 0).any()
        or not np.allclose(members.sum(axis=2), 1, rtol=0, atol=1e-12)
        or type(weights) is not tuple
        or len(weights) != members.shape[1]
        or any(not finite_number(w) or w < 0 for w in weights)
        or not any(weights)
        or reduction not in ("probability-mean", "log-probability-mean", "hard-vote")
    ):
        raise ValueError("invalid probability forest pooling controls")
    normalized = np.asarray(weights, dtype=np.float64) / max(weights)
    normalized /= normalized.sum()
    active = np.asarray(weights, dtype=np.float64) > 0
    values, normalized = members[:, active], normalized[active]
    if reduction == "hard-vote":
        labels = values.argmax(axis=2)  # Explicit lowest-index tie rule.
        values = np.eye(members.shape[2], dtype=np.float64)[labels]
    if reduction == "log-probability-mean":
        # Even a positive weight whose normalized float underflows retains its
        # exact-zero support constraint; 0 * -inf must not erase that constraint.
        logs = np.zeros_like(values)
        np.log(values, out=logs, where=values > 0)
        pooled = (logs * normalized[None, :, None]).sum(axis=1)
        pooled[(values == 0).any(axis=1)] = -np.inf
        maxima = pooled.max(axis=1, keepdims=True)
        if not np.isfinite(maxima).all():
            raise ValueError("geometric probability pool has empty common support")
        result = np.exp(pooled - maxima)
    else:
        result = (values * normalized[None, :, None]).sum(axis=1)
    result /= result.sum(axis=1, keepdims=True)
    if not np.isfinite(result).all():
        raise ValueError("nonfinite probability forest reduction")
    return result


def probability_forest_values(
    structure: SampledRecursiveForest,
    inputs: NDArray[Any],
    prior: ProbabilityLeafPrior,
    *,
    rng: np.random.Generator,
    weights: tuple[float, ...],
    reduction: str,
    limits: CausalLimits,
    raw_limits: RawDrawLimits,
) -> tuple[NDArray[Any], dict[str, Any]]:
    """Sample every leaf once, including unvisited leaves; retain complete raw custody."""
    rows, trees, classes = len(inputs), structure.plan.estimators, prior.classes
    leaves = sum(n.left == -1 for f in structure.forests for t in f.trees for n in t.nodes)
    factor_count = 2 if isinstance(prior, CorrelatedProbabilityLeafPrior) else 1
    if (
        factor_count * leaves * classes > limits.parameters
        or (rows * trees + 8 * leaves) * classes * 8 > limits.working_bytes
    ):
        raise ValueError("probability leaf workspace exceeds limits")
    paths = inspect_recursive_forest(structure, inputs, limits=limits)
    capture = RawDrawLedger(limits=raw_limits)
    with capture.transaction(rng) as (staged, ledger):
        initial = snapshot_generator(staged)
        leaf_values: dict[tuple[int, int, int], NDArray[Any]] = {}
        factors: dict[tuple[str, ...], NDArray[Any]] = {}
        for population, forest in enumerate(structure.forests):
            for tree_index, tree in enumerate(forest.trees):
                rank = -1
                for node_index, node in enumerate(tree.nodes):
                    if node.left != -1:
                        continue
                    rank += 1
                    owner = ("probability-leaf", str(population), str(tree_index), str(node_index))
                    shared = None
                    if isinstance(prior, CorrelatedProbabilityLeafPrior):
                        key = _factor_key(prior.scope, population, tree_index, rank)
                        if key not in factors:
                            factors[key] = ledger.draw(
                                staged,
                                owner=("probability-leaf-shared", *key),
                                role="factor",
                                distribution="normal",
                                shape=(classes,),
                            )
                        shared = factors[key]
                    if prior.family == "fixed":
                        value = np.asarray(prior.parameters, dtype=np.float64)
                    elif prior.family == "one-hot":
                        label = int(
                            ledger.draw(
                                staged,
                                owner=owner,
                                role="label",
                                distribution="choice",
                                shape=(1,),
                                parameters=(
                                    ("count", classes),
                                    ("probabilities", prior.parameters),
                                ),
                            )[0]
                        )
                        value = np.eye(classes, dtype=np.float64)[label]
                    else:
                        raw = ledger.draw(
                            staged,
                            owner=owner,
                            role="leaf",
                            distribution="gamma_vector"
                            if prior.family == "dirichlet"
                            else "normal",
                            shape=(classes,),
                            parameters=(("concentrations", prior.parameters),)
                            if prior.family == "dirichlet"
                            else (),
                        )
                        if prior.family == "dirichlet":
                            value = np.asarray(raw, dtype=np.float64)
                        else:
                            if isinstance(prior, CorrelatedProbabilityLeafPrior):
                                assert shared is not None
                                raw = (
                                    math.sqrt(prior.correlation) * shared
                                    + math.sqrt(1 - prior.correlation) * raw
                                )
                            logits = np.asarray(prior.parameters) + prior.scale * raw
                            if not np.isfinite(logits).all():
                                raise ValueError("nonfinite logistic-normal leaf; no retry")
                            value = np.exp(logits - logits.max())
                    total = float(value.sum())
                    if not np.isfinite(value).all() or not math.isfinite(total) or total <= 0:
                        raise ValueError("invalid sampled probability leaf; no retry")
                    leaf_values[population, tree_index, node_index] = value / total
        members = np.empty((rows, trees, classes), dtype=np.float64)
        for row, row_paths in enumerate(paths):
            population = 0 if len(structure.forests) == 1 else row
            for tree, path in enumerate(row_paths):
                members[row, tree] = leaf_values[population, tree, path[-1]]
        result = pool_leaf_probabilities(members, weights, reduction)
        receipt = {
            "initial": asdict(initial),
            "final": asdict(snapshot_generator(staged)),
            "raw": [asdict(draw) for draw in ledger.freeze()],
            "leaves": tuple(
                (key, tuple(float(v) for v in value)) for key, value in leaf_values.items()
            ),
        }
    return result, receipt
