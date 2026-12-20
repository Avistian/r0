"""Finite, independently addressed CPU proposals for the mixture comparison."""

import copy
import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from r0.modules import priors as p
from r0.modules.priors.lib.record_cost_scope import scoped_record_costs

from .dataset_family import dataset_family_request
from .mixture_table import Array, MixtureTable, observe
from .online_stream import generate_requested_task
from .production_components import production_family_components
from .requests import RunRequest
from .split_inventory import Raw, SplitInventory, build
from .split_ranking import LIBRARY_SHA256
from .split_requests import FAMILIES, RECIPE, SplitRequest, requests

CORE = "graph/source-i2-tabiclv2"
COMPACT = {
    "analytic/grouped": 15,
    "analytic/quadratic": 10,
    "analytic/rff": 10,
    "network/residual": 15,
    "tree/direct-forest": 15,
    "tree/soft": 10,
    "fitted-tree/gbdt": 15,
    "network/dense": 10,
}
DIVERSE = {
    CORE: 55,
    "analytic/grouped": 4,
    "analytic/quadratic": 4,
    "analytic/rff": 5,
    "network/residual": 7,
    "tree/direct-forest": 6,
    "tree/soft": 3,
    "fitted-tree/gbdt": 8,
    "network/dense": 4,
    "analytic/periodic": 4,
}


@lru_cache(maxsize=1)
def _catalog() -> dict[str, Any]:
    return production_family_components()


@dataclass(frozen=True)
class MixtureProposal:
    index: int
    family: str
    seed: int
    width: int
    classes: int
    rows: int
    context: int

    def component(self) -> dict[str, Any]:
        if self.family != CORE:
            return copy.deepcopy(_catalog()[self.family])
        entry = copy.deepcopy(_catalog()["graph/source-i2"])
        request = entry["mechanism"]["construction"]["controls"]["request"]
        request["proposals"].update(min_nodes=2, max_nodes=32, filter_unpredictable_graphs=True)
        request["geometry"]["topology"]["nodes"] = 32
        request["geometry"]["calibration_rows"] = self.rows
        entry["production_profile"] = "reconstructed-i2-366-v1"
        entry["adaptations"] = [
            "r0 geometry and RNG",
            "external observed-column categorical conversion",
            "graph acceptance enabled",
            "calibration rows equal requested rows",
        ]
        return entry

    def dataset_request(self, *, fp32: bool = False) -> RunRequest:
        """Bind the scheduled task and source without materializing a table."""
        entry = self.component()
        return dataset_family_request(
            task=p.LinearRecipe(
                version="linear-fp32-v1" if fp32 else "linear-v1",
                task_type="regression"
                if not self.classes
                else "binary"
                if self.classes == 2
                else "multiclass",
                classes=self.classes,
            ),
            shape=p.TabICLShapeOptions(
                min_features=self.width,
                max_features=self.width,
                max_seq_len=self.rows,
                min_train_size=self.context,
                max_train_size=self.context + 1,
            ),
            mechanism=entry["mechanism"],
            seed=self.seed,
            start=self.index,
            count=1,
            causal_limits=p.CausalLimits(**entry["causal_limits"]),
        )

    def raw(self, *, fp32: bool = False) -> p.TrainingTask:
        request = self.dataset_request(fp32=fp32)
        # Extend only immutable cost accounting over this one synchronous draw.
        # Generation, independent reconstruction and all custody checks still run.
        generate = generate_requested_task
        if self.family == CORE:
            generate = scoped_record_costs(generate)
        item = generate(request, self.index)
        if not item.training_eligible:
            raise ValueError("source rejected")
        return item.task


@dataclass(frozen=True)
class TrainingMixture:
    """Prepare a weighted inventory by default, using operator-supplied official arrays.

    Named single-draw profiles retain their original core. Temperature zero
    takes argmax for eligible probability-backed responses. The revised split
    consumes native labels and deterministic, addressed response transforms.
    """

    profile: str = "revised-split"
    seed: int = 366
    rows: int = 1024
    context: int = 614

    temperature: float | None = 0.0
    core: str = "auto"
    feasible_wide: bool = False

    def __post_init__(self) -> None:
        if self.core == "auto":
            core = "official" if self.profile == "revised-split" else "reconstructed"
            object.__setattr__(self, "core", core)
        if type(self.feasible_wide) is not bool or (
            self.feasible_wide and self.profile != "revised-split"
        ):
            raise ValueError("feasible wide selection requires the revised split")
        if self.profile not in (
            "control",
            "control-fp32",
            "reference",
            "compact",
            "diverse",
            "revised-split",
        ) or self.core not in (
            "reconstructed",
            "official",
        ):
            raise ValueError("unknown mixture or core")
        if (
            type(self.seed) is not int
            or self.seed < 0
            or type(self.rows) is not int
            or type(self.context) is not int
            or not 16 <= self.context < self.rows <= 20000
        ):
            raise ValueError("invalid seed or shape")
        if self.temperature is not None and (
            type(self.temperature) not in (int, float)
            or not math.isfinite(self.temperature)
            or not 0 <= self.temperature <= 1
        ):
            raise ValueError("invalid temperature")

        if self.profile == "revised-split" and (
            self.core != "official"
            or (self.seed, self.rows, self.context, self.temperature) != (366, 1024, 614, 0.0)
        ):
            raise ValueError("revised split requires the pinned official core and fixed recipe")

    @property
    def ranking_library_sha256(self) -> str | None:
        """Pinned synthetic feature library for profiles with inventory-level selection."""
        return LIBRARY_SHA256 if self.profile == "revised-split" else None

    def inventory_requests(self, block: int) -> tuple[SplitRequest, ...]:
        """Return the complete upstream schedule, with routing deferred until observation."""
        if self.profile != "revised-split":
            raise ValueError("inventory requests require the revised-split profile")
        return requests(block)

    def ranked_inventory(
        self, block: int, inputs: Mapping[int, Raw], *, library: Path, workers: int = 1
    ) -> SplitInventory:
        """Route and rank one complete block of pinned upstream (features, targets) pairs.

        The caller verifies the upstream archive and address provenance. The recipe
        validates shapes, distinct content, library identity and disjointness.
        """
        return build(
            block,
            self.inventory_requests(block),
            inputs,
            library,
            workers,
            self.feasible_wide,
            self.identity,
        )

    @property
    def identity(self) -> str:
        if self.profile == "revised-split":
            if self.feasible_wide:
                return hashlib.sha256(f"{RECIPE}:first-feasible-wide-v1".encode()).hexdigest()
            return RECIPE
        return hashlib.sha256(
            json.dumps(
                dict(
                    version="mixture367-control-fp32-v1"
                    if self.profile == "control-fp32"
                    else "mixture366-v1",
                    profile=self.profile,
                    weights=self.weights,
                    seed=self.seed,
                    rows=self.rows,
                    context=self.context,
                    temperature=self.temperature,
                    core=self.core,
                ),
                sort_keys=True,
            ).encode()
        ).hexdigest()

    def draw(self, index: int) -> MixtureTable:
        """Generate one r0 proposal. Supply external core arrays through observe instead."""
        proposal = self.proposal(index)
        if proposal.family == CORE and self.core == "official":
            raise ValueError("external core required at this address")
        fp32 = self.profile == "control-fp32"
        task = proposal.raw(fp32=True) if fp32 else proposal.raw()
        arrays = (task.inputs, task.targets, task.scores, task.probabilities)
        if fp32 and any(
            t is not None and t.is_floating_point() and t.numpy().dtype != np.float32
            for t in arrays
        ):
            raise ValueError(f"{proposal.family} did not emit FP32 arrays")
        order = np.concatenate((task.context_indices.numpy(), task.query_indices.numpy()))
        x = task.inputs.numpy()[order]
        if x.shape != (self.rows, proposal.width) or len(task.context_indices) != self.context:
            raise ValueError("unexpected raw dimensions")
        categories = (
            tuple(
                int(np.nanmax(c)) + 1 if f.kind in ("categorical", "ordinal", "binary") else 0
                for f, c in zip(task.feature_schema, x.T, strict=True)
            )
            if task.feature_schema
            else ()
        )
        prob = task.probabilities
        return self.observe(
            index,
            x,
            task.targets.numpy()[order],
            None if prob is None else prob.numpy()[order],
            categories,
        )

    def observe(
        self,
        index: int,
        x: Array,
        y: Array,
        probabilities: Array | None = None,
        categories: tuple[int, ...] = (),
    ) -> MixtureTable:
        proposal = self.proposal(index)
        core = proposal.family == CORE
        if x.ndim != 2 or len(x) != self.rows or not (1 <= x.shape[1] <= proposal.width):
            raise ValueError("mixture input outside shape envelope")
        transform = (
            "unchanged"
            if self.profile in ("control", "control-fp32") or (core and self.core == "official")
            else "core"
            if core
            else "augmented"
        )
        return observe(
            x=x,
            y=y,
            probabilities=probabilities,
            context=self.context,
            categories=categories,
            seed=self.seed,
            index=index,
            classification=bool(proposal.classes),
            class_count=10 if core and self.core == "official" else proposal.classes,
            transform=transform,
            temperature=None if transform == "unchanged" else self.temperature,
            identity=self.identity,
            fp32=self.profile == "control-fp32",
        )

    @property
    def weights(self) -> dict[str, int]:
        if self.profile == "revised-split":
            return dict(zip(FAMILIES, (720, 81, 79, 80, 85, 77, 78), strict=True))
        if self.profile in ("control", "control-fp32"):
            return dict.fromkeys(_catalog(), 1)
        if self.profile == "reference":
            return {CORE: 1}
        if self.profile == "compact":
            return COMPACT.copy()
        if self.profile == "diverse":
            return DIVERSE.copy()
        raise ValueError("unknown mixture")

    def proposal(self, index: int) -> MixtureProposal:
        if type(index) is not int or index < 0:
            raise ValueError("invalid mixture address")
        if self.profile == "revised-split":
            raise ValueError("revised split requires a complete inventory")
        weights = self.weights
        names = [name for name, n in weights.items() for _ in range(n)]
        block, slot = divmod(index // 12, len(names))
        order = np.random.default_rng([self.seed, block, index % 12]).permutation(len(names))
        name = names[int(order[slot])]
        rng = np.random.default_rng([self.seed, index, 366])
        classes = 0 if index % 3 == 0 else int(rng.integers(2, 11))
        return MixtureProposal(
            index, name, self.seed, (8, 16, 32, 64)[index % 4], classes, self.rows, self.context
        )
