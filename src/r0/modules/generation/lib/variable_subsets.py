"""Bounded variable-subset proposals with explicit graph constraints and probe custody."""

import json
from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np

from r0.modules import priors as p
from r0.modules.generation.lib.learning_curves import probe_learning_curve
from r0.modules.generation.lib.solvability_records import SolvabilitySelectionPlan
from r0.modules.generation.lib.solvability_selection import select_solvability_reports
from r0.modules.priors.lib.representatives import record_fingerprint

References = tuple[tuple[int, int], ...]


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


@dataclass(frozen=True, slots=True)
class VariableSubsetPlan:
    mode: str
    draws: int
    max_graph_hops: int | None
    calibration_rows: int
    calibration_context_rows: int
    solvability: SolvabilitySelectionPlan | None
    version: str = "variable-subset-policy-r0-v1"

    def __post_init__(self) -> None:
        if (
            self.version != "variable-subset-policy-r0-v1"
            or self.mode not in ("random", "graph-aware", "solvability-aware")
            or type(self.draws) is not int
            or not 1 <= self.draws <= 32
            or type(self.calibration_rows) is not int
            or not 16 <= self.calibration_rows <= 1024
            or type(self.calibration_context_rows) is not int
            or not 1 <= self.calibration_context_rows < self.calibration_rows
            or self.max_graph_hops is not None
            and (type(self.max_graph_hops) is not int or not 0 <= self.max_graph_hops <= 64)
            or self.mode == "graph-aware"
            and self.max_graph_hops is None
            or self.mode == "random"
            and self.max_graph_hops is not None
            or self.mode == "solvability-aware"
            and (
                type(self.solvability) is not SolvabilitySelectionPlan
                or self.solvability.draws != self.draws
            )
            or self.mode != "solvability-aware"
            and self.solvability is not None
        ):
            raise ValueError("variable subsets require explicit bounded policy controls")


@dataclass(frozen=True, slots=True)
class VariableSubsetCandidate:
    index: int
    references: References
    graph_distances: tuple[int | None, ...]
    status: str
    reason: str | None
    recipe_identity: str | None
    probe_json: str | None


@dataclass(frozen=True, slots=True)
class VariableSubsetSelection:
    source_identity: str
    plan: VariableSubsetPlan
    seed: int
    calibration_seed: int
    candidates: tuple[VariableSubsetCandidate, ...]
    selected_indices: tuple[int, ...]
    unfilled: int
    solvability_json: str | None
    costs: tuple[tuple[str, int], ...]
    version: str = "variable-subset-selection-r0-v1"

    def selected_recipes(
        self, source: p.FunctionalCausalRecipe
    ) -> tuple[p.FunctionalCausalRecipe, ...]:
        if record_fingerprint(asdict(source)) != self.source_identity:
            raise ValueError("variable selection source identity differs")
        return tuple(_recipe(source, self.candidates[i].references) for i in self.selected_indices)


def _recipe(source: p.FunctionalCausalRecipe, refs: References) -> p.FunctionalCausalRecipe:
    width = len(refs)
    task = replace(source.task, features=width, signal_features=width, active_features=width)
    return replace(source, task=task, observed=refs)


def _distances(source: p.FunctionalCausalRecipe) -> tuple[int | None, ...]:
    neighbors: list[set[int]] = [set() for _ in source.nodes]
    for child, node in enumerate(source.nodes):
        for parent in node.parents:
            neighbors[child].add(parent)
            neighbors[parent].add(child)
    distances: list[int | None] = [None] * len(source.nodes)
    frontier = {i for i, _ in source.target}
    depth = 0
    while frontier:
        following: set[int] = set()
        for node in frontier:
            distances[node] = depth
        for node in frontier:
            following.update(n for n in neighbors[node] if distances[n] is None)
        frontier = following
        depth += 1
    return tuple(distances)


def select_variable_subsets(
    source: p.FunctionalCausalRecipe,
    candidates: tuple[References, ...],
    plan: VariableSubsetPlan,
    *,
    seed: int,
) -> VariableSubsetSelection:
    """Select authored readout subsets using topology or independent synthetic context probes.

    No episode is supplied. Every probe uses an independent calibration episode;
    returned recipes retain the caller's original task geometry and split.
    """
    if (
        type(source) is not p.FunctionalCausalRecipe
        or type(plan) is not VariableSubsetPlan
        or type(candidates) is not tuple
        or not 1 <= len(candidates) <= 32
        or type(seed) is not int
        or not 0 <= seed < 2**63
        or any(
            type(refs) is not tuple
            or not 1 <= len(refs) <= 64
            or any(
                type(ref) is not tuple or len(ref) != 2 or any(type(v) is not int for v in ref)
                for ref in refs
            )
            for refs in candidates
        )
    ):
        raise ValueError(
            "variable proposals require bounded functional source and exact references"
        )
    admission = source.admit(evaluation_rows=plan.calibration_rows)
    if admission["parameters"] > 1_000_000:
        raise ValueError("variable source parameter budget exceeded before probing")
    widths = sum(node.function.output_width for node in source.nodes)
    if widths * plan.calibration_rows * len(candidates) > 2_000_000:
        raise ValueError("variable candidate state budget exceeded before probing")
    if plan.solvability is not None:
        protocol = plan.solvability.protocol
        fit_rows = len(candidates) * protocol.repeats * sum(protocol.train_sizes)
        if fit_rows > 65536 or fit_rows * max(map(len, candidates)) > 2_000_000:
            raise ValueError("variable candidate learner budget exceeded before probing")
    source_identity = record_fingerprint(asdict(source))
    calibration_seed = int(record_fingerprint(("variable-calibration-r0-v1", seed)), 16) % 2**63
    distances = _distances(source)
    records: list[VariableSubsetCandidate] = []
    reports: list[dict[str, Any]] = []
    eligible: list[int] = []
    for index, refs in enumerate(candidates):
        reason = None
        ds: tuple[int | None, ...] = ()
        recipe = None
        try:
            if len(set(refs)) != len(refs):
                raise ValueError("duplicate variable references")
            recipe = _recipe(source, refs)
            ds = tuple(distances[i] for i, _ in refs)
            if plan.max_graph_hops is not None and any(
                d is None or d > plan.max_graph_hops for d in ds
            ):
                raise ValueError("outside declared undirected target-hop constraint")
        except ValueError as exc:
            reason = str(exc)
        if reason is not None:
            records.append(VariableSubsetCandidate(index, refs, ds, "refused", reason, None, None))
            continue
        assert recipe is not None
        report = None
        if plan.solvability is not None:
            calibration = replace(
                recipe,
                task=replace(
                    recipe.task,
                    rows=plan.calibration_rows,
                    context_rows=plan.calibration_context_rows,
                    split=0,
                ),
            )
            try:
                task = p.generate_task(calibration, seed=calibration_seed, task_id=0)
                report = probe_learning_curve(task, plan.solvability.protocol)
            except (ValueError, FloatingPointError, RuntimeError) as exc:
                records.append(
                    VariableSubsetCandidate(
                        index,
                        refs,
                        ds,
                        "probe-failed",
                        f"{type(exc).__name__}: {exc}",
                        record_fingerprint(asdict(recipe)),
                        None,
                    )
                )
                continue
            reports.append(report)
        eligible.append(index)
        records.append(
            VariableSubsetCandidate(
                index,
                refs,
                ds,
                "probed" if report is not None else "eligible",
                None,
                record_fingerprint(asdict(recipe)),
                None if report is None else _json(report),
            )
        )
    selection_json = None
    if plan.solvability is not None and reports:
        selection = select_solvability_reports(
            tuple(reports),
            tuple(f"subset-{i}" for i in eligible),
            plan.solvability,
            seed=seed,
        )
        selected = tuple(eligible[i] for i in selection.selected_indices)
        selection_json = _json(asdict(selection))
    elif plan.solvability is not None:
        selected = ()
    else:
        rng = np.random.default_rng(np.random.SeedSequence([seed, 0x565352]))
        selected = tuple(int(i) for i in rng.permutation(eligible)[: plan.draws])
    return VariableSubsetSelection(
        source_identity,
        plan,
        seed,
        calibration_seed,
        tuple(records),
        selected,
        plan.draws - len(selected),
        selection_json,
        (
            ("requested_candidates", len(candidates)),
            ("probed_candidates", len(reports)),
            ("state_cells_upper_bound", widths * plan.calibration_rows * len(candidates)),
        ),
    )


def verify_variable_subset_selection(
    receipt: dict[str, Any],
    source: p.FunctionalCausalRecipe,
    candidates: tuple[References, ...],
    plan: VariableSubsetPlan,
    *,
    seed: int,
) -> VariableSubsetSelection:
    """Explicit bounded recomputation, including learner fits for solvability mode."""
    if type(receipt) is not dict or len(_json(receipt)) > 8 * 1024**2:
        raise ValueError("variable selection receipt must be a bounded object")
    expected = select_variable_subsets(source, candidates, plan, seed=seed)
    if _json(receipt) != _json(asdict(expected)):
        raise ValueError("variable selection receipt differs from replay")
    return expected
