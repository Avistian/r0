"""Explicit finite-pool Gaussian-logit categorical selection from public curve reports."""

from typing import Any

import numpy as np

from r0.modules.generation.lib.solvability_probe_reports import read_probe
from r0.modules.generation.lib.solvability_records import (
    SolvabilityDraw,
    SolvabilitySelection,
    SolvabilitySelectionPlan,
)

_CATEGORIES = ("low", "moderate", "high")


def select_solvability_reports(
    reports: tuple[dict[str, Any], ...],
    candidate_ids: tuple[str, ...],
    plan: SolvabilitySelectionPlan,
    *,
    seed: int,
) -> SolvabilitySelection:
    """Use complete selected-budget curve repeats; no tasks or query tensors accepted.

    Draw categories independently of pool availability. Draw a member uniformly
    without replacement in the requested category, or retain an unfilled draw.
    No retries, probability renormalization over present categories, or new probes.
    """
    if (
        type(plan) is not SolvabilitySelectionPlan
        or type(reports) is not tuple
        or not 1 <= len(reports) <= 64
        or any(type(r) is not dict for r in reports)
        or type(candidate_ids) is not tuple
        or len(candidate_ids) != len(reports)
        or any(type(i) is not str or not 1 <= len(i) <= 128 for i in candidate_ids)
        or len(set(candidate_ids)) != len(candidate_ids)
        or type(seed) is not int
        or not 0 <= seed < 2**63
    ):
        raise ValueError("solvability reports require bounded candidate identities and seed")
    probes = tuple(read_probe(r, i, plan) for r, i in zip(reports, candidate_ids, strict=True))
    law_rng = np.random.default_rng(np.random.SeedSequence([seed, 0x534F4C]))
    logits = law_rng.normal(plan.logit_means, plan.logit_scales)
    with np.errstate(over="ignore", invalid="ignore"):
        centered = logits - logits.max()
    if not np.isfinite(logits).all() or not np.isfinite(centered).all():
        raise ValueError("nonfinite Gaussian mixture logits; no clipping or retry")
    probabilities = np.exp(centered)
    probabilities /= probabilities.sum()
    category_rng = np.random.default_rng(np.random.SeedSequence([seed, 0x534F43]))
    categories = category_rng.choice(3, size=plan.draws, p=probabilities)
    member_rng = np.random.default_rng(np.random.SeedSequence([seed, 0x534F4D]))
    pools = {c: [i for i, p in enumerate(probes) if p.category == c] for c in _CATEGORIES}
    draws: list[SolvabilityDraw] = []
    selected: list[int] = []
    for number, slot in enumerate(categories):
        category = _CATEGORIES[int(slot)]
        pool = pools[category]
        if not pool:
            draws.append(SolvabilityDraw(number, category, "unfilled-category", None, None))
            continue
        index = pool.pop(int(member_rng.integers(len(pool))))
        draws.append(SolvabilityDraw(number, category, "selected", index, candidate_ids[index]))
        selected.append(index)
    return SolvabilitySelection(
        plan,
        seed,
        probes,
        tuple(map(float, logits)),
        tuple(map(float, probabilities)),
        tuple(draws),
        tuple(selected),
        "complete" if len(selected) == plan.draws else "partial",
    )


def solvability_selection_from_dict(
    data: dict[str, Any], reports: tuple[dict[str, Any], ...], candidate_ids: tuple[str, ...]
) -> SolvabilitySelection:
    """Reconstruct all Gaussian/category/member draws and score classifications."""
    import json
    from dataclasses import asdict

    from r0.modules.generation.lib.learning_curves import LearningCurveProtocol

    if type(data) is not dict or type(data.get("plan")) is not dict:
        raise ValueError("solvability receipt requires explicit JSON controls")
    controls = dict(data["plan"])
    protocol = dict(controls["protocol"])
    protocol["train_sizes"] = tuple(protocol["train_sizes"])
    controls["protocol"] = LearningCurveProtocol(**protocol)
    for key in ("cutoffs", "logit_means", "logit_scales"):
        controls[key] = tuple(controls[key])
    expected = select_solvability_reports(
        reports, candidate_ids, SolvabilitySelectionPlan(**controls), seed=data["seed"]
    )
    saved = json.dumps(data, sort_keys=True, allow_nan=False)
    if len(saved) > 8 * 1024**2 or saved != json.dumps(
        asdict(expected), sort_keys=True, allow_nan=False
    ):
        raise ValueError("solvability receipt differs from retained reports or draws")
    return expected
