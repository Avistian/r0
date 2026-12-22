"""Evaluate the actual preceding segment before reserving another worker."""

from dataclasses import asdict
from statistics import fmean

import torch
from graph_supply import (
    deferred,
    forest,
    graph,
    session_inventory,
    stability,
    stage_checkpoint,
)

from . import forecast

PARITY = {
    "local-parity": "5a61d197643395a0188b1eef5894b4dab904c9b27f5624bd0788425fb9a1f84f",
    "campaign-parity": "adf1ba38f9fc2070d35b133dde9eaf03661a06182495b392f785dc5f26b4335a",
}


def parity():
    """Frozen implementation parity only. A changed sampling law has separate exposure counts."""
    if graph.VERSION != "graph-scm-fp32-4096-v7" or forest.VERSION != "graph-supply-oob-fp32-v2":
        return False
    return all(
        float(r["max_ks"]) < 0.02
        and float(r["max_target_ks"]) < 0.02
        and float(r["max_class_gap"]) <= 0.01
        and r["baseline_pass"] == r["candidate_pass"]
        and not any(int(r[k]) for k in ("failed", "incomplete", "flips"))
        for file, seal in PARITY.items()
        for r in forecast._read(f"graph-supply/{file}.csv", seal)
    )


def restore(stage_root, recipe, stage, expected):
    """Actually deserialize both specialists and optimizer states into fresh CPU instances."""
    plans, windows = recipe.create(stage, recipe.inventory(stage), torch.device("cpu"))
    inv = recipe.stages[stage]
    for head, config in plans.items():
        plans[head] = dict(
            inv.bind(config),
            validation_panel=deferred.VERSION,
            allocation=session_inventory.allocation_key(recipe.Layout()),
        )
    cursor, journal = stage_checkpoint.restore_pair(stage_root, windows, plans, previous=False)
    inv.check_progress(cursor, windows)
    for window in windows.values():
        if not window.step or not window.trainer.optimizer.state:
            raise ValueError("missing optimizer state on local restart")
    return cursor == expected and journal["prepared_tables"] == expected


def _skills(probe):
    raw = probe["scores"]
    return dict(
        classification=fmean((raw["binary"], raw["multiclass"])), regression=raw["regression"]
    )


def require(stage, audit, review, *, resume, price, remaining):
    """Use complete prior-stage scores for a transfer and fresh hardware checks on every call."""
    hw = audit["hardware"]
    probes = review["synthetic"]
    gain = 0.0
    if "final" in review:
        entry = review["history"][0]["entry"]["full_length_relative_loss"]
        gain = entry - review["final"]["result"]["full_length_relative_loss"]
    proof = stability.Evidence(
        wait=hw["wait_fraction"],
        short_wait=audit["short_wait"],
        compute_mfu=hw["compute_mfu"],
        peak_gib=hw["max_allocated_gib"],
        resume_ok=resume,
        parity=parity(),
        cost=float(price),
        remaining=float(remaining),
        baseline=_skills(probes[0]),
        current=_skills(probes[-1]),
        long_gain=gain,
    )
    failed = stability.blockers(stage, proof)
    if not 0.30 <= hw["active_mfu"] <= 1:
        failed.append("active_mfu")
    if failed:
        raise stability.Stop("production continuation blocked by " + ", ".join(failed))
    return asdict(proof)


def totals(previous, audit, through):
    counts = audit["counts"]
    segment = dict(
        tables=audit["end"] - audit["start"],
        graphs=counts["fits"],
        extra_draws=counts["additional"],
        equal=counts["equal"],
        refusals=audit["refusals"],
        exact=audit["exact"],
    )
    if previous is not None:
        segment = {k: previous[k] + v for k, v in segment.items()}
    if (
        segment["tables"] != through
        or sum(segment[k] for k in ("graphs", "extra_draws", "equal")) != through
    ):
        raise ValueError("unreconciled input counts")
    return segment


def display(audit, summary, total):
    hw = audit["hardware"]
    print(
        f"stage=audit phase={audit['stage']} processed_tables={summary['tables']}/{total} "
        f"distinct_graphs={summary['graphs']} extra_draws={summary['extra_draws']} "
        f"equal={summary['equal']} exact_60k_512={summary['exact']} "
        f"refused={summary['refusals']} learner_mfu_pct={100 * hw['active_mfu']:.3f} "
        f"wait_pct={100 * hw['wait_fraction']:.2f} peak_gib={hw['max_allocated_gib']:.2f}",
        flush=True,
    )
