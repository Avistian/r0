"""Verify the exact 768-row support screen on both original schedules."""

import argparse
from collections import Counter
from pathlib import Path

from context_study import read
from encoding_study import save
from mixture367 import mixture_schedule as schedules
from mixture367 import modal_reference, tabicl_train
from mixture367.context_screen import screen
from paper_learning import location, name


def audit(root, pool, letter):
    old = read(location(root, name(2500, letter)) / "schedule.json")
    before = read(root / f"representation-{letter}.json")
    if before["training_order"] != tabicl_train.training_order(old["training"]):
        raise ValueError("the prior exposure changed")
    settings = dict(modal_reference.spec(f"v2-2500-{letter}"), support_screen="exact-v1")
    revised = schedules.manifest(pool, settings)
    if any(old[key] != revised[key] for key in ("validation", "test", "balanced_validation")):
        raise ValueError("validation or reserved membership changed")
    causes = Counter()
    changes = Counter()
    for i, (a, b) in enumerate(zip(old["training"], revised["training"], strict=True)):
        if a["block"] not in range(86, 94) or b["block"] not in range(86, 94):
            raise ValueError("held-out table")
        view, _ = tabicl_train.sample(pool, b, 768, 256)
        if screen(
            view.values[:768],
            view.tags[:768],
            view.strings,
            view.context_targets,
            768,
            bool(view.classes),
            aliases=True,
        ):
            raise ValueError("admitted a shortcut")
        if a != b:
            original, _ = tabicl_train.sample(pool, a, 768, 256)
            if (
                a["arm"] != b["arm"]
                or view.task_type != original.task_type
                or len(view.classes) != len(original.classes)
            ):
                raise ValueError("changed task, class count or source arm")
            reason = screen(
                original.values[:768],
                original.tags[:768],
                original.strings,
                original.context_targets,
                768,
                bool(original.classes),
                aliases=True,
            )
            causes[reason or "replacement_sequence"] += 1
            changes[b["arm"]] += 1
        if not (i + 1) % 1000:
            print(f"reviewed={i + 1} changed={sum(changes.values())}", flush=True)
    if {k: v for k, v in causes.items() if k != "replacement_sequence"} != before[
        "aliases_at_768_context_rows"
    ]:
        raise ValueError("unaccounted shortcuts")
    return dict(
        original=schedules.digest(old),
        revised=schedules.digest(revised),
        seed=settings["seed"],
        audited=len(revised["training"]),
        changed_by_source=changes,
        reasons=causes,
        remaining_shortcuts=0,
        matched_holdouts=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--letter", choices=("a", "b"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    save(args.out, audit(args.root, args.pool, args.letter))
