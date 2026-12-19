"""Paired effects of binary tasks and unordered observations with fixed training sources."""

import argparse
from pathlib import Path

import numpy as np
from check_treatments import POLICIES
from compare_reference import estimate, matched, official
from context_study import read
from encoding_study import SLICES, bootstrap, save, skill
from mixture367 import modal_reference, tabicl_panel
from panel_study import development
from paper_learning import SEEDS, location, name, retain
from paper_panels import linked, measure
from paper_transfer import simple_models


def verify(root, letter, policy, source, counts):
    tag = name(policy, letter)
    run = location(root, tag)
    schedule = read(run / "schedule.json")
    observed = read(run / "audit.json")
    expected = counts["inputs"][policy]
    evidence = retain(root, 2500, letter, condition=policy)
    audit = evidence["exposure"]
    base = modal_reference.spec(f"v2-2500-{letter}")
    setting = modal_reference.spec(f"v2-{policy}-{letter}")
    changes = {k: v for k, v in setting.items() if k in ("target_policy", "observation")}
    if (
        setting != {**base, **changes}
        or schedule != {**source, **changes}
        or counts["seed"] != SEEDS[letter]
        or audit["schedule_sha256"] != counts["schedules"][policy]
        or audit["training_order"] != counts["training_order"]
        or audit["typed"]["categorical"] != expected["categorical_tables"]
        or audit["effective_tasks"] != {t: expected[t] for t in tabicl_panel.TASKS}
        or audit["queries"] != expected["queries"]
        or audit["context_rows"] != expected["context_rows"]
        or (policy != "2500" and observed["training_views"] != expected)
    ):
        raise ValueError(f"{tag} has unmatched training exposures")
    return evidence


def learn(root, letter):
    counts = read(root / f"treatments-{letter}.json")
    source = read(location(root, name(2500, letter)) / "schedule.json")
    runs = {p: verify(root, letter, p, source, counts) for p in POLICIES}
    if (
        len({r["initial"] for r in runs.values()}) != 1
        or len({r["weights"] for r in runs.values()}) != len(POLICIES)
        or any(
            x["exposure"]["steps_with_task"] != runs["2500"]["exposure"]["steps_with_task"]
            for x in runs.values()
        )
    ):
        raise ValueError("the arms did not start or train as planned")
    # Keep one copy of the large exposure report, which is independently replayed above.
    for r in runs.values():
        exposure = r.pop("exposure")
        r["training_order"] = exposure["training_order"]
        r["schedule"] = exposure["schedule_sha256"]
    return dict(seed=counts["seed"], diagnostic_only=True, runs=runs)


def effects(controls, data):
    def contrast(x):
        result = estimate(controls, x, by_task=True)
        # Within-slice means weight datasets equally, without changing the primary task weights.
        slices = {}
        for label, mask in SLICES.items():
            idx = [j for j, c in enumerate(controls) if mask(c)]
            slices[label] = dict(tables=len(idx), per_seed=x[:, idx].mean(1).tolist())
        return dict(**result, slices=slices)

    base, binary, cat, both = [data[k] for k in POLICIES]
    return dict(
        binary_only=contrast(binary - base),
        categorical_only=contrast(cat - base),
        both=contrast(both - base),
        binary_mean_effect=contrast((binary - base + both - cat) / 2),
        categorical_mean_effect=contrast((cat - base + both - binary) / 2),
        interaction=contrast((both - cat) - (binary - base)),
    )


def compare(root, reference):
    controls = reference["rows"]
    ref, raw, meta = official(root / "official" / "single", reference)
    checks = simple_models(root / "paper-controls.json", reference["panel_sha256"], ref)
    checks["released"] = ref
    checks["tree"] = [dict(c, error=c["boosted_tree"]) for c in controls]
    scores = {}
    files = {}
    seeds = [read(root / f"treatment-learning-{k}.json") for k in SEEDS]
    data = {}
    for p in POLICIES:
        samples = []
        for (letter, seed), study in zip(SEEDS.items(), seeds, strict=True):
            tag = name(p, letter)
            run = study["runs"][p]
            rows, info = matched(root, tag, reference, raw)
            if (
                study["seed"] != seed
                or info["weights"] != run["weights"]
                or info["schedule"] != run["schedule"]
                or not study["diagnostic_only"]
                or reference["frozen_primary"] is not None
            ):
                raise ValueError(f"unmatched development weights or training run for {tag}")
            samples.append(skill(rows, "dev", controls))
            scores[tag] = development(rows, controls)
            files[tag] = info["report_sha256"]
        data[p] = np.stack(samples)
    gaps = {}
    for label, rows in checks.items():
        scores[label] = development(rows, controls)
        value = skill(rows, "dev", controls)
        gaps[label] = {p: estimate(ref, data[p] - value) for p in POLICIES}
    return dict(
        diagnostic_only=True,
        frozen_primary=None,
        split="development",
        panel_sha256=reference["panel_sha256"],
        queries=sum(r["queries"] for r in ref),
        seeds=list(SEEDS.values()),
        scores=scores,
        reports={"released": meta["sha256"], **files},
        effects=effects(controls, data),
        gaps=gaps,
    )


def mechanisms(root):
    anchor = None
    results = {}
    scores = {p: [] for p in POLICIES}
    for letter, seed in SEEDS.items():
        study = read(root / f"treatment-learning-{letter}.json")
        if seed != study["seed"]:
            raise ValueError("wrong seed")
        for p in POLICIES:
            tag = name(p, letter)
            data = read(root / f"{tag}-panel.json")
            rows = linked(data, study["runs"][p]["weights"], "panel", anchor)
            if anchor is None:
                anchor = data
            values = tabicl_panel.summarize(rows)
            scores[p].append(measure(rows, "loss"))
            results[tag] = dict(
                label_wins=sum(r["loss"] < r["shuffled"] for r in rows),
                **{k: values[k] for k in ("macro", "task", "family")},
            )
    return dict(
        diagnostic_only=True,
        seeds=list(SEEDS.values()),
        panel_sha256=anchor["panel_sha256"],
        results=results,
        changes={
            p: bootstrap(anchor["rows"], np.stack(v) - np.stack(scores["2500"]), "panel")
            for p, v in scores.items()
            if p != "2500"
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--learning", choices=SEEDS)
    choice.add_argument("--reference", type=Path)
    choice.add_argument("--panel", action="store_true")
    args = parser.parse_args()
    if args.learning:
        result = learn(args.root, args.learning)
    elif args.reference:
        result = compare(args.root, read(args.reference))
    else:
        result = mechanisms(args.root)
    save(args.out, result)
