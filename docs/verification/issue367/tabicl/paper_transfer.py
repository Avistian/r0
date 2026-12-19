"""Pair each fresh run with its own initial weights and the same released-model queries."""

import argparse
from pathlib import Path

import numpy as np
from compare_reference import digest, estimate, matched, official
from context_study import read
from encoding_study import breakdown, save, skill
from panel_study import development
from paper_learning import PILOT, SEEDS, name


def simple_models(path, panel, ref):
    baseline = read(path)
    if (
        baseline["panel_sha256"] != panel
        or baseline["split"] != "development"
        or not baseline["diagnostic_only"]
        or baseline["protocol"] != "linear-v1-uniform-5nn-v1"
    ):
        raise ValueError("the local context-only baseline protocol differs")
    for r, other in zip(ref, baseline["rows"], strict=True):
        if any(
            r[k] != other[k] for k in ("did", "task", "source_sha256", "split_sha256", "queries")
        ):
            raise ValueError("different baseline queries")
    return {
        key: [dict(row, error=row[key]) for row in baseline["rows"]] for key in ("linear", "knn")
    }


def short_report(rows, controls):
    result = breakdown(rows, controls)
    for task in result["task"]:
        result["slices"].pop(task)
    result["slices"] = {
        label: {k: entry[k] for k in ("tables", "wins_simple", "wins_tree", "skill")}
        for label, entry in result["slices"].items()
    }
    return result


def compare(root, reference, learning, steps):
    if reference["frozen_primary"] is not None or not learning["diagnostic_only"]:
        raise ValueError("use only the development diagnostics")
    controls = reference["rows"]
    ref, raw, meta = official(root / "official" / "single", reference)
    tree = [dict(c, error=c["boosted_tree"]) for c in controls]
    constant = [dict(c, error=c["simple"]) for c in controls]
    summary = {"released": short_report(ref, controls), "tree": development(tree, controls)}
    cases = {"released": ref, "tree": tree, "constant": constant}
    path = root / "paper-controls.json"
    other = simple_models(path, reference["panel_sha256"], ref)
    for key, rows in other.items():
        cases[key] = rows
        summary[key] = development(rows, controls)
    reports = {"released": meta["sha256"]}
    runs = learning["runs"]
    previous = 896 if steps == 2500 else None
    for letter in SEEDS:
        target = runs[name(steps, letter)]
        starts = name(0, letter)
        selected = [starts, name(steps, letter)]
        if previous is not None:
            selected.append(name(previous, letter))
            selected.append(name("snapshot", letter))
        elif letter == "a":
            selected.append(PILOT)
        for tag in selected:
            rows, evidence = matched(root, tag, reference, raw)
            if tag == starts:
                if evidence["weights"] != target["initial"]:
                    raise ValueError("step zero did not come from this seed")
            elif tag == name("snapshot", letter):
                if (
                    evidence["weights"] != target["snapshot"]["weights"]
                    or evidence["schedule"] != target["exposure"]["schedule_sha256"]
                    or target["snapshot"]["step"] != 896
                ):
                    raise ValueError("wrong intermediate weights")
            else:
                run = runs[tag]
                if (
                    evidence["weights"] != run["weights"]
                    or evidence["schedule"] != run["exposure"]["schedule_sha256"]
                    or run["initial"] != target["initial"]
                ):
                    raise ValueError("development report is from another training run")
            cases[tag] = rows
            reports[tag] = evidence["report_sha256"]
            summary[tag] = short_report(rows, controls)
            if summary[tag]["queries"] != summary["released"]["queries"]:
                raise ValueError("incomplete development panel")
    values = {tag: skill(rows, "dev", controls) for tag, rows in cases.items()}

    def delta(base, end=steps):
        paired = np.stack(
            [
                values[name(end, k)] - values[base if base in values else name(base, k)]
                for k in SEEDS
            ]
        )
        return estimate(ref, paired)

    contrasts = {
        "gain_from_step_zero": delta(0),
        "gain_over_constant": delta("constant"),
        "gain_over_tree": delta("tree"),
        "gain_over_release": delta("released"),
        "gain_over_linear": delta("linear"),
        "gain_over_knn": delta("knn"),
    }
    if previous:
        contrasts["gain_over_shorter"] = delta(previous)
        contrasts["gain_since_snapshot"] = delta("snapshot")
        contrasts["snapshot_gain_over_shorter"] = delta(previous, end="snapshot")
    else:
        contrasts["seed_a_gain_over_pilot"] = estimate(
            ref, (values[name(steps, "a")] - values[PILOT])[None, :]
        )
    return dict(
        split="development",
        diagnostic_only=True,
        frozen_primary=None,
        steps=steps,
        seeds=list(SEEDS.values()),
        panel_sha256=reference["panel_sha256"],
        controls_sha256=digest(path),
        reports=reports,
        scores=summary,
        comparisons=contrasts,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--learning", type=Path, required=True)
    parser.add_argument("--steps", type=int, choices=(896, 2500), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    save(args.out, compare(args.root, read(args.reference), read(args.learning), args.steps))
