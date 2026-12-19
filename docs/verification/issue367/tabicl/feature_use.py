"""Evaluate the use of categorical inputs and extra labeled rows on local development data."""

import argparse
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from check_released_panels import frozen
from compare_reference import IDENTITY, digest, official
from context_study import SEEDS, TASKS, read
from encoding_study import save, skill
from mixture367 import blend_schedule, tabicl_transfer, training_windows
from mixture367 import tabicl_queries as queries
from mixture367.evaluate_arena import PANEL
from official_reference import no_network
from retention_transfer import inputs
from score_graphs import checkpoint

from r0.modules import comparison, model

FAMILIES = ("released", "paper-v2-10000", "paper-v2-typed")
MODES = ("categories", "context")
EXPECTED = {
    "categories": (dict(binary=20, multiclass=6, regression=7), 28872),
    "context": (dict(binary=20, multiclass=2, regression=7), 29696),
}


def eligible(view):
    return dict(
        categories=any(f.kind == "categorical" for f in view.features),
        context=view.context_count == 3072,
    )


def permute(view, index):
    """Move the entire categorical tuple, preserving both the numeric cells and query IDs."""
    categorical = {i for i, f in enumerate(view.features) if f.kind == "categorical"}
    if not categorical:
        return view
    order = np.random.default_rng([36769, index]).permutation(len(view.queries))
    rows = []
    for row, source in zip(view.queries, order, strict=True):
        incoming = view.queries[source].values
        values = tuple(incoming[i] if i in categorical else v for i, v in enumerate(row.values))
        rows.append(replace(row, values=values))
    return replace(view, queries=tuple(rows))


def reduce_context(view):
    """Keep the original order in the first of four context partitions."""
    if view.context_count != 3072:
        return view
    ids = training_windows.partition(view.context_targets, view.classes)[0]
    labels = tuple(view.context_targets[j] for j in ids)
    if len(labels) != 768 or (view.classes and set(labels) != set(view.classes)):
        raise ValueError("unmatched context vocabulary")
    return replace(view, context=tuple(view.context[j] for j in ids), context_targets=labels)


def summary(tasks, values):
    """One vote per eligible dataset. Draw within each task, keeping seeds paired."""
    if (
        values.ndim != 2
        or values.shape[0] not in (1, 2)
        or values.shape[1] != len(tasks)
        or set(tasks) != set(TASKS)
        or not np.isfinite(values).all()
    ):
        raise ValueError("expected matched dataset scores")
    rng = np.random.default_rng(36770)
    samples = np.zeros(10000)
    by_task = {}
    for task in TASKS:
        ids = [i for i, t in enumerate(tasks) if t == task]
        subset = values[:, ids]
        by_task[task] = subset.mean(1).tolist()
        draws = rng.integers(len(ids), size=(len(samples), len(ids)))
        samples += subset.mean(0)[draws].sum(1) / len(tasks)
    return dict(
        datasets=len(tasks),
        mean=float(values.mean()),
        per_seed=values.mean(1).tolist(),
        task=by_task,
        interval=np.quantile(samples, (0.025, 0.975)).tolist(),
        positive_per_seed=(values > 0).sum(1).tolist(),
        positive_all=int((values > 0).all(0).sum()),
    )


def control(root, label):
    fingerprint, run = checkpoint(root, label)
    if run is None:
        _, report, _, saved, marker = inputs(root, "released")
        source = marker["control"]
    else:
        path = root / f"{label}-dev.json"
        report = read(path)
        source = digest(path)
        if (
            report["fingerprint"] != fingerprint
            or report["spec"] != run["spec"]
            or report["schedule_sha256"] != run["schedule"]
            or report.get("step", 10000) != 10000
            or report["extensions"]
            or report["split"] != "development"
            or report["diagnostic_only"] is not True
        ):
            raise ValueError("mismatched training export")
        meta = {k: report[k] for k in ("spec", "fingerprint", "schedule_sha256", "extensions")}
        saved = queries.read(root / f"{label}-private.json", meta, report["private_sha256"])
    marker = dict(
        split="development",
        diagnostic_only=True,
        predictor=label,
        fingerprint=fingerprint,
        control=source,
        transformations="categorical-permutation-36769-first-window-36724",
    )
    return marker, report["rows"], saved


def predictor(root, run, marker):
    if marker["predictor"] == "released":
        if run is not None:
            raise ValueError("unexpected training folder")
        net, actual = frozen(root)
    else:
        if run is None:
            raise ValueError("missing training folder")
        net, _, meta = tabicl_transfer.load_run(run)
        actual = meta["fingerprint"]
    if actual != marker["fingerprint"] or actual != model.weight_fingerprint(net):
        raise ValueError("unmatched predictor")
    return net.eval()


def private_path(root, label, mode):
    return root / f"feature-{label}-{mode}.private.json"


def replay(table, expected, record):
    if queries.dataset(table, None, saved=record)[0] != expected:
        raise ValueError("original score does not replay")


@torch.inference_mode()
def measure(root, tables, run, label):
    marker, original, records = control(root, label)
    net = predictor(root, run, marker)
    predictions = {k: [] for k in MODES}
    panel = comparison.arena_panel(PANEL)
    for i, (spec, before, previous) in enumerate(zip(panel, original, records, strict=True)):
        table = comparison.arena_table(tables, spec)
        replay(table, before, previous)
        view = table.episode.predictor_view()
        for mode, changed in (("categories", permute(view, i)), ("context", reduce_context(view))):
            if (changed is not view) != eligible(view)[mode]:
                raise ValueError("unexpected intervention")
            item = previous
            if changed is not view:
                item = {k: previous[k] for k in IDENTITY}
                item.update(queries.predict(net, changed))
                queries.dataset(table, None, saved=item)
            predictions[mode].append(item)
        print(f"development={i + 1}/48 model={label}", flush=True)
    if model.weight_fingerprint(net) != marker["fingerprint"] or len(records) != 48:
        raise ValueError("incomplete or altered predictor")
    hashes = {
        mode: queries.write(private_path(root, label, mode), dict(marker, mode=mode), rows)
        for mode, rows in predictions.items()
    }
    save(root / f"feature-{label}.json", dict(**marker, private=hashes))


def bundle(root, label):
    marker, original, records = control(root, label)
    path = root / f"feature-{label}.json"
    report = read(path)
    if report != dict(**marker, private=report["private"]) or set(report["private"]) != set(MODES):
        raise ValueError("changed control marker")
    changed = {}
    for mode in MODES:
        changed[mode] = queries.read(
            private_path(root, label, mode), dict(marker, mode=mode), report["private"][mode]
        )
        if len(changed[mode]) != 48:
            raise ValueError("incomplete local analysis")
    if len(original) != 48 or len(records) != 48:
        raise ValueError("incomplete controls")
    return dict(original=original, records=records, changed=changed, receipt=digest(path))


def select(rows, mode, mask):
    tasks = [row["task"] for row in rows]
    if len(tasks) != 48 or len(mask) != len(tasks):
        raise ValueError("expected all development datasets")
    picked = [task for i, task in enumerate(tasks) if mask[i]]
    if (Counter(picked), sum(r["queries"] for i, r in enumerate(rows) if mask[i])) != EXPECTED[
        mode
    ]:
        raise ValueError("unexpected development subset")
    return picked


def contrast(scores, mask, mode, families, tasks):
    out = {}
    deltas = {}
    for family, members in families.items():
        before = np.stack([scores[name]["original"] for name in members])[:, mask]
        after = np.stack([scores[name][mode] for name in members])[:, mask]
        deltas[family] = before - after
        out[family] = dict(
            original=before.mean(1).tolist(),
            changed=after.mean(1).tolist(),
            drop=summary(tasks, before - after),
        )
    pairs = {}
    for label, delta in deltas.items():
        if label == "paper-v2-10000":
            continue
        pairs[label] = summary(tasks, delta - deltas["paper-v2-10000"])
    return dict(predictors=out, difference_in_drop_against_control=pairs)


def predictor_families(*, include_typed=False, include_matched=False):
    """Keep the original contrasts and require complete pairs for the mixed draws."""
    names = FAMILIES[1:] if include_typed or include_matched else FAMILIES[1:2]
    if include_matched:
        names += tuple(f"paper-v2-{mix}" for mix in blend_schedule.VERSIONS)
    return {
        "released": ["released"],
        **{name: [f"{name}-{letter}" for letter in SEEDS] for name in names},
    }


def compare(root, tables, reference, include_typed, include_matched=False):
    if reference["frozen_primary"] is not None:
        raise ValueError("development use only")
    _, raw, _ = official(root / "official/single", reference)
    families = predictor_families(include_typed=include_typed, include_matched=include_matched)
    data = {n: bundle(root, n) for names in families.values() for n in names}
    rows = {name: {k: [] for k in MODES} for name in data}
    masks = {k: [] for k in MODES}
    panel = comparison.arena_panel(PANEL)
    for i, (spec, anchor) in enumerate(zip(panel, raw, strict=True)):
        table = comparison.arena_table(tables, spec)
        flags = eligible(table.episode.predictor_view())
        for mode in MODES:
            masks[mode].append(flags[mode])
        for name, result in data.items():
            previous = result["records"][i]
            if any(previous[k] != anchor[k] for k in IDENTITY):
                raise ValueError("unmatched real queries")
            replay(table, result["original"][i], previous)
            for mode in MODES:
                item = result["changed"][mode][i]
                if not flags[mode] and item != previous:
                    raise ValueError("unaffected queries changed")
                row, _ = queries.dataset(table, None, saved=item)
                rows[name][mode].append(row)
        if (i + 1) % 8 == 0:
            print(f"replayed={i + 1}/48", flush=True)
    scores = {
        name: {
            k: skill(r, "dev", reference["rows"])
            for k, r in dict(original=result["original"], **rows[name]).items()
        }
        for name, result in data.items()
    }
    results = {}
    for mode, mask in masks.items():
        tasks = select(data["released"]["original"], mode, mask)
        results[mode] = contrast(scores, mask, mode, families, tasks)
    return dict(
        diagnostic_only=True,
        split="development",
        reports={k: v["receipt"] for k, v in data.items()},
        panel_sha256=reference["panel_sha256"],
        **results,
    )


if __name__ == "__main__":
    sys.addaudithook(no_network)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--label")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--include-typed", action="store_true")
    parser.add_argument("--include-matched", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.label:
        if args.out or args.reference or args.include_typed or args.include_matched:
            parser.error("analysis options belong to --reference")
        measure(args.root, args.tables, args.run, args.label)
    elif args.reference and args.out and args.run is None:
        report = compare(
            args.root, args.tables, read(args.reference), args.include_typed, args.include_matched
        )
        save(args.out, report)
    else:
        parser.error("provide a predictor or a reference and an output path")
