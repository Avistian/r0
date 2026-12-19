"""Try context-selected missingness flags and a width-matched permutation on fixed predictions."""

import argparse
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from compare_reference import IDENTITY, digest, estimate, official
from context_study import SEEDS, read
from encoding_study import save, skill
from feature_use import FAMILIES, control, predictor, replay
from mixture367 import tabicl_queries as queries
from mixture367.evaluate_arena import PANEL
from official_reference import no_network

from r0.modules import comparison, model
from r0.modules.episodes import Feature

MODES = ("aligned", "placebo")


def indices(view):
    n = len(view.context)
    return [
        j
        for j in range(len(view.features))
        if 0 < sum(r.values[j] is None for r in view.context) < n
    ]


def transform(view, index, *, shuffle):
    """Select on the support alone. No labels enter either version."""
    selected = indices(view)
    if not selected:
        return view
    flags = tuple(Feature(f"missing-{j}", "continuous") for j in selected)
    features = (*view.features, *flags)
    if len({f.name for f in features}) != len(features):
        raise ValueError("ambiguous feature name")
    rng = np.random.default_rng([36771, index])

    def append(rows):
        order = rng.permutation(len(rows)) if shuffle else range(len(rows))
        return tuple(
            replace(r, values=(*r.values, *(float(rows[i].values[j] is None) for j in selected)))
            for r, i in zip(rows, order, strict=True)
        )

    return replace(
        view, features=features, context=append(view.context), queries=append(view.queries)
    )


def summary(tasks, values):
    """Pair seeds within datasets and retain the one multiclass dataset on every draw."""
    if (
        Counter(tasks) != dict(binary=10, multiclass=1)
        or values.ndim != 2
        or values.shape not in ((1, 11), (2, 11))
        or not np.isfinite(values).all()
    ):
        raise ValueError("unexpected missing input subset")
    binary = values[:, np.asarray(tasks) == "binary"]
    multi = values[:, tasks.index("multiclass")]
    ids = np.random.default_rng(36772).integers(10, size=(10000, 10))
    samples = (binary.mean(0)[ids].sum(1) + multi.mean()) / 11
    return dict(
        mean=float(values.mean()),
        per_seed=values.mean(1).tolist(),
        binary=binary.mean(1).tolist(),
        multiclass=multi.tolist(),
        interval=np.quantile(samples, (0.025, 0.975)).tolist(),
        positive_all=int((values > 0).all(0).sum()),
    )


def files(root, label):
    return {m: root / f"missing-{label}-{m}.private.json" for m in MODES}


def base(root, label):
    marker, original, saved = control(root, label)
    if len(original) != 48 or len(saved) != 48:
        raise ValueError("incomplete development controls")
    return dict(marker, transformations="flags-context-only-joint-36771"), original, saved


def inspect(view):
    cols = indices(view)
    if not cols:
        return Counter()
    return Counter(
        tables=1,
        flags=len(cols),
        categorical_flags=sum(view.features[j].kind == "categorical" for j in cols),
        queries=len(view.queries),
        with_missing=sum(any(v is None for v in x.values) for x in view.queries),
        query_cells=sum(v is None for x in view.queries for v in x.values),
        context_cells=sum(v is None for x in view.context for v in x.values),
    )


def verify(counts):
    if counts != dict(
        tables=11,
        flags=424,
        categorical_flags=8,
        queries=10368,
        with_missing=4450,
        query_cells=158042,
        context_cells=469970,
    ):
        raise ValueError("different missingness patterns")


@torch.inference_mode()
def measure(root, tables, run, label):
    marker, original, saved = base(root, label)
    net = predictor(root, run, marker)
    remaining = {m: [] for m in MODES}
    counts = Counter()
    for i, (spec, before, previous) in enumerate(
        zip(comparison.arena_panel(PANEL), original, saved, strict=True)
    ):
        table = comparison.arena_table(tables, spec)
        replay(table, before, previous)
        view = table.episode.predictor_view()
        stats = inspect(view)
        if not stats:
            continue
        counts.update(stats)
        for mode in MODES:
            changed = transform(view, i, shuffle=mode == "placebo")
            item = {k: previous[k] for k in IDENTITY}
            item.update(queries.predict(net, changed))
            queries.dataset(table, None, saved=item)
            remaining[mode].append(item)
            print(f"missing={counts['tables']}/11 mode={mode}", flush=True)
    verify(counts)
    if model.weight_fingerprint(net) != marker["fingerprint"]:
        raise ValueError("changed model")
    private = {
        k: queries.write(path, dict(marker, mode=k), remaining[k])
        for k, path in files(root, label).items()
    }
    save(root / f"missing-{label}.json", dict(**marker, counts=counts, private=private))


def bundle(root, label):
    marker, original, saved = base(root, label)
    path = root / f"missing-{label}.json"
    receipt = read(path)
    verify(receipt["counts"])
    if receipt != dict(**marker, counts=receipt["counts"], private=receipt["private"]) or set(
        receipt["private"]
    ) != set(MODES):
        raise ValueError("changed controls")
    changed = {}
    for mode, file in files(root, label).items():
        rows = queries.read(file, dict(marker, mode=mode), receipt["private"][mode])
        if len(rows) != 11:
            raise ValueError("incomplete flag predictions")
        changed[mode] = iter(rows)
    return dict(original=original, saved=saved, changed=changed, receipt=digest(path))


def compare(root, tables, reference, include_typed):
    if reference["frozen_primary"] is not None:
        raise ValueError("development use only")
    _, raw, _ = official(root / "official" / "single", reference)
    families = {"released": ["released"]}
    for family in FAMILIES[1:] if include_typed else FAMILIES[1:2]:
        families[family] = [f"{family}-{k}" for k in SEEDS]
    data = {n: bundle(root, n) for names in families.values() for n in names}
    rows = {name: {m: [] for m in MODES} for name in data}
    counts = Counter()
    tasks = []
    mask = []
    for i, (spec, anchor) in enumerate(zip(comparison.arena_panel(PANEL), raw, strict=True)):
        table = comparison.arena_table(tables, spec)
        view = table.episode.predictor_view()
        flags = inspect(view)
        counts.update(flags)
        mask.append(bool(flags))
        if bool(flags) != reference["rows"][i]["missing"]:
            raise ValueError("different eligibility")
        if flags:
            tasks.append(view.task_type)
        for name, result in data.items():
            previous = result["saved"][i]
            if any(previous[k] != anchor[k] for k in IDENTITY):
                raise ValueError("unmatched query inputs")
            replay(table, result["original"][i], previous)
            for mode in MODES:
                item = next(result["changed"][mode]) if flags else previous
                rows[name][mode].append(queries.dataset(table, None, saved=item)[0])
    verify(counts)
    result = {}
    controls = reference["rows"]
    for family, names in families.items():
        scores = {
            k: np.stack(
                [
                    skill(data[n]["original"] if k == "original" else rows[n][k], "dev", controls)
                    for n in names
                ]
            )
            for k in ("original", *MODES)
        }
        deltas = {k: scores["aligned"] - scores[k] for k in ("original", "placebo")}
        if any(np.any(a[:, ~np.array(mask)] != 0) for a in deltas.values()):
            raise ValueError("complete datasets changed")
        result[family] = dict(
            scores={k: v[:, mask].mean(1).tolist() for k, v in scores.items()},
            changes={k: summary(tasks, a[:, mask]) for k, a in deltas.items()},
            full=estimate(controls, deltas["original"]),
        )
    return dict(
        diagnostic_only=True,
        split="development",
        panel_sha256=reference["panel_sha256"],
        counts=counts,
        reports={k: v["receipt"] for k, v in data.items()},
        predictors=result,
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
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.label:
        if args.out or args.reference or args.include_typed:
            parser.error("analysis options belong to --reference")
        measure(args.root, args.tables, args.run, args.label)
    elif args.reference and args.out and args.run is None:
        save(args.out, compare(args.root, args.tables, read(args.reference), args.include_typed))
    else:
        parser.error("provide a predictor or a reference and an output path")
