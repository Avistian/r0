"""Count how many distinct binary training sources are available without relabeling."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from category_origins import source_masks
from check_imbalance import summarize
from context_study import read
from encoding_study import save
from mixture367 import mixture_schedule as schedules
from mixture367 import training_windows
from mixture367.context_screen import archive_for
from plan_mixtures import inventory

DOC = Path(__file__).parent


def shares(meta):
    """Use the true support partition even when the archive declared unused classes."""
    labels = meta["context_targets"]
    classes = sorted(set(labels))
    if (
        len(labels) != 3072
        or len(classes) != 2
        or min(Counter(labels).values()) < 4
        or not set(classes) <= set(meta["classes"])
    ):
        raise ValueError("unexpected binary support")
    a = np.asarray(labels)
    indices = training_windows.partition(labels, classes)
    counts = np.sum(a[indices] == classes[0], axis=1)
    if (
        indices.shape != (4, 768)
        or not np.array_equal(np.sort(indices.ravel()), np.arange(3072))
        or max(counts) - min(counts) > 1
    ):
        raise ValueError("incorrect binary support split")
    return (np.minimum(counts, 768 - counts) / 768).tolist()


def capacity(items):
    if not items or any(
        len(values) != 4 or not all(0 < x <= 0.5 for x in values) for _, values, _ in items
    ):
        raise ValueError("expected four valid minority shares")
    return dict(
        delivered=len(items),
        distinct=len({key for key, _, _ in items}),
        with_categories=len({key for key, _, categorical in items if categorical}),
        any_view_below_20pct=len({key for key, values, _ in items if min(values) < 0.2}),
        all_views_below_20pct=len({key for key, values, _ in items if max(values) < 0.2}),
        all_views_below_10pct=len({key for key, values, _ in items if max(values) < 0.1}),
        windows=summarize([x for _, values, _ in items for x in values]),
    )


def inspect(root, pool):
    supplied = read(DOC / "supply.json")
    records = inventory(root / "window-inventory.jsonl", supplied)
    origins = read(root / "category-origins.json")
    masks, _, evidence = source_masks(root, pool, 4)
    if evidence != origins["evidence"]:
        raise ValueError("changed original graph replay")
    pools, publications = schedules.read_pools(pool)
    if publications != supplied["published"] or supplied["screen"] != "windows-v1":
        raise ValueError("different source pools")
    available = schedules.eligible(pools, "shared", range(86, 94))
    all_rows = []
    by_arm = {}
    screened = []
    declared = Counter()
    for arm, rows in available.items():
        binary = []
        for row in rows:
            key = row["source_sha256"]
            info = records.get((arm, key))
            if info is None or info["task"] != "binary":
                continue
            with archive_for(pool, row) as (_, meta):
                values = shares(meta)
                codes = len(meta["classes"])
                declared[codes] += 1
                explicit = any(f["kind"] == "categorical" for f in meta["features"])
                if arm == "equal-weight":
                    if codes != 2:
                        raise ValueError("unexpected Equal-weight binary vocabulary")
                    categorical = explicit
                else:
                    mask = masks[row["identity"]]
                    if explicit or len(meta["features"]) != len(mask):
                        raise ValueError("different graph encoding")
                    categorical = "C" in mask
            example = (key, values, categorical)
            binary.append(example)
            if info["signal"]:
                screened.append(example)
        if len(binary) != supplied["per_arm"][arm]["tasks"]["binary"]:
            raise ValueError("incomplete supply inventory")
        by_arm[arm] = capacity(binary)
        print(f"source={arm} binary={len(binary)}", flush=True)
        all_rows.extend(binary)
    totals = capacity(all_rows)
    deficits = {}
    for letter in ("a", "b"):
        audit = read(DOC / f"treatments-{letter}.json")
        target = audit["inputs"]["binary"]["binary"]
        deficits[letter] = dict(
            binary_after_regrouping=target,
            minimum_extra_sources=max(0, target - totals["distinct"]),
        )
    return dict(
        diagnostic_only=True,
        inventory_sha256=supplied["inventory_sha256"],
        archive_vocabularies=dict(declared),
        per_source=by_arm,
        across_sources=totals,
        also_pass_tree=capacity(screened),
        short_run_targets=deficits,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    save(args.out, inspect(args.root, args.pool))
