"""Offline context-only diagnostic for one already frozen proposal. No selection."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from compare_catalog import scheduled
from confirm import digest
from measure import descriptors
from portfolio import ledger
from real import PANEL
from report import KEYS, TASKS, support
from scipy.io import arff
from scipy.spatial import cKDTree
from shortlist import assemble, blocks

CONTEXT = 614
SEEDS = range(366, 466)
ARRAYS = (
    "california",
    "house",
    "higgs-small",
    "ecom-offers",
    "homesite-insurance",
    "sberbank-housing",
)


def frozen(root):
    folder = root / "weighted"
    board = json.loads((folder / "standings.json").read_bytes())
    recipe = json.loads((folder / "best.json").read_bytes())
    sha = digest(folder / "best.json")
    incumbent = folder / "incumbent.json"
    if (
        sha != board["ranking"][0]["recipe_sha256"]
        or sha != board["hashes"][f"plans/{board['leader']}.json"]
        or recipe["incumbent"] != digest(incumbent)
        or recipe["slot_seed"] != 36641
    ):
        raise ValueError("Frozen plan mismatch")
    for name in ("argmax", "source", "incumbent", "baseline", "anchor"):
        if digest(root / f"{name}.jsonl") != board["hashes"][f"{name}.jsonl"]:
            raise ValueError("Ledger mismatch")
    offset = recipe["offset"]
    base = scheduled(root, "incumbent", incumbent, offset)
    banks = blocks({m: ledger(root / f"{m}.jsonl") for m in ("source", "argmax")}, recipe["seed"])
    best = assemble(base, banks, recipe["weights"])
    if sum(r["accepted"] for r in best) != board["ranking"][0]["delivered"]:
        raise ValueError("Delivery mismatch")
    return (
        board["leader"],
        sha,
        dict(
            best=best,
            baseline=scheduled(root, "baseline", "baseline", offset),
            anchor=scheduled(root, "anchor", "anchor", offset),
        ),
    )


def contexts(cache, openml, context=CONTEXT):
    # Existing nine CC18 tables plus two additional OpenML origins. Exclude bank
    # 44126 and HIGGS 23512 because their origins are already represented.
    for key in (*PANEL, 44120, 44125):
        path = openml if key in PANEL else cache / "l051/openml/openml/openml.org"
        with gzip.open(path / f"api/v1/json/data/{key}.gz") as stream:
            meta = json.load(stream)["data_set_description"]
        if int(meta["id"]) != key or meta.get("row_id_attribute") or meta.get("ignore_attribute"):
            raise ValueError("Unexpected OpenML schema")
        with gzip.open(
            path / "data/v1/download" / meta["file_id"] / f"{meta['name']}.arff.gz", "rt"
        ) as stream:
            rows, schema = arff.loadarff(stream)
        features = schema.names()
        features.remove(meta["default_target_attribute"])
        draws = []
        for seed in SEEDS:
            ids = np.random.default_rng([seed, key]).choice(len(rows), context, replace=False)
            cols = []
            for name in features:
                col = rows[name][ids]
                if col.dtype.kind == "S":
                    codes = np.unique(col, return_inverse=True)[1]
                    col = np.where(col == b"?", np.nan, codes)
                cols.append(col)
            draws.append(descriptors(np.column_stack(cols), context))
        yield TASKS[0], f"{meta['name']} ({key})", draws
    for i, name in enumerate(ARRAYS):
        tabred = i >= 3
        folder = cache / "l055" / name / name if tabred else cache / "l052" / name
        info = json.loads((folder / "info.json").read_bytes())
        kind = info["task"]["type"] if tabred else info["task_type"]
        task = {"binclass": TASKS[0], "regression": TASKS[1]}[kind]
        files = ("x_num.npy", "x_bin.npy", "x_cat.npy") if tabred else ("X_num_train.npy",)
        arrays = [
            np.load(folder / f, mmap_mode="r", allow_pickle=False)
            for f in files
            if (folder / f).is_file()
        ]
        ids = (
            np.load(folder / "splits/default/train.npy", allow_pickle=False)
            if tabred
            else np.arange(info["train_size"])
        )
        if (
            len(np.unique(ids)) != len(ids)
            or ids.min() < 0
            or any(ids.max() >= len(a) for a in arrays)
        ):
            raise ValueError("Invalid train split")
        draws = []
        for seed in SEEDS:
            idx = np.random.default_rng([seed, 366, i]).choice(ids, context, replace=False)
            x = np.column_stack([a[idx] for a in arrays]).astype(float)
            draws.append(descriptors(x, context))
        yield task, name, draws


def compare(panel, task, tables):
    def matrix(features):
        return np.array([[f[k] for k in KEYS] for f in features])

    pools = {
        name: matrix(r["features"] for r in rows if r["accepted"] and r["task"] == task)
        for name, rows in panel.items()
    }
    size = min(map(len, pools.values()))
    hit = {name: [] for name in pools}
    for i, seed in enumerate(SEEDS):
        matched = {
            name: x[np.random.default_rng(seed).permutation(len(x))[:size]]
            for name, x in pools.items()
        }
        a = matched["anchor"]
        scale = np.maximum(a.std(0), [1, 0.01, 0.01, 0.01, 0.01, 0.001, 0.01, 0.001])
        tree = cKDTree(a / scale)
        radius = tree.query(a / scale, k=4)[0][:, 3]
        x = matrix(draws[i] for draws in tables.values()) / scale
        limit = radius[tree.query(x)[1]]
        for name, values in matched.items():
            hit[name].append(cKDTree(values / scale).query(x)[0] <= limit)
    hits = {name: np.asarray(values) for name, values in hit.items()}
    if task == TASKS[0]:
        check = support(
            {k: panel[k] for k in ("best", "baseline")},
            panel["anchor"],
            {k: v[0] for k, v in tables.items()},
            True,
        )
        for name in check:
            actual = [k for k, h in zip(tables, hits[name][0], strict=True) if h]
            if actual != check[name][task]["cc18_hits"]:
                raise ValueError("Metric mismatch")
    totals = {name: h.sum(axis=1) for name, h in hits.items()}
    delta = totals["best"] - totals["baseline"]
    return dict(
        matched=size,
        tables=len(tables),
        seed366={name: int(x[0]) for name, x in totals.items()},
        mean_hits={name: float(x.mean()) for name, x in totals.items()},
        best_vs_baseline=dict(
            wins=int(sum(delta > 0)), ties=int(sum(delta == 0)), losses=int(sum(delta < 0))
        ),
        by_table={
            k: dict(
                width=v[0]["width"], hits={name: int(x[:, j].sum()) for name, x in hits.items()}
            )
            for j, (k, v) in enumerate(tables.items())
        },
    )


def run(root, cache, openml):
    leader, sha, panel = frozen(root)
    tables = {task: {} for task in TASKS}
    for task, name, draws in contexts(cache, openml):
        tables[task][name] = draws
    result = dict(
        leader=leader,
        recipe_sha256=sha,
        context=CONTEXT,
        seeds=[366, 465],
        tasks={task: compare(panel, task, tables[task]) for task in TASKS},
    )
    lines = [
        "# Frozen proposal on additional real contexts",
        "",
        f"Compared {leader} with the native baseline on 17 distinct local tables. "
        "Each of 100 paired draws (seeds 366–465) resamples 614 feature rows per table "
        "and equal counts of accepted synthetic tables within each task. "
        "A hit requires a synthetic neighbour within the nearest anchor’s third-neighbour radius. "
        "The anchor sets the scale and radius, so its own hit rate is descriptive.",
        "",
        "| Task | Matched per pool | Real tables | Mean hits, proposal / baseline / anchor | "
        "Proposal wins / ties / losses vs baseline |",
        "|---|---:|---:|---:|---:|",
    ]
    for task, r in result["tasks"].items():
        means = " / ".join(f"{n:.2f}" for n in r["mean_hits"].values())
        counts = " / ".join(map(str, r["best_vs_baseline"].values()))
        lines.append(f"| {task} | {r['matched']} | {r['tables']} | {means} | {counts} |")
    lines.extend(
        [
            "",
            "| Table | Width | Proposal hits | Baseline hits | Anchor hits |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for r in result["tasks"].values():
        for name, d in r["by_table"].items():
            counts = " | ".join(map(str, d["hits"].values()))
            lines.append(f"| {name} | {d['width']} | {counts} |")
    lines.extend(
        [
            "",
            "Nine CC18 tables plus electricity and MagicTelescope use target-excluded "
            "OpenML features. Six array datasets use training features only, excluding metadata. "
            "Bank marketing and HIGGS each count once. Full widths are retained. "
            "The repeats reuse the same tables and synthetic banks. They measure sensitivity, "
            "not independent replication. No training, predictive evaluation or recipe selection.",
        ]
    )
    (root / "extra_real.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (root / "extra_real.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache", "openml"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    run(args.root, args.cache, args.openml)
