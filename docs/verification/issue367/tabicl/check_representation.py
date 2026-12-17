"""Count how often changing a feature type changes the actual transformer input."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from context_study import read
from encoding_study import save
from mixture367 import mixture_schedule as schedules
from mixture367 import nominal, tabicl_train
from mixture367.context_screen import screen

from r0.modules import model
from r0.modules.model.lib.preprocessing import pack


def kind(a, b):
    if np.allclose(a, b, atol=1e-5, rtol=1e-5):
        return "unchanged"
    if np.allclose(a, -b, atol=1e-5, rtol=1e-5):
        return "sign"
    return "other"


def check(pool, schedule, counts):
    plan = read(schedule)
    if schedules.digest(plan) != counts["schedules"]["2500"]:
        raise ValueError("different source tables")
    # Packing and _values are shared by both tasks and all width profiles.
    net = model.TabICLv2(
        model.TabICLv2Config(v2_layout=True, task="classification", profile="cpu"),
        rng=torch.Generator().manual_seed(7),
    )
    columns = Counter()
    tables = Counter()
    by_level = Counter()
    aliases = Counter()
    categorical = 0
    rows = 0
    extreme = 0
    for i, record in enumerate(plan["training"]):
        view, _ = tabicl_train.sample(pool, record, plan["context"], plan["queries"])
        n = view.context_count
        new = nominal.apply(view, i, "discrete-v1")
        rows += 1
        extreme += int((np.abs(view.values[:n]) > np.finfo(np.float32).max).any())
        categorical += int(any(f.kind == "categorical" for f in new.features))
        reason = screen(
            view.values[:n],
            view.tags[:n],
            view.strings,
            view.context_targets,
            n,
            bool(view.classes),
            aliases=True,
        )
        if reason:
            aliases[reason] += 1
        if new is not view:
            old, now = (
                net._values(pack(x, net.packing, torch.device("cpu"))).detach().numpy()
                for x in (view, new)
            )
            if not np.isfinite(old).all() or not np.isfinite(now).all():
                raise ValueError("nonfinite model inputs")
            effects = set()
            for j, (a, b) in enumerate(zip(view.features, new.features, strict=True)):
                if a == b:
                    if not np.array_equal(old[:, j], now[:, j]):
                        raise ValueError("a different column changed")
                    continue
                levels = len(np.unique(view.values[:n, j][view.tags[:n, j] == 1]))
                effect = kind(old[:n, j], now[:n, j])
                columns[effect] += 1
                by_level[levels] += 1
                effects.add(effect)
            summary = (
                "other" if "other" in effects else "sign" if "sign" in effects else "unchanged"
            )
            tables[summary] += 1
        if rows % 1000 == 0:
            print(f"verified={rows} features={dict(columns)} tables={dict(tables)}", flush=True)
    inputs = counts["inputs"]
    if (
        rows != inputs["2500"]["tables"]
        or sum(columns.values())
        != inputs["categorical"]["categorical_features"] - inputs["2500"]["categorical_features"]
        or categorical != inputs["categorical"]["categorical_tables"]
    ):
        raise ValueError("mismatch between observed and planned feature counts")
    return dict(
        training_order=counts["training_order"],
        rows_reviewed=rows,
        converted_columns_by_context_levels=by_level,
        converted_columns_by_effect=columns,
        changed_tables_by_largest_effect=tables,
        extreme_tables=extreme,
        aliases_at_768_context_rows=aliases,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--schedule", type=Path, required=True)
    parser.add_argument("--counts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    save(args.out, check(args.pool, args.schedule, read(args.counts)))
