"""Cross-check cached views, panel scores and bootstrap intervals against the #367 records."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
from graph_supply.learner import loss
from mixture367 import (
    mixture_schedule,
    modal_reference,
    nominal,
    tabicl_queries,
    tabicl_specialists,
    tabicl_train,
)

from r0.modules import comparison, model

from . import evaluate, frozen, rank, train

EXPECTED = Path(__file__).parents[2] / "docs/verification/issue367/tabicl/context-catalog"


@torch.inference_mode()
def verify_views(pool, cache):
    for letter, seed in zip("ab", frozen.SCHEDULES, strict=True):
        spec = modal_reference.spec(f"v2-search-repeat-{letter}")
        rows = mixture_schedule.manifest(pool, spec)["training"]
        stream = frozen.Stream(cache, seed, "cpu")
        config = model.TabICLv2Config("shared", "cpu", v2_layout=True)
        net = model.TabICLv2(config, rng=torch.Generator().manual_seed(seed))
        tasks = set()
        for step in (1, 2500, 2501, 5000, 5001, 7500, 7501, 10000):
            for j, (x, c, q) in enumerate(stream.batch(step)):
                i = frozen.BATCH * (step - 1) + j
                pair = tabicl_train.sample(pool, rows[i], frozen.CONTEXT, frozen.QUERIES)
                v, t = nominal.training_view(*pair, i, spec)
                tasks.add(v.task_type)
                pred = net(v)
                out = net.forward_prepared_tables(x, c, schedule=train.schedule(x.size(1)))
                torch.testing.assert_close(out[0], pred.raw, atol=2e-6, rtol=2e-5)
                torch.testing.assert_close(loss(out, q), tabicl_specialists.v2_loss(pred, t))
        if tasks != set(rank.TASKS):
            raise ValueError("unverified task")
        print(f"seed={seed} views=32 prediction_and_loss=matched", flush=True)


def verify_development(tables, archived):
    prior = json.loads((EXPECTED / "repeat-results.json").read_text())
    with (EXPECTED / "repeat-errors.csv").open() as file:
        expected = list(csv.DictReader(file))
    saved = [
        json.loads((archived / f"paper-v2-search-repeat-{k}-private.json").read_text())["datasets"]
        for k in "ab"
    ]
    dataset_scores = []
    for i, spec in enumerate(comparison.arena_panel(evaluate.PANEL)):
        table = comparison.arena_table(tables, spec)
        observations = []
        for label, private in zip("ab", saved, strict=True):
            row, detail = tabicl_queries.dataset(table, None, saved=private[i])
            score = evaluate.scores(table, row, detail)
            if score["error"] != float(expected[i][f"repeat_{label}"]):
                raise ValueError("different saved error")
            observations.append(score)
        dataset_scores.append(observations)
    evaluate.check_panel([r[0] for r in dataset_scores])
    values = np.asarray([[v["skill"] for v in group] for group in dataset_scores]).T
    result = rank.estimate([r[0]["task"] for r in dataset_scores], values)
    for k, field in (("ci95", "interval"), ("per_seed", "per_seed"), ("overall", "gain")):
        if not np.allclose(result[k], prior["final"][field], rtol=0, atol=1e-14):
            raise ValueError("different #367 aggregate or confidence interval")
    if not math.isfinite(result["overall"]):
        raise ValueError("invalid #367 score")
    print(f"replayed_errors={values.size} skill={result['overall']} intervals=matched")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pool", "cache", "tables", "archived"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    verify_views(args.pool, args.cache)
    verify_development(args.tables, args.archived)
