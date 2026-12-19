"""Audit query category exposure at common support and query sizes, without scoring any answers."""

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import support_exposure as exposure
import torch
from official_reference import no_network

from r0.modules import comparison
from r0.modules.episodes import CompactPredictorView

SIZES = (448, 768)
QUERIES = 256
REPEATS = 32
COUNTS = (
    "tables",
    "categorical_tables",
    "categorical_features",
    "tables_over_capacity",
    "columns_over_capacity",
    "query_cells",
    "missing",
    "unknown",
    "pooled",
    "retained",
    "pooled_64",
    "pooled_128",
    "pooled_256",
    "queries_pooled",
    "queries_unknown",
    "queries_affected",
)


def columns(view):
    """Integer storage preserves the lexicographic order of tokens. A negative code is missing."""
    js = [i for i, f in enumerate(view.features) if f.kind == "categorical"]
    if isinstance(view, CompactPredictorView):
        strings = view.strings
        ids = {x: i for i, x in enumerate(sorted(set(strings)))}
        index = np.array([ids[x] for x in strings], dtype=int)
        codes = np.full((view.row_count, len(js)), -1, dtype=int)
        observed = view.tags[:, js] == 3
        codes[observed] = index[view.values[:, js][observed].astype(int)]
    else:
        codes = np.empty((view.row_count, len(js)), dtype=int)
        for k, j in enumerate(js):
            tokens = [r.values[j] for r in view.context + view.queries]
            ids = {s: i for i, s in enumerate(sorted(set(tokens) - {None}))}
            codes[:, k] = [ids.get(s, -1) for s in tokens]
    return codes[: view.context_count], codes[view.context_count :]


def census(support, queries):
    """Rank observed levels within each feature using only the sampled support rows."""
    over = 0
    ranks = np.zeros_like(queries)
    for j in range(support.shape[1]):
        observed = support[:, j]
        known, count = np.unique(observed[observed >= 0], return_counts=True)
        over += int(len(known) > 32)
        order = np.argsort(-count, kind="stable")
        # Sorted IDs break ties. Missing and novel tokens cannot enter the fitted order.
        rank = np.zeros(int(known.max(initial=-1)) + 1, dtype=int)
        rank[known[order]] = np.arange(1, len(known) + 1)
        q = queries[:, j]
        inside = (q >= 0) & (q < len(rank))
        ranks[inside, j] = rank[q[inside]]
        ranks[q < 0, j] = -1
    pooled = (ranks > 32).any(axis=1)
    unseen = (ranks == 0).any(axis=1)
    return Counter(
        tables=1,
        categorical_tables=int(support.shape[1] > 0),
        categorical_features=support.shape[1],
        tables_over_capacity=int(over > 0),
        columns_over_capacity=over,
        query_cells=int(ranks.size),
        missing=int((ranks < 0).sum()),
        unknown=int((ranks == 0).sum()),
        retained=int(((ranks > 0) & (ranks <= 32)).sum()),
        pooled=int((ranks > 32).sum()),
        pooled_64=int((ranks > 64).sum()),
        pooled_128=int((ranks > 128).sum()),
        pooled_256=int((ranks > 256).sum()),
        queries_pooled=int(pooled.sum()),
        queries_unknown=int(unseen.sum()),
        queries_affected=int((pooled | unseen).sum()),
    )


def development(tables):
    previous = Counter()
    for i, record in enumerate(comparison.arena_panel(exposure.PANEL)):
        view = comparison.arena_table(tables, record).episode.predictor_view()
        c, q = columns(view)
        if len(c) < min(SIZES) or len(q) < QUERIES:
            raise ValueError("unexpected development record")
        previous.update(census(c, q))
        for rep in range(REPEATS):
            rng = np.random.default_rng([36711, i, rep])
            inputs = rng.permutation(c)
            questions = rng.permutation(q)[:QUERIES]
            for size in SIZES:
                if size <= len(c):
                    yield view.task_type, size, census(inputs[:size], questions)
    filename = Path(__file__).with_name("evaluation-categories.json")
    original = json.loads(filename.read_bytes())["development"]
    if any(v != previous[k] for k, v in original.items()):
        raise ValueError("full development counts differ from actual packing")
    print("full development, pooled cells at capacity 256", previous["pooled_256"])


def training(runs, pool):
    spec, plan = exposure.history(runs, exposure.PARENTS[0])
    exposure.equal_questions(plan, exposure.history(runs, exposure.PARENTS[1])[1])
    for n, (pos, view) in enumerate(exposure.examples(pool, plan, spec), 1):
        c, q = columns(view)
        if len(c) != 768 or len(q) != QUERIES:
            raise ValueError("unexpected training view")
        small = np.random.default_rng([36712, pos]).permutation(c)[:448]
        yield view.task_type, 448, census(small, q)
        yield view.task_type, 768, census(c, q)
        if n % 1000 == 0:
            print(f"verified {n}/40000 views", flush=True)


def run(runs, pool, tables, out):
    torch.set_num_threads(1)
    if bool(pool) != bool(runs) or bool(pool) == bool(tables):
        raise ValueError("specify development inputs or the synthetic pool and runs separately")
    repeats = REPEATS if tables else 1
    groups = {(t, n): Counter() for t in exposure.TASKS for n in SIZES}
    for task, size, counts in development(tables) if tables else training(runs, pool):
        groups[task, size].update(counts)
    expected = (48, 40) if tables else (40000, 40000)
    for length, views in zip(SIZES, expected, strict=True):
        if sum(groups[t, length]["tables"] for t in exposure.TASKS) != repeats * views:
            raise ValueError("incomplete populations")
    with out.open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["task", "support", "repeats", *COUNTS])
        for (task, size), group in groups.items():
            writer.writerow([task, size, repeats, *(group[k] for k in COUNTS)])
    print("verified", hashlib.sha256(out.read_bytes()).hexdigest())


if __name__ == "__main__":
    sys.addaudithook(no_network)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path)
    parser.add_argument("--pool", type=Path)
    parser.add_argument("--tables", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    run(**vars(parser.parse_args()))
