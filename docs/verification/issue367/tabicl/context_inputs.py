"""Independently replay the two context allocations from the first pass of a completed run."""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from mixture367 import context_probe, context_training, modal_reference
from mixture367.similarity_screen import episode
from mixture367.tabicl_reference import coverage
from official_reference import no_network

if not __debug__:
    raise RuntimeError("context verification requires Python assertions")


def encode(*fields):
    return json.dumps(fields, allow_nan=False, separators=(",", ":")).encode()


def digest(value):
    raw = json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def assignments(rows, examples: np.random.Generator, lengths: np.random.Generator):
    """Independently assign a query stride and a repeating block of four batch lengths."""
    order = examples.permutation(len(rows))
    strides = examples.integers(4, size=len(rows))
    for base in range(0, len(rows), 16):
        for batch, count in enumerate(lengths.permutation([1, 1, 2, 4])):
            for table in range(4):
                i = base + 4 * batch + table
                yield rows[order[i]], int(strides[i]), int(count)


def partitions(view, rng: np.random.Generator):
    """Python's stable sort and four-way deal use the labeled partition only."""
    indices = rng.permutation(view.context_count).tolist()
    if view.classes:
        indices.sort(key=view.context_targets.__getitem__)
    return [indices[start::4] for start in range(4)]


def replay(pool, ledger, run, seed):
    names = {p: context_training.condition(seed, p) for p in ("fixed", "varied")}
    specs = {p: modal_reference.spec(k) for p, k in names.items()}
    source = context_probe.parent(run, ledger, specs["fixed"])
    original = json.loads((run / "schedule.json").read_bytes())
    assert digest(original) == source["schedule_sha256"]
    audits = views(pool, original, specs, seed, source)
    evidence = {}
    pin = context_training.PINS[seed]
    for policy, name in names.items():
        audit = audits[policy]
        assert audit["schedule_sha256"] == pin[policy]
        assert audit["query_sha256"] == pin["queries"]
        assert audit["support_sha256"] == pin[policy + "_support"]
        assert digest(audit) == context_training.AUDITS[name]
        evidence[name] = dict(
            seed=seed,
            schedule_sha256=audit["schedule_sha256"],
            query_sha256=audit["query_sha256"],
            support_sha256=audit["support_sha256"],
            audit_sha256=digest(audit),
            counts=audit["training_views"],
        )
    return evidence


def views(pool, original, specs, seed, source):
    """Reconstruct row assignments for either bank without the production window sampler."""
    names = tuple(specs)
    first = original["training"][:10000]
    assert len({r["identity"] for r in first}) == 10000
    assert all(r["window"] == 0 for r in first)
    held = {
        row[key]
        for rows in (original["validation"], original["balanced_validation"])
        for row in rows
        for key in ("identity", "source_sha256", "sha256")
    }
    assert len(held) == 3 * 160
    training = {p: [] for p in names}
    queries = hashlib.sha256()
    labeled = {p: hashlib.sha256() for p in names}
    totals = {p: Counter() for p in names}
    examples = np.random.default_rng([36791, seed])
    lengths = np.random.default_rng([36792, seed])
    for n, (row, stride, count) in enumerate(assignments(first, examples, lengths), 1):
        identity = row["identity"]
        assert not {identity, row["source_sha256"], row["sha256"]} & held
        full, labels = episode(pool, row, 1024)
        assert len(set(full.row_ids)) == 4096
        assert full.context_count == 3072
        order = row.get("class_order", [])
        assert sorted(order) == list(range(len(full.classes)))
        classes = [full.classes[j] for j in order]
        query_ids = full.query_ids[stride::4]
        queries.update(encode(identity, classes, query_ids, labels[stride::4]))
        groups = partitions(full, np.random.default_rng(36724))
        for policy, size in (("fixed", 1), ("varied", count)):
            indices = sorted(j for k in range(size) for j in groups[(stride + k) % 4])
            assert len(indices) == size * 768
            assert indices[-1] < 3072
            ids = [full.row_ids[j] for j in indices]
            targets = [full.context_targets[j] for j in indices]
            assert not classes or set(classes) == set(targets)
            labeled[policy].update(encode(identity, ids, targets))
            training[policy].append(dict(row, window=stride, context_windows=size))
            selected = indices + list(range(3072 + stride, 4096, 4))
            coverage(
                totals[policy],
                SimpleNamespace(
                    task_type=full.task_type,
                    features=full.features,
                    query_ids=query_ids,
                    context_count=len(indices),
                    tags=full.tags[selected],
                    values=full.values[selected],
                ),
            )
        if n % 1000 == 0:
            print(f"seed={seed} checked={n}/10000", flush=True)
    evidence = {}
    for policy in names:
        schedule = dict(original, training=training[policy])
        audit = dict(
            spec=specs[policy],
            schedule=schedule,
            schedule_sha256=digest(schedule),
            context_parent=source,
            distinct_training_tables=10000,
            training_views=totals[policy],
            query_sha256=queries.hexdigest(),
            support_sha256=labeled[policy].hexdigest(),
        )
        evidence[policy] = audit
    return evidence


if __name__ == "__main__":
    sys.addaudithook(no_network)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True, choices=(36701, 36702))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = replay(args.pool, args.ledger, args.run, args.seed)
    with args.out.open("x") as stream:
        json.dump(result, stream, sort_keys=True, allow_nan=False, indent=2)
        stream.write("\n")
