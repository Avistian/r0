"""Independently substitute new sources into every slot of the authenticated parent schedule."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import context_inputs as original
import scale_stock as stock
from mixture367 import context_probe, context_training, modal_reference, replacement
from official_reference import no_network

KEYS = ("identity", "source_sha256", "sha256")


def group(row):
    name = row["origin"]
    return "graphs" if name in {"fresh", "supplement", "rare"} else name


def replace(parent, previous, updated):
    """Derive the new schedule by direct substitution, ignoring candidate order and new RNGs."""
    if (
        original.digest(previous) != replacement.PARENT_INDEX
        or parent["publications"]["typed"] != replacement.PARENT_INDEX
        or len(previous) != 10000
        or len(updated) != 10000
    ):
        raise ValueError("unapproved parent or replacement size")
    reserved = {
        r[k] for label in ("validation", "balanced_validation") for r in parent[label] for k in KEYS
    }
    seen = reserved.union(r[k] for r in previous for k in KEYS)
    if len(seen) != 30480:
        raise ValueError("overlap in parent")
    slots = {}
    for old, new in zip(previous, updated, strict=True):
        if group(old) != group(new) or any(
            old[k] != new[k]
            for k in ("slot", "task_type", "classes", "vocabulary", "role", "blend")
        ):
            raise ValueError("unmatched slot")
        for key in KEYS:
            value = new[key]
            if value in seen:
                raise ValueError("overlap with earlier, reserved or replacement source")
            seen.add(value)
        slots[old["slot"]] = (old, {k: new[k] for k in KEYS})
    if len(slots) != 10000 or len(parent["training"]) != 40000:
        raise ValueError("incomplete slot schedule")
    rows = []
    for row in parent["training"]:
        old, ref = slots[row["slot"]]
        if any(row[k] != old[k] for k in ("task_type", "vocabulary", *KEYS)):
            raise ValueError("unmatched parent slot")
        rows.append(dict(row, **ref))
    return dict(
        parent,
        training=rows,
        publications=dict(parent["publications"], typed=original.digest(updated)),
    )


def approved(pool, decision, digest):
    seal = stock.read(decision, digest)
    if (
        seal["diagnostic_only"] is not True
        or seal["eligible"] is not True
        or seal["counts"]["new"]["violations"]
        or seal["original"] != stock.SELECTED
        or seal["index"] == stock.SELECTED
    ):
        raise ValueError("unapproved replacement selection")
    return stock.read(pool / "index.json", seal["index"])


def strata(pool, index):
    """Derive the imbalance status independently from all 3,072 labeled rows."""
    groups = {}
    for row in index:
        if group(row) != "graphs" or row["task_type"] != "binary":
            continue
        view, _ = original.episode(pool, row, 1024)
        counts = Counter(view.context_targets)
        if len(counts) != 2 or sum(counts.values()) != 3072:
            raise ValueError("invalid graph binary context")
        groups[row["slot"]] = min(counts.values()) <= 612
    if len(groups) != 2950 or sum(groups.values()) != 1680:
        raise ValueError("different graph binary strata")
    return groups


def equal_strata(parent, existing, pool, current):
    former = strata(parent, existing)
    if former != strata(pool, current):
        raise ValueError("changed graph imbalance at a training slot")
    return original.digest(sorted(former.items()))


def check(run, pool, ledger, decision, digest, parent_index, seed):
    parent = json.loads((run / "schedule.json").read_bytes())
    existing = stock.read(parent_index, stock.SELECTED)
    current = approved(pool, decision, digest)
    index = original.digest(current)
    source = context_probe.parent(
        run, ledger, modal_reference.spec(context_training.condition(seed, "fixed"))
    )
    specs = {}
    for policy in ("fixed", "varied"):
        settings = modal_reference.spec(context_training.condition(seed, policy))
        specs[policy] = dict(settings, graph_index=index, training_bank=replacement.TAG)
    if original.digest(parent) != source["schedule_sha256"]:
        raise ValueError("unmatched parent")
    schedule = replace(parent, existing, current)
    checked = equal_strata(parent_index.parent, existing, pool, current)
    print(f"seed={seed} checked all 2950 graph binary slots", flush=True)
    verified = original.views(pool, schedule, specs, seed, source)
    inputs = dict(schedule=original.digest(schedule))
    checks = {}
    counts = {}
    for policy, audit in verified.items():
        name = replacement.condition(seed, policy)
        query = audit["query_sha256"]
        if query != inputs.setdefault("queries", query):
            raise ValueError("different questions across policies")
        inputs[policy] = audit["schedule_sha256"]
        inputs[policy + "_support"] = audit["support_sha256"]
        checks[name] = original.digest(audit)
        counts[policy] = audit["training_views"]
    return dict(
        seed=seed,
        decision=digest,
        binary_slots=checked,
        index=index,
        origin=original.digest(source),
        inputs=inputs,
        audits=checks,
        counts=counts,
    )


if __name__ == "__main__":
    sys.addaudithook(no_network)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("run", "pool", "ledger", "parent-index", "decision", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--digest", required=True, help="SHA-256 of decision.json")
    parser.add_argument("--seed", type=int, required=True, choices=(36701, 36702))
    args = vars(parser.parse_args())
    out = args.pop("out")
    result = check(**args)
    with out.open("x") as stream:
        json.dump(result, stream, sort_keys=True, allow_nan=False, indent=2)
        stream.write("\n")
    print("verified", stock.sha(out.read_bytes()))
