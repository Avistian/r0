"""Evaluate the fixed replacement policy against the same protected synthetic panels."""

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matched_coverage as coverage
import matched_design as design
import matched_freeze as freeze
import scale_candidates as cat
import scale_draw as study
import walkthrough_reference as reference
from official_reference import no_network


def panels(historical):
    _, reserved = reference.load_pairs(historical)
    return coverage.discovery(historical, reserved)


def controls(root, old):
    draws = design.fixed(design.split_sources(old.sources))
    freeze.verify_fixed(draws)
    keys = {name: {r.key for r in items} for name, (_, items) in draws.items()}
    graph = root / "typed-10000"
    rows = cat.stock.read(graph / "index.json", cat.TYPED)
    keys["typed"] = cat.grid.typed_keys(graph, rows, old.sources)
    if any(len(v) != 10000 for v in keys.values()):
        raise ValueError("unmatched controls")
    return keys


def physical(root, draws):
    """Report source differences from actual trained draws separately from eligibility."""
    frozen = cat.frozen(root)
    original = {
        name: cat.stock.read(root / "frozen" / f"{name}-index.json", info["index_sha256"])
        for name, info in frozen["populations"].items()
    }
    original["typed"] = cat.stock.read(root / "typed-10000/index.json", cat.TYPED)
    original["corrected"] = cat.stock.read(
        root / "repeat/selected/search-repeat/index.json", cat.stock.SELECTED
    )
    keys = {name: {r["source_sha256"] for r in rows} for name, rows in original.items()}
    return {
        name: freeze.replaced({r.obs["source_sha256"] for r in rows}, keys)
        for name, rows in draws.items()
    }


def describe(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[study.cell(r)[0], r.obs["effective"]].append(r)
    result = []
    for (family, task), options in sorted(groups.items()):
        result.append(
            dict(
                family=family,
                task=task,
                tables=len(options),
                useful=sum(r.quality["both_useful"] for r in options),
                hard=sum(r.quality["both_hard"] for r in options),
                simple=sum(r.quality["simple"] for r in options if r.k == 2),
                two_levels=sum(r.low_levels for r in options),
                features=sum(r.width for r in options),
                categorical=sum(r.obs["categorical"] for r in options),
                typed=sum(r.typed for r in options),
                missing=sum(r.obs["support_missing"] > 0 for r in options),
                masked=sum(r.corruption is not None for r in options),
                rare=sum(r.imbalanced for r in options),
                narrow=sum(r.width <= 4 for r in options),
                wide=sum(r.width > 64 for r in options),
            )
        )
    return result


def report(draws, references, peers, old):
    scores = coverage.expected(draws, references)
    summary = {}
    for name, rows in draws.items():
        keys = {i.key for i in rows}
        if len(keys) != 10000:
            raise ValueError("invalid selection")
        result = coverage.compare(
            coverage.profile(rows), scores[name], freeze.replaced(keys, peers)
        )
        if name == "old":
            replay = cat.stock.read(cat.stock.ROOT / "context-replay.json", cat.stock.PROOF)
            if (
                rows != old.first
                or result["violations"]
                or abs(result["score"] - replay["search"]["replay_score"]) > 1e-12
            ):
                raise ValueError("different coverage for original bank")
        summary[name] = result
    return summary


def additions(folder, pins):
    allowed = {"surplus", "binary-0", "binary-1", "binary-2"}
    allowed.update(f"{arm}-{i}" for arm, blocks in cat.FAMILIES.items() for i in blocks)
    if not pins or set(pins) - allowed:
        raise ValueError("unknown inventory files")
    batches = {}
    for name, row in pins.items():
        if set(row) != {"source", "measured"}:
            raise ValueError("unexpected proof keys")
        path = folder / (name + ".jsonl")
        proof = None if name.startswith("binary-") else folder / (name + ".origins.jsonl")
        batches[name] = cat.addition(name, path, row["measured"], source=row["source"], proof=proof)
    return batches


def run(root, bank, inputs, pin, out):
    old = cat.legacy(root)
    references, protected = panels(bank)
    control = controls(root, old)
    print("verified original selection, controls and synthetic panels", flush=True)
    metadata = cat.stock.read(inputs / "pins.json", pin)
    batches = additions(inputs, metadata)
    pool, stops = cat.inventory(old, batches, protected)
    groups = design.split_sources(pool)
    candidates = study.select(groups)
    _, expected = design.searched(groups, *cat.POLICY)
    study.same_choice(candidates, expected)
    members = study.allocate(old.first, candidates)
    index, orders = study.verify(old, members, protected)
    print("verified new selection, membership and slot alignment", flush=True)
    draws = {"old": old.first, "new": members}
    summary = report(draws, references, control, old)
    profiles = [dict(bank=k, **row) for k, options in draws.items() for row in describe(options)]
    out.mkdir()
    with (out / "profiles.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(profiles[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(profiles)
    observations = freeze.records(members)
    proofs = (cat, study, coverage, design, freeze, cat.grid, cat.draw, cat.supply)
    files = [Path(__file__), *(Path(m.__file__) for m in proofs)]
    seal = dict(
        diagnostic_only=True,
        eligible=not summary["new"]["violations"],
        original=cat.stock.SELECTED,
        measured=pin,
        batches=metadata,
        programs={p.name: reference.sha(p.read_bytes()) for p in files},
        coverage=coverage.BANK,
        protected=reference.BANK,
        counts=summary,
        physical_differences=physical(root, draws),
        regression=stops,
        slots=orders,
        index=freeze.digest(index),
        observations=freeze.digest(observations),
        profiles=reference.sha((out / "profiles.csv").read_bytes()),
    )
    freeze.write_new(out / "index.json", index)
    freeze.write_new(out / "observations.json", observations)
    freeze.write_new(out / "decision.json", seal)
    print("decision", freeze.digest(seal), flush=True)
    if not seal["eligible"]:
        raise ValueError(f"ineligible replacement {summary['new']['violations']}")
    return seal


if __name__ == "__main__":
    sys.addaudithook(no_network)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "bank", "inputs", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--pin", required=True)
    run(**vars(parser.parse_args()))
