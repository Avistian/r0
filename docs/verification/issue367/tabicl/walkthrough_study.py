"""Paired v6 synthetic coverage on the physical draws behind the training runs."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import walkthrough_inputs as inputs
import walkthrough_reference as reference
from context_study import read
from encoding_study import save
from mixture367 import mixture_schedule as schedules
from mixture367 import training_windows
from official_reference import no_network

MIXES = ("10000", "native45", "history-nine")


def check_draw(records, rows, exclude):
    if len(records) != len(rows):
        raise ValueError("incomplete coverage audit")
    inputs.verify(records, rows)
    reference.disjoint(records, exclude)
    keys = {r["source_sha256"] for r in records}
    if keys & exclude:
        raise ValueError("physical overlap with earlier inputs")
    if len(keys) != len(records):
        raise ValueError("duplicate physical training table")
    for record, row in zip(records, rows, strict=True):
        task = row.get("effective", row["task_type"])
        if (
            record["effective"] != task
            or record["task"] != ("regression" if task == "regression" else "classification")
            or record["accepted"] is not True
        ):
            raise ValueError("different task")


def load(root, pool, arm, exclude=()):
    _, header, rows = inputs.plan(root, pool, arm, 1, 0)
    raw = (root / f"walk-input-{arm}-0.jsonl").read_bytes()
    actual, *records = map(json.loads, raw.splitlines())
    if not raw.endswith(b"\n") or actual != header:
        raise ValueError("different audit provenance")
    check_draw(records, rows, set(exclude))
    return records, reference.sha(raw)


def selected(root, eligible, mixture, letter, exclude):
    label = f"paper-v2-{mixture}-{letter}"
    run = root.parent / label
    if (run / "interrupted").is_dir():
        run /= "interrupted"
    plan = read(run / "schedule.json")
    audit = read(run / "audit.json")
    prior = read(reference.DOC / f"{label}-windows.json")
    key = schedules.digest(plan)
    if (
        key != prior["schedule_sha256"]
        or key != audit["schedule_sha256"]
        or audit["spec"]["seed"] != prior["seed"]
        or prior["physical"] != 10000
    ):
        raise ValueError("different schedule")
    rows = training_windows.sources(plan["training"], audit["spec"])
    if len(rows) != 10000 or Counter(r["arm"] for r in rows) != prior["by_arm"]:
        raise ValueError("unexpected source counts")
    records = [eligible[r["arm"], r["identity"]] for r in rows]
    inputs.verify(records, rows)
    reference.disjoint(records, exclude)
    if len({r["source_sha256"] for r in records}) != len(records):
        raise ValueError("repeated training source")
    return records


def collect(root, pool, exclude, include_fresh=True):
    eligible, pins, draws = {}, {}, {}
    for arm in schedules.ARMS:
        records, pins[arm] = load(root, pool, arm, exclude)
        eligible.update({(arm, r["identity"]): r for r in records})
    for mixture in MIXES:
        for letter in "ab":
            draws[f"{mixture}-{letter}"] = selected(root, eligible, mixture, letter, exclude)
    if include_fresh:
        draws["fresh"], pins["fresh"] = load(root, pool, "fresh", exclude)
        earlier = {r["source_sha256"] for r in eligible.values()}
        if any(r["source_sha256"] in earlier for r in draws["fresh"]):
            raise ValueError("overlap with earlier training sources")
    return draws, pins


def composition(rows):
    return dict(
        tasks=Counter(r["effective"] for r in rows),
        missing=sum(r["support_missing"] > 0 for r in rows),
        typed=sum(r["categorical"] > 0 for r in rows),
        wide=sum(r["features"]["width"] > 64 for r in rows),
        narrow=sum(r["features"]["width"] <= 4 for r in rows),
        rare=sum(r["effective"] == "binary" and r["minority"] < 0.2 * 3072 for r in rows),
        low_diversity=sum(r["distinct"] < 1536 or r["window_min"] < 384 for r in rows),
        difficulty=inputs.difficulty(rows),
    )


def compare(pairs, draws, log):
    targets = reference.catalogue()
    results = defaultdict(list)
    with log.open("x") as stream:
        for n, (record, anchor, baseline) in enumerate(pairs, 1):
            values = reference.measure(anchor, baseline, draws, targets)
            reference.verify(record, values["native"])
            for name, result in values.items():
                results[name].append(result)
            entry = dict(seed=record["seed"], values=values)
            print(json.dumps(entry, allow_nan=False), file=stream, flush=True)
            print(f"panels={n}/32 seed={record['seed']}", flush=True)
    return {name: reference.summarize(values) for name, values in results.items()}


def study(bank, root, pool, out, *, include_fresh=True):
    pairs, exclude = reference.load_pairs(bank)
    draws, pins = collect(root, pool, exclude, include_fresh)
    log = out.with_suffix(".jsonl")
    results = compare(pairs, draws, log)
    return dict(
        diagnostic_only=True,
        historical_panels=reference.BANK,
        source_audits=pins,
        details=reference.sha(log.read_bytes()),
        physical={k: composition(v) for k, v in draws.items()},
        coverage=results,
    )


if __name__ == "__main__":
    sys.addaudithook(no_network)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prior-only", action="store_true")
    args = parser.parse_args()
    save(
        args.out,
        study(args.bank, args.root, args.pool, args.out, include_fresh=not args.prior_only),
    )
