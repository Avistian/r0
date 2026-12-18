"""Repeat historical and context-only coverage on already frozen training populations."""

import argparse
import sys
from pathlib import Path

import matched_freeze as freeze
import walkthrough_real as real
import walkthrough_reference as reference
import walkthrough_study as study
from context_study import read
from encoding_study import save
from official_reference import no_network


def context_draw(index, selected, exclude):
    observations = [item["obs"] for item in selected]
    study.check_draw(observations, index, exclude)
    return observations


def verify(current, old, keys):
    for key in keys:
        if current[key] != old[key]:
            raise ValueError(f"historical reference moved for {key}")


def inputs(root, key, pool, bank):
    directory = root / "frozen"
    seal = freeze.read_seal(directory, key)
    pairs, exclude = reference.load_pairs(bank)
    control, pins = study.collect(root, pool, exclude)
    if pins != read(root / "walk-study.json")["source_audits"]:
        raise ValueError("different coverage inputs")
    fixed = {name: control[name] for name in ("10000-a", "10000-b", "fresh")}
    for name in freeze.NAMES:
        rows, samples = freeze.read_draw(directory, seal, name)
        fixed[name] = context_draw(rows, samples, exclude)
    return pairs, fixed


def assess(args):
    pairs, draws = inputs(args.root, args.seal, args.pool, args.bank)
    log = args.out.with_suffix(".jsonl")
    controls = ("native", "10000-a", "10000-b", "fresh")
    if args.kind == "historical":
        raw = study.compare(pairs, draws, log)
        earlier = read(args.root / "walk-study.json")
        # Previous reports were serialized to eight decimals by encoding_study.save.
        for k in controls:
            rounded = {t: round(v, 8) for t, v in raw[k]["worst"].items()}
            verify({k: dict(raw[k], worst=rounded)}, earlier["coverage"], (k,))
        result = dict(physical={k: study.composition(v) for k, v in draws.items()}, coverage=raw)
    else:
        data = real.contexts(args.root, args.tables, read(args.control))
        earlier = read(args.root / "walk-real.json")
        verify(data, earlier, ("panel_sha256", "seed_range"))
        values = real.study(data["contexts"], pairs, draws, log)
        for group, row in values.items():
            previous = earlier["results"][group]
            verify(row, previous, ("datasets",))
            current = {k: round(v, 8) for k, v in row["fractions"].items()}
            verify(current, previous["fractions"], ("anchor", *controls))
        result = dict(results=values, panel_sha256=data["panel_sha256"])
    return dict(
        diagnostic_only=True,
        historical_panels=reference.BANK,
        seal=args.seal,
        details=reference.sha(log.read_bytes()),
        **result,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--bank", type=Path, required=True)
    ap.add_argument("--tables", type=Path, required=True)
    ap.add_argument("--control", type=Path, required=True)
    ap.add_argument("--kind", choices=("historical", "contexts"), required=True)
    ap.add_argument("--seal", required=True)
    ap.add_argument("--out", type=Path, required=True)
    sys.addaudithook(no_network)
    args = ap.parse_args()
    save(args.out, assess(args))
