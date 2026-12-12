"""Reconcile replay identities and report the decision alongside transfer sensitivity."""

import argparse
import csv
import json
from pathlib import Path

from balance_decision import evaluate, winner
from breadth_audit import load_test
from confirm import digest
from effective import write_csv
from numeric_validation import OFFSETS, PAIRS, packet, select
from report import summary
from robust_control import SOURCE
from robust_report import save
from upstream import ARCHIVE, PIN


def read(path):
    return json.loads(path.read_bytes())


def run(root):
    frozen = packet(root)
    decision = read(root / "decision.json")
    transfer = read(root / "split/manifest.json")
    for filename, value in transfer["files"].items():
        if digest(root / "split" / filename) != value:
            raise ValueError("unmatched transfer split")
    with (root / "split/stability.csv").open() as stream:
        split = {(row["policy"], int(row["seed"])): row for row in csv.DictReader(stream)}
    if len(split) != 44:
        raise ValueError("incomplete transfer scores")
    stats = []
    reports = []
    samples = []
    sources = set()
    files = {}
    for pair in PAIRS:
        folder = root / f"audit-{pair[0]}"
        panels, raw = load_test(root, pair, frozen["plans"], offsets=OFFSETS)
        candidates = raw["breadth"]
        rows = candidates + [r for panel in panels for part in panel for r in part]
        for r in rows:
            if r["sha256"] in sources:
                raise ValueError("duplicate confirmation source")
            sources.add(r["sha256"])
        data = read(folder / "stats.json")
        for name, items in select(candidates, frozen).items():
            path = folder / f"{name}-delivery.csv"
            with path.open() as stream:
                records = list(csv.DictReader(stream))
            ids = {r["identity"] for r in items}
            expected = []
            for row, entry in zip(candidates, records, strict=True):
                keep = row["identity"] in ids
                if list(entry.values()) != [
                    str(row["address"]),
                    row["identity"],
                    str(int(row["accepted"])),
                    str(int(keep)),
                ]:
                    raise ValueError("changed delivery")
                expected.append(dict(row, delivered=keep))
            if data[name]["counts"] != summary(expected):
                raise ValueError("changed raw counts")
            files[str(path.relative_to(root))] = digest(path)
        stats.append(data)
        for seed in pair:
            panel = read(folder / f"{seed}.json")
            reports.append(panel)
            for name, r in panel.items():
                for t in ("classification", "regression"):
                    samples.append(
                        dict(seed=seed, policy=name, task=t, **r["after"][t], **r["sensitivity"][t])
                    )
    if len(sources) != 14400:
        raise ValueError("missing sources")
    records = []
    results = {}
    for name in stats[0]:
        result = evaluate(
            [s[name]["counts"] for s in stats],
            [p[name] for p in reports],
            [s[name]["shares"] for s in stats],
        )
        results[name] = result
        expected = decision["results"][name]
        if any(result[key] != expected[key] for key in result):
            raise ValueError("decision mismatch")
        checks = [split[name, seed] for seed in OFFSETS]
        records.append(
            dict(
                policy=name,
                eligible=int(result["eligible"]),
                clf=result["classification"]["primary"],
                clf10=result["classification"]["lower"],
                reg=result["regression"]["primary"],
                reg10=result["regression"]["lower"],
                probe=result["min_behavior"],
                reserved_clf=min(float(r[k]) for r in checks for k in ("clf", "clf10")),
                reserved_reg=min(float(r[k]) for r in checks for k in ("reg", "reg10")),
                **expected["external"],
            )
        )
    selected = winner(results, "mix")
    if selected != decision["selection"]:
        raise ValueError("unexpected winner")
    write_csv(root / "panels.csv", samples)
    write_csv(root / "scorecard.csv", records)
    save(
        root / "replay.json",
        dict(
            version="numeric-366-v1",
            production="HOLD",
            selection=selected,
            unique_sources=len(sources),
            freeze=digest(root / "frozen.json"),
            weights=digest(SOURCE / "incumbent.json"),
            source_commit=PIN,
            source_archive=ARCHIVE,
            rows=1024,
            context=614,
            requested_widths=[8, 16, 32, 64],
            seed_base=3660000,
            proposals=2400,
            delivered=1008,
            consumption="NOT_MEASURED",
            files=files,
            decision=digest(root / "decision.json"),
            split=digest(root / "split/manifest.json"),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
