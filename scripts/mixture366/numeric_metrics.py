"""Join quality, learnable support, breadth, concentration and generation diagnostics."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from effective import report, write_csv
from numeric_validation import PAIRS
from portfolio import ledger


def run(root):
    results = []
    for pair in PAIRS:
        folder = root / f"audit-{pair[0]}"
        records = {
            r["breadth"]["identity"]: r["breadth"]
            for seed in pair
            for r in ledger(root / str(seed) / "choices.jsonl")
        }
        stats = json.loads((folder / "stats.json").read_bytes())
        panels = [json.loads((folder / f"{seed}.json").read_bytes()) for seed in pair]
        for name, s in stats.items():
            with (folder / f"{name}-delivery.csv").open() as stream:
                selected = [
                    records[r["identity"]] for r in csv.DictReader(stream) if int(r["delivered"])
                ]
            if len(selected) != 1008 or len(records) != 2400:
                raise ValueError("unexpected population")
            diversity = report(selected)
            shape = diversity["structure"]
            clusters = diversity["behavior"]["0.05"]
            row = dict(
                inventory=pair[0],
                policy=name,
                **s["counts"],
                original=s["shares"][0],
                curved=s["shares"][1],
                other=s["shares"][2],
                near_pairs=s["pairs"],
                hard=s["hard"],
                useful=s["useful"],
                structural_cells=shape["cells"],
                effective_structure=shape["entropy"],
                clusters=clusters["cells"],
                effective_clusters=clusters["entropy"],
                largest_cluster=clusters["largest"],
                mixed_clusters=diversity["mixed_clusters"],
                expected_clusters_at_500=clusters["curve"]["500"],
            )
            for t in ("classification", "regression"):
                for group, field in [
                    ("after", "outside_learnable"),
                    ("sensitivity", "behavior"),
                    ("sensitivity", "joint"),
                ]:
                    row[t + "_" + field] = round(mean(p[name][group][t][field] for p in panels), 6)
            results.append(row)
    write_csv(root / "metrics.csv", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
