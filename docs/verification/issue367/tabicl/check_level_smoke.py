"""Verify the ten offline smoke summaries and refuse their use as a complete comparison."""

import csv
import json
from collections import Counter
from pathlib import Path

import level_results as results

ROOT = Path(__file__).parent
SIGNATURE = "83a9025a29510b9272d362545c99a263e17d55cc959f31f7f22e978ebe7b8fdf"
POSITIONS = [60000, 60002, 60009, 60013, 60020]


def verify(folder):
    receipt = json.loads(results.read(folder / "manifest.json", SIGNATURE))
    if receipt["smoke"] is not True:
        raise ValueError("expected smoke tests")
    try:
        results.analyze(folder, SIGNATURE)
    except ValueError as exc:
        if str(exc) != "expected the complete pilot":
            raise
    else:
        raise ValueError("accepted a partial pilot")
    arms = {}
    controls = {}
    for mode in results.MODES:
        info = receipt["modes"][mode]
        raw = results.read(folder / (mode + ".csv"), info["file"])
        stream = csv.reader(raw.splitlines())
        if next(stream) != [*results.DESIGN, *results.COUNTS]:
            raise ValueError("unexpected columns")
        counts = Counter()
        for row, i in zip(stream, POSITIONS, strict=True):
            values = results.check(row, mode, i)
            if values is None:
                raise ValueError("missing accepted file")
            if row[2] == "0" and controls.setdefault(i, values) != values:
                raise ValueError("different control")
            counts.update(values)
            counts.update(
                planned=int(row[4]),
                attempts=int(row[5]),
                accepted=int(row[6]),
                seconds=float(row[7]),
                large_tables=int(values["tables_over_capacity"] > 0),
            )
        if counts["attempts"] - counts["accepted"] != sum(info["rejected"].values()):
            raise ValueError("different refusal counts")
        arms[mode] = counts
    if set(controls) != {60000}:
        raise ValueError("unexpected control")
    return arms


if __name__ == "__main__":
    print(json.dumps(verify(ROOT / "level-smoke"), indent=2, sort_keys=True))
