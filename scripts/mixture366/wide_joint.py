"""Generate wider candidates in an isolated offline bank. Never retry a refused draw."""

import argparse
import json
import os
import warnings
from pathlib import Path

from confirm import digest
from robust_control import SOURCE
from robust_report import save
from screen import schedule
from upstream import install, produce
from width_draw import probe

WIDTHS = (96, 192, 384, 512)


def jobs(j):
    if j not in range(64):
        raise ValueError("bad inventory")
    start = 600000 + j * 120
    return [
        (i, f, k, WIDTHS[i % 4])
        for i, f, k in sorted(schedule(SOURCE / "incumbent.json", start - 6000))[:120]
    ]


def generate(o, j):
    root = o / f"wide{j}"
    raw = root / "native"
    raw.mkdir(parents=True)
    file = root / "probe.jsonl"
    with file.open("x") as h:
        for i, f, k, w in jobs(j):
            produce((raw, i), widths=WIDTHS)
            info = json.loads((raw / f"{i}.json").read_bytes())
            if "error" in info:
                row = info
            else:
                row = probe((root, i, f, k), widths=WIDTHS)
                row["operation"] = "native" if f == "graph-augmented" and i % 3 == 0 else "curved"
            print(json.dumps(row, allow_nan=False), file=h, flush=True)
            print(j, i, w, info.get("active"), info.get("error"), flush=True)
    save(
        root / "receipt.json",
        dict(records=digest(file), settings=digest(SOURCE / "incumbent.json")),
    )


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("first", type=int)
    p.add_argument("end", type=int)
    args = p.parse_args()
    if os.environ.get("PYTHONHASHSEED") != "0":
        p.error("set PYTHONHASHSEED=0")
    install(args.source.resolve())
    for j in range(args.first, args.end):
        generate(args.out, j)
