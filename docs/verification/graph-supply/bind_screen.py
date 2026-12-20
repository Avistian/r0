"""Confirm that enabling a support check leaves all scheduled training work intact."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from graph_supply.curriculum import Layout


def verify(control, candidate, out):
    if (
        hashlib.sha256(control).hexdigest()
        != "719159c71c8b67a81984dd5ac7c7bd7357bc130636bb21dd1d3c27e22f22d61d"
    ):
        raise ValueError("unrecognized base training plan")
    windows = Layout((49_057_200, 822_400, 120_400), 3670001).windows()
    compared = []
    old = map(json.loads, control.splitlines())
    new = map(json.loads, candidate.splitlines())
    for window, baseline, actual in zip(windows, old, new, strict=True):
        stage = window.stage
        if not compared or compared[-1]["stage"] != stage:
            compared.append(
                dict(
                    stage=stage,
                    tables=0,
                    windows=0,
                    changed=0,
                    version="off",
                    first_sha256=actual["shape_sha256"],
                    inventory_sha256=hashlib.sha256(candidate).hexdigest(),
                )
            )
        row = compared[-1]
        previous = baseline.pop("shape_sha256")
        identity = actual.pop("shape_sha256")
        if baseline != actual or ((identity != previous) != (stage == "A")):
            raise ValueError("changed workload or wrong version")
        if row["windows"] == 0 or window.count < {"A": 40_000, "B": 2_400, "C": 1_200}[stage]:
            opts = dict(recipe="C128M6", screened=True, measured=True, balanced=True)
            case = window.case(**opts)
            if identity != window.identity(case.series(), **opts):
                raise ValueError("unmatched shape commitment")
            row["version"] = getattr(case, "quality_version", "off")
        row["windows"] += 1
        row["tables"] += window.count
        row["changed"] += int(identity != previous)
    with out.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, compared[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(compared)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "candidate", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    verify(args.control.read_bytes(), args.candidate.read_bytes(), args.out)
