"""Validate complete nested-context reports and publish only their synthetic loss tables."""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import support_comparison as compare
import support_curve as curve
from official_reference import no_network


def errors(rows, field):
    values = []
    for r in rows:
        block = r[field]
        if (
            not isinstance(block, list)
            or len(block) != 4
            or any(
                type(x) not in (int, float)
                or not math.isfinite(x)
                or x < 0
                or (r["task"] != "regression" and x > 2.00001)
                or (field == "constant" and x == 0)
                for x in block
            )
        ):
            raise ValueError(f"invalid {field} loss")
        values.append(block)
    return np.asarray(values, dtype=float)


def validate(label, report, previous):
    rows = report["rows"]
    if (
        report["diagnostic_only"] is not True
        or report["label"] != label
        or report["split"] != "synthetic"
        or report["weights"] != curve.WEIGHTS[label]
        or report["panel"] != curve.EXTENDED
        or report["panel"] != compare.PANEL
        or report["original"] != curve.EARLIER
        or report["lengths"] != list(compare.LENGTHS)
    ):
        raise ValueError("unverified input metadata")
    if [(r["task"], r["family"], r["draw"]) for r in rows] != compare.KEYS:
        raise ValueError("unverified keys")
    if curve.digest([r["identity"] for r in rows]) != compare.PANEL:
        raise ValueError("unverified panel identities")
    constant, loss = errors(rows, "constant"), errors(rows, "loss")
    for i, anchor in enumerate(previous):
        if constant[i, :2].tolist() != [anchor["short_constant"], anchor["long_constant"]]:
            raise ValueError("different original constants")
        if label == "released" and not np.allclose(
            loss[i, :2], [anchor["short"], anchor["long"]], rtol=1e-6, atol=1e-8
        ):
            raise ValueError("released weights differ from the anchor")
    return constant, loss


def export(previous, runs, out):
    labels = [r[0] for r in runs]
    if len(set(labels)) != len(labels):
        raise ValueError("repeated run")
    compare.groups(labels)
    if len(previous) != len(compare.KEYS):
        raise ValueError("unverified original panel")
    constants = None
    values = {}
    manifest = {}
    for label, path, pin in runs:
        report = json.loads(compare.verified(Path(path), pin))
        here, values[label] = validate(label, report, previous)
        if constants is None:
            constants = here
        elif not np.array_equal(constants, here):
            raise ValueError("different constants across runs")
        manifest[label] = dict(report=pin, weights=report["weights"])
    out.mkdir()
    compare.write_errors(out / "constants.csv", constants)
    for label, loss in values.items():
        path = out / (label + ".csv")
        compare.write_errors(path, loss)
        manifest[label]["csv"] = compare.sha(path)
    body = dict(
        original=curve.EARLIER,
        anchor=curve.ANCHOR,
        panel=compare.PANEL,
        lengths=compare.LENGTHS,
        constants=compare.sha(out / "constants.csv"),
        runs=manifest,
    )
    receipt = out / "manifest.json"
    receipt.write_text(json.dumps(body, sort_keys=True, indent=2, allow_nan=False) + "\n")
    pin = compare.sha(receipt)
    compare.read(out, pin)
    return pin


if __name__ == "__main__":
    sys.addaudithook(no_network)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--run", action="append", nargs=3, metavar=("LABEL", "PATH", "SHA256"), required=True
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print("verified manifest", export(curve.reference(args.root), args.run, args.out))
