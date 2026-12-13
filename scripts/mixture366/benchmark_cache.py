"""Project only ten approved, pinned ARFFs into a local predictor pack."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
from benchmark_sources import ROOT, catalogs, status, verify
from confirm import digest
from effective import write_csv
from local_extension import matrix
from paired_report import csv_rows

CACHE = "0fa21b32742217325fe40ac998d0929c280252d22397bdebd0190f14dba14450"


def project(path, target, quote):
    # These pinned dense ARFFs all put the target last. Discard it before decoding.
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        fields = []
        for line in stream:
            if line.lower().startswith("@attribute"):
                fields.append(line.strip().split(maxsplit=2)[1:])
            if line.lower().startswith("@data"):
                break
        if fields.pop()[0].strip("'") != target:
            raise ValueError("unexpected target position")
        nominal = [i for i, (_, kind) in enumerate(fields) if kind.startswith("{")]
        rows = []
        for values in csv.reader(stream, quotechar=quote, skipinitialspace=True):
            if not values or values[0].startswith("%"):
                continue
            if len(values) != len(fields) + 1:
                raise ValueError("invalid ARFF row")
            rows.append(values[:-1])
    return matrix(rows, nominal), nominal


def pack(openml, sklearn_data, out):
    verify(ROOT / "cache.csv", CACHE)
    scope = catalogs()
    out.mkdir()
    records = []
    for pin in csv_rows(ROOT / "cache.csv"):
        did = int(pin["dataset"])
        row = scope[did]
        if status(row, {}) != "MISSING":
            raise ValueError("ineligible cache entry")
        chess = sklearn_data / "tests/data/openml/id_3"
        meta = chess / "api-v1-jd-3.json.gz" if did == 3 else openml / f"api/v1/json/data/{did}.gz"
        verify(meta, pin["meta_sha256"])
        with gzip.open(meta) as stream:
            card = json.load(stream)["data_set_description"]
        if int(card["id"]) != did or card.get("ignore_attribute") or card.get("row_id_attribute"):
            raise ValueError("unexpected OpenML schema")
        source = (
            chess / "data-v1-dl-3.arff.gz"
            if did == 3
            else openml / f"data/v1/download/{card['file_id']}/{card['name']}.arff.gz"
        )
        verify(source, pin["source_sha256"])
        x, nominal = project(source, card["default_target_attribute"], '"' if did == 40975 else "'")
        if x.shape != (row["rows"], row["predictors"]):
            raise ValueError("unexpected local feature shape")
        path = out / f"{did}.npy"
        np.save(path, x, allow_pickle=False)
        records.append(
            dict(
                dataset=did,
                origin=card["name"],
                version=card["version"],
                source_sha256=pin["source_sha256"],
                sha256=digest(path),
                nominal=" ".join(map(str, nominal)),
                clearance="public-features-only",
            )
        )
    write_csv(out / "manifest.csv", records)
    print(digest(out / "manifest.csv"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("openml", "sklearn_data", "out"):
        p.add_argument(key, type=Path)
    pack(**vars(p.parse_args()))
