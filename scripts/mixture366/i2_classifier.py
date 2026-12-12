"""Supplemental classification witness for reconstructed I2, separate from the speed gate."""

import argparse
import json
import warnings
from collections import Counter
from pathlib import Path

from confirm import digest
from measure import measure
from report import summary

if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    rows = []
    for i in range(1, 73, 3):
        receipt = measure((root, "i2", i))
        if receipt["seed"] != 366 or receipt["index"] != i or not receipt["classes"]:
            raise ValueError("unexpected draw")
        rows.append(receipt)
    path = root / "classification.jsonl"
    with path.open("x") as f:
        for record in rows:
            print(json.dumps(record, allow_nan=False), file=f)
    print(
        json.dumps(
            dict(
                counts=summary(rows),
                ledger=digest(path),
                reasons=Counter(r.get("reason", r.get("error", "").split(":")[0]) for r in rows),
                timings=[[r["index"], r["width"], r["seconds"], r["accepted"]] for r in rows],
            ),
            indent=1,
            allow_nan=False,
        )
    )
