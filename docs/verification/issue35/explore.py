"""Generate one portable local lesson with the frozen #35 scores and illustrations."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCES = (
    "small/decision.json",
    "small/errors-5000.csv",
    "small/effects.svg",
    "intervention.svg",
    "small/calibration.svg",
    "small/residuals.svg",
)
# Tie the interpretations in the lesson to this exact public comparison.
DIGEST = "8a10e7c44da3e6784028ef245dcb64258c48b90b49b34fe350656c81ba5141fe"


def render() -> str:
    sources = [(HERE / name).read_bytes() for name in SOURCES]
    digest = hashlib.sha256(b"".join(hashlib.sha256(data).digest() for data in sources))
    if digest.hexdigest() != DIGEST:
        raise ValueError("the lesson is only for the published paired comparison")
    result, errors, *figures = (data.decode("utf-8") for data in sources)
    rows = list(csv.DictReader(io.StringIO(errors)))
    payload = json.dumps(
        {"cells": json.loads(result)["cells"], "rows": rows}, separators=(",", ":")
    ).replace("<", "\\u003c")
    html = (HERE / "screen.html.in").read_text(encoding="utf-8")
    for marker, data in zip(
        ("DATA", "EFFECTS", "REPAIR", "CALIBRATION", "RESIDUALS"), [payload, *figures], strict=True
    ):
        token = f"@@{marker}@@"
        if html.count(token) != 1:
            raise ValueError(f"expected exactly one {marker} placeholder")
        html = html.replace(token, data)
    return html


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="fresh path for a standalone HTML file")
    args = parser.parse_args()
    page = render()
    with args.out.open("x", encoding="utf-8") as file:
        file.write(page)
    print(args.out)
