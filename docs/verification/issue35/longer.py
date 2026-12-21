"""Make a single offline page to inspect paired changes across checkpoints."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RELEASE = HERE / "medium"
DATA = (
    "errors-0.csv",
    "errors-5000.csv",
    "errors-10000.csv",
    "duration.json",
    "decision.json",
    "confirmation.json",
    "minority.csv",
    "thresholds.csv",
    "training.csv",
    "losses.csv",
    "hardware.csv",
)
DIGEST = "0182dd695f397ea0560d6cdcae12a833bdcdbde61afd71655466ba67457da6bb"


def render() -> str:
    files = {f: (RELEASE / f).read_bytes() for f in DATA}
    parts = b"".join(hashlib.sha256(file).digest() for file in files.values())
    if hashlib.sha256(parts).hexdigest() != DIGEST:
        raise ValueError("the page only supports the verified medium comparison")
    payload = {
        name.split(".")[0]: (
            list(csv.DictReader(io.StringIO(raw.decode("utf-8"))))
            if name.endswith(".csv")
            else json.loads(raw)
        )
        for name, raw in files.items()
    }
    text = json.dumps(payload, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    html = (HERE / "longer.html.in").read_text(encoding="utf-8")
    if html.count("@@DATA@@") != 1:
        raise ValueError("expected one inline data slot")
    return html.replace("@@DATA@@", text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="fresh filename for the interactive report")
    args = parser.parse_args()
    page = render()
    with args.out.open("x", encoding="utf-8") as file:
        file.write(page)
    print(args.out)
