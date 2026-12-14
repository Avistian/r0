"""Measure both limit profiles for each #367 shape and retain every outcome."""

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "generator-width"))
import measure  # noqa: E402
import report  # noqa: E402


def cases():
    for case in measure.cases():
        case["float32"] = True
        if case["limits"] == "production":
            case["production_profile"] = "calibrated-graph-v1"
        yield case


def build(source, out):
    for expected, result in zip(cases(), report.receipts(source), strict=True):
        if any(result.get(key) != value for key, value in expected.items()):
            raise ValueError(f"FP32 case mismatch for {expected}")
        if result["status"] == "COMPLETED":
            for key, record in result["array_hashes"].items():
                if key in ("inputs", "scores", "probabilities") and record["dtype"] != "float32":
                    raise ValueError(f"unexpected {key} precision for {expected}")
    report.run(source, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if not args.replay:
        args.source.mkdir()
        with ThreadPoolExecutor(2) as pool:
            jobs = [(args.source / f"{i:03}.json", case) for i, case in enumerate(cases())]
            list(pool.map(measure.measure, jobs))
    build(args.source, args.out)
