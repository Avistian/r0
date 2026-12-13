"""Measure the combined #367 CPU profiles, or reconcile retained results offline."""

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "generator-width"))
import measure  # noqa: E402
import report  # noqa: E402


def cases():
    for case in measure.cases():
        case.update(row_chunked=True, float32=True)
        if case["limits"] == "production":
            case["production_profile"] = (
                "mitra-fit128-v1"
                if case["family"].startswith("fitted-tree/")
                else "bounded-fanin-v1"
            )
        yield case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, help="Measure into a new source folder")
    args = parser.parse_args()
    if args.workers is not None:
        args.source.mkdir()
        jobs = [(args.source / f"{i:03}.json", case) for i, case in enumerate(cases())]
        with ThreadPoolExecutor(args.workers) as pool:
            list(pool.map(measure.measure, jobs))
    for case, result in zip(cases(), report.receipts(args.source), strict=True):
        if any(result.get(key) != value for key, value in case.items()):
            raise ValueError(f"case mismatch for {case}")
        if result["status"] == "COMPLETED":
            for key, record in result["array_hashes"].items():
                dtype = record["dtype"]
                if dtype.startswith("float") and dtype != "float32":
                    raise ValueError(f"unexpected {key} precision for {case}")
    report.run(args.source, args.out)


if __name__ == "__main__":
    main()
