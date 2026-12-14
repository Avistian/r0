"""Recompute paired #367 scores from pinned local evidence. Emit only aggregate differences."""

import argparse
import json
from pathlib import Path

from r0.modules.comparison import audit_arena_pair


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("--reference", "--candidate"):
        parser.add_argument(
            name, required=True, nargs=3, metavar=("REPORT", "REPORT_SHA256", "QUERIES")
        )
    parser.add_argument("--out", type=Path, required=True, help="New local JSON file")
    args = parser.parse_args(argv)

    def inputs(values):
        return Path(values[0]), values[1], Path(values[2])

    try:
        audit = audit_arena_pair(inputs(args.reference), inputs(args.candidate))
    except (ValueError, TypeError, KeyError, OSError) as exc:
        # Keep malformed values and private filenames out of worker logs.
        parser.error(f"paired evidence rejected ({type(exc).__name__})")
    with args.out.open("x") as stream:
        print(json.dumps(audit, allow_nan=False, sort_keys=True, indent=2), file=stream)
    print(
        f"{audit['status']} queries={audit['matched_queries']} "
        f"primary_delta={audit['primary_delta']}"
    )
    return 0 if audit["status"] == "SCORED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
