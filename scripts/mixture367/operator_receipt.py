"""Write a new cost receipt using the pilot timer and operator-supplied USD amounts."""

import argparse
import json
from pathlib import Path

from decide import DRAWS
from evidence367 import name, number, parse, require
from pilot_costs import usd


def receipt(m, observed, hourly, source, extra):
    probe = m["probe"]
    require(
        type(probe) is bool
        and m["status"] == "COMPLETED"
        and m["arm"] in DRAWS
        and (not probe or m["arm"] == "native")
        and m["steps"] == (200 if probe else 2500)
        and m["batch_datasets"] == 4
        and m["tasks"] == 4 * m["steps"]
        and m["examples"] == 1024 * m["tasks"]
        and number(m["seconds"]) > 0,
        "expected completed batch-four measurement",
    )
    require(usd(observed) > 0, "positive observed cost required")
    result = dict(
        arm=m["arm"],
        run_id=name(m["run_id"]),
        status="MEASURED",
        updates=m["steps"],
        batch_datasets=4,
        rows=4096,
        context_rows=3072,
        max_features=512,
        seconds=m["seconds"],
        observed_usd=float(observed),
    )
    if probe:
        require(hourly and extra and usd(hourly) > 0, "provide hourly rate and extras")
        result.update(
            usd_per_hour=float(hourly),
            rate_source=name(source),
            extra_usd_per_run=float(usd(extra)),
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurement", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--observed-usd", required=True)
    parser.add_argument("--usd-per-hour")
    parser.add_argument("--rate-source")
    parser.add_argument("--extra-usd-per-run")
    args = parser.parse_args()
    try:
        result = receipt(
            parse(args.measurement.read_bytes()),
            args.observed_usd,
            args.usd_per_hour,
            args.rate_source,
            args.extra_usd_per_run,
        )
        with args.out.open("x") as stream:
            print(json.dumps(result, allow_nan=False), file=stream)
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
