"""Read one completed native timing probe. Never authorize a launch."""

import argparse
import math
from pathlib import Path

from evidence367 import parse, require


def read_gate(m):
    require(
        m["status"] == "COMPLETED" and m["arm"] == "native" and m["probe"] is True,
        "need a completed native probe",
    )
    require(
        m["steps"] == 200 and m["batch_datasets"] == 4 and m["tasks"] == 800,
        "need the 200-update batch-four probe",
    )
    for field in ("tables_per_second", "wait_fraction", "mfu", "peak_gib"):
        value = m[field]
        require(
            type(value) in (float, int) and math.isfinite(value) and value >= 0,
            f"missing or invalid {field}",
        )
    require(m["peak_gib"] > 0 and m["wait_fraction"] <= 1, "invalid memory or wait")
    active, wide, full = (m[k] for k in ("max_active", "above_256", "at_512"))
    require(
        all(type(v) is int for v in (active, wide, full))
        and 1 <= active <= 512
        and 0 <= full <= wide <= 800
        and (active > 256) == bool(wide)
        and (active == 512) == bool(full),
        "inconsistent width counts",
    )
    print(f"MEASURED max_active={active} above_256={wide} at_512={full}")
    print("The first 800 pinned tables do not test widths above 64.")
    require(active <= 64, "unexpected width for the pinned native prefix")
    passed = True
    if m.get("execution_profile") == "a100-context-v2":
        for task in ("binary", "regression"):
            ratio = m["context_ratios"][task]
            require(type(ratio) in (float, int) and 0 <= ratio < 1, f"failed {task} context check")
            print(f"MEASURED {task}_ratio={ratio} PASS")
    for field, ok in (
        ("tables_per_second", m["tables_per_second"] >= 3),
        ("wait_fraction", m["wait_fraction"] < 0.05),
        ("peak_gib", m["peak_gib"] < 64),
    ):
        print(f"MEASURED {field}={m[field]} {'PASS' if ok else 'FAIL'}")
        passed &= ok
    print(f"MEASURED mfu={m['mfu']}")
    if m["mfu"] < 0.30:
        print("MFU below floor - waived for #367")
        if m["wait_fraction"] < 0.05:
            print(
                "Low reader wait suggests the training thread (packing) is the likely limit. "
                "A GPU trace is needed to confirm it."
            )
    else:
        print("MFU PASS")
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurement", type=Path)
    try:
        ok = read_gate(parse(parser.parse_args().measurement.read_bytes()))
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as error:
        print("FAIL", error)
        return 2
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
