"""Read digest-pinned local records. Produce a new descriptive report only."""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def number(value):
    require(type(value) in (float, int) and math.isfinite(value) and value >= 0, "invalid number")
    return value


def name(value):
    require(isinstance(value, str) and value.strip(), "empty identifier")
    return value


def digest(value):
    require(re.fullmatch("[a-f0-9]{64}", name(value)), "invalid digest")
    return value


def parse(raw):
    def unique(items):
        result = dict(items)
        require(len(items) == len(result), "duplicate JSON key")
        return result

    obj = json.loads(raw, object_pairs_hook=unique)
    require(isinstance(obj, dict), "expected an object")
    return obj


def checked(root, path, pin):
    file = (root / path).resolve()
    require(file.is_relative_to(root.resolve()) and file.is_file(), "missing local record")
    data = file.read_bytes()
    require(hashlib.sha256(data).hexdigest() == digest(pin), "record digest mismatch")
    return data


def record(root, entry, kind):
    return parse(checked(root, entry[kind], entry[kind + "_sha256"]))


def cli(analyze):
    parser = argparse.ArgumentParser(description=analyze.__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.plan.parent
    try:
        plan = parse(checked(root, args.plan.name, args.sha256))
        report = analyze(root, plan)
        json.dumps(report, allow_nan=False)
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError, AttributeError) as error:
        report = dict(status="INVALID", reason=str(error))
    report.update(plan_sha256=args.sha256, launch_authorized=False, decision="NOT_ASSESSED")
    with args.out.open("x") as stream:
        print(json.dumps(report, allow_nan=False, sort_keys=True, indent=2), file=stream)
    raise SystemExit(2 if report["status"] == "INVALID" else 0)
