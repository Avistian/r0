"""Preserve a complete development comparison in readable, digest-checked parts."""

import argparse
import hashlib
import json
from pathlib import Path

import course_errors
import course_replay

NAMES = course_replay.NAMES
META = {
    "split",
    "diagnostic_only",
    "frozen_primary",
    "seal",
    "panel_sha256",
    "seeds",
    "references",
    "errors_sha256",
}
GROUPS = ("checks", "learning", "metric_differences")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def labels(name):
    return [f"paper-v2-{name}-{s}" for s in "ab"]


def check(report, seal):
    if report["seal"] != seal:
        raise ValueError("unmatched study seal")
    d = report["decision"]
    if (
        set(report) != META.union(GROUPS, ("decision", "diagnostics", "reports"))
        or report["split"] != "development"
        or report["diagnostic_only"] is not True
        or report["frozen_primary"] is not None
        or report["seeds"] != [36701, 36702]
        or any(set(report[g]) != set(NAMES) for g in GROUPS)
        or set(report["diagnostics"]) != {*NAMES, "released"}
        or set(report["reports"]) != {"released", *(k for name in NAMES for k in labels(name))}
        or d["missing"]
        or set(d["scores"]) != set(NAMES)
        or sorted(d["ranking"]) != sorted(NAMES)
        or len(d["contrasts"]) != 15
    ):
        raise ValueError("different study or incomplete six-condition cohort")


def parts(report):
    decision = report["decision"]
    retain = {k: v for k, v in decision.items() if k not in ("scores", "contrasts")}
    yield (
        "summary.json",
        dict(
            metadata={k: report[k] for k in META},
            decision=retain,
            released=report["diagnostics"]["released"],
            baseline=report["reports"]["released"],
        ),
    )
    yield "contrasts.json", decision["contrasts"]
    for name in NAMES:
        yield (
            name + ".json",
            dict(
                learning=report["learning"][name],
                checks=report["checks"][name],
                diagnostics=report["diagnostics"][name],
                scores=decision["scores"][name],
                reports={lab: report["reports"][lab] for lab in labels(name)},
            ),
        )
        yield name + "-metrics.json", report["metric_differences"][name]


def unpack(folder):
    def read(name):
        return json.loads((folder / name).read_bytes())

    info = read("summary.json")
    result = dict(
        **info["metadata"],
        decision=dict(info["decision"], contrasts=read("contrasts.json"), scores={}),
        reports={"released": info["baseline"]},
        diagnostics={"released": info["released"]},
        checks={},
        learning={},
        metric_differences={},
    )
    for name in NAMES:
        row = read(name + ".json")
        for group in ("learning", "checks", "diagnostics"):
            result[group][name] = row[group]
        result["metric_differences"][name] = read(name + "-metrics.json")
        result["decision"]["scores"][name] = row["scores"]
        result["reports"].update(row["reports"])
    return result


def verify(report, raw, seal, expected):
    check(report, seal)
    if digest(canonical(report)) != expected or digest(raw) != report["errors_sha256"]:
        raise ValueError("incorrect report or error table digest")
    course_errors.confirm(course_replay.analyze(raw), report)


def load(folder, seal, expected):
    try:
        report = unpack(folder)
        files = {name: canonical(data) for name, data in parts(report)}
        files["errors.csv"] = (folder / "errors.csv").read_bytes()
        if {p.name for p in folder.iterdir()} != set(files) or any(
            (folder / k).is_symlink() or (folder / k).read_bytes() != content
            for k, content in files.items()
        ):
            raise ValueError("changed outcome part")
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError("malformed or missing outcome part") from exc
    verify(report, files["errors.csv"], seal, expected)
    return report


def export(source, errors, folder, seal, expected):
    original = source.read_bytes()
    if digest(original) != expected:
        raise ValueError("different measured report digest")
    report = json.loads(original)
    raw = errors.read_bytes()
    verify(report, raw, seal, expected)
    folder.mkdir()
    for name, part in parts(report):
        with (folder / name).open("xb") as f:
            f.write(canonical(part))
    with (folder / "errors.csv").open("xb") as f:
        f.write(raw)
    if load(folder, seal, expected) != report:
        raise ValueError("unexpected round trip")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--errors", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seal", required=True)
    ap.add_argument("--sha256", required=True)
    args = ap.parse_args()
    export(args.source, args.errors, args.out, args.seal, args.sha256)
    print("verified all six conditions and fifteen pairwise comparisons")
