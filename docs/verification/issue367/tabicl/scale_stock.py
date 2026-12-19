"""Audit the remaining supply after one corrected draw using physical sources once."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).parent / "context-catalog"
STOCK = "9bfe55db9b1057987c860b7cc580624ce3a5534f6200fb54aad1fda6bd83afc8"
PROOF = "015f469fc80a6faf420fac70d8de272277eb6e64ae3dda25df0866d51894e361"
SELECTED = "35d3d02d96e092df8e61f9416507edfd0e5d5e8ab702159a6a269fe12be4c778"
GRAPH = ("fresh", "supplement", "wide", "rare")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path, expected):
    raw = path.read_bytes()
    if sha(raw) != expected:
        raise ValueError(f"unmatched source {path.name}")
    return json.loads(raw)


def members(path, arm, header, seal):
    raw = path.read_bytes()
    if sha(raw) != header["rows_sha256"]:
        raise ValueError("unapproved context file")
    first, *items = raw.splitlines()
    info = json.loads(first)
    if (
        info["arm"] != arm
        or info["seal"] != seal
        or len(items) != info["size"]
        or len(items) != header["count"]
    ):
        raise ValueError("unmatched provenance")
    for line in items:
        entry = json.loads(line)
        base = entry["base"]
        code = base["selection_sha256"]
        alt = entry.get("variant")
        allowed = alt is not None and "rejected" not in alt
        masked = int(sha(b"mask-367-v1" + bytes.fromhex(code))[:8], 16) % 100 < 6
        candidate = alt if allowed and masked else base
        if any(
            candidate[k] != base[k]
            for k in ("source_sha256", "selection_sha256", "classes", "minority")
        ):
            raise ValueError("mask changed a task")
        yield dict(
            arm=arm,
            source=base["source_sha256"],
            key=code,
            k=base["classes"],
            small=base["classes"] == 2 and base["minority"] <= 612,
            easy=base["classes"] == 2 and candidate["quality"]["simple"],
            low=base["classes"] == 0 and candidate["quality"]["targets"] <= 2,
            width=base["features"]["width"],
            file=candidate["sha256"],
            masked=candidate is not base,
            categories=candidate["categorical"] > 0,
            missing=bool(candidate["support_missing"]),
            identity=candidate["identity"],
        )


def owner(items):
    if len(items) == 1:
        return items[0]
    pairs = sorted((r["arm"], r["key"]) for r in items)
    if [name for name, _ in pairs] != ["history", "nine-wide"]:
        raise ValueError("unexpected duplicate source")
    encoded = json.dumps(pairs, separators=(",", ":")).encode()
    chosen = int(sha(b"owner-367-v1" + hashlib.sha256(encoded).digest())[:8], 16) % 2
    return next(row for row in items if row["arm"] == pairs[chosen][0])


def group(item):
    name = "graphs" if item["arm"] in GRAPH else item["arm"]
    k = item["k"]
    level = "regression" if k == 0 else f"class_{k}"
    if name == "graphs" and k == 2:
        level = "binary_rare" if item["small"] else "binary_other"
    return name, level


def audit(rows, assigned):
    used = {row["source_sha256"]: row for row in assigned}
    if len(used) != len(assigned) or len(used) != 10000:
        raise ValueError("incomplete or duplicated selection")
    supply, selected = Counter(), Counter()
    easy, low = Counter(), Counter()
    for entry in rows:
        key = group(entry)
        supply[key] += 1
        if entry["source"] not in used:
            easy[key] += int(entry["easy"])
            low[key] += int(entry["low"])
            continue
        row = used[entry["source"]]
        origin = "supplement" if entry["arm"] == "wide" else entry["arm"]
        if (row["origin"], row["classes"], row["active"], row["sha256"], row["identity"]) != (
            origin,
            entry["k"],
            entry["width"],
            entry["file"],
            entry["identity"],
        ):
            raise ValueError("different selected source")
        selected[key] += 1
    if sum(selected.values()) != 10000 or set(supply) != set(selected):
        raise ValueError("incomplete assigned population")
    return [
        dict(
            family=family,
            task=task,
            first=selected[family, task],
            eligible=supply[family, task],
            left=supply[family, task] - selected[family, task],
            simple=easy[family, task],
            two_levels=low[family, task],
        )
        for family, task in sorted(selected)
    ]


def inventory(measured, index):
    proof = read(ROOT / "context-replay.json", PROOF)
    groups = defaultdict(list)
    for name, evidence in proof["inputs"].items():
        for item in members(measured / name / "rows.jsonl", name, evidence, proof["original_seal"]):
            groups[item["source"]].append(item)
    entries = [owner(items) for items in groups.values()]
    if (
        len(entries) != proof["physical_sources"]
        or Counter(r["arm"] for r in entries) != proof["ownership"]
        or len({r["key"] for r in entries}) != len(entries)
    ):
        raise ValueError("different physical population or ownership")
    return audit(entries, read(index, SELECTED))


def analyze(entries):
    """Count optimistic ceilings. New examples are assumed to pass all quality checks."""
    data = {}
    for row in entries:
        name, task = row["family"], row["task"]
        key = name, task
        used, eligible, left, simple, low = (
            int(row[c]) for c in ("first", "eligible", "left", "simple", "two_levels")
        )
        if (
            key in data
            or used <= 0
            or used + left != eligible
            or min(simple, low) < 0
            or simple + low > left
            or (simple and task not in ("binary_rare", "binary_other", "class_2"))
            or (low and task != "regression")
        ):
            raise ValueError("invalid or duplicate inventory row")
        data[key] = (used, left, simple, low)
    if len(data) != 51 or tuple(map(sum, zip(*data.values(), strict=True)))[:2] != (10000, 19833):
        raise ValueError("incomplete inventory")
    deficits = {}
    easy = low = 0
    for (name, task), (used, left, n_simple, n_two) in data.items():
        covered = min(used, left)
        if used > covered:
            deficits[f"{name}/{task}"] = used - covered
        easy += max(0, covered - (left - n_simple))
        low += max(0, covered - (left - n_two))
    short = sum(deficits.values())
    return dict(
        by_cell=deficits,
        short=short,
        max_filled=10000 - short,
        simple_at_max=easy,
        two_levels_at_max=low,
        minimum_new=short + max(0, easy - 166) + max(0, low - 33),
    )


def load():
    import io

    contents = (ROOT / "scale-stock.csv").read_bytes()
    if sha(contents) != STOCK:
        raise ValueError("the inventory changed")
    return analyze(csv.DictReader(io.StringIO(contents.decode("utf-8"))))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    command = p.add_subparsers(dest="command")
    export = command.add_parser("export", help="Recount the private candidates by family and task")
    for k in ("measured", "index", "out"):
        export.add_argument("--" + k, required=True, type=Path)
    args = p.parse_args()
    if args.command == "export":
        entries = inventory(args.measured, args.index)
        result = analyze(entries)
        with args.out.open("x", newline="") as s:
            w = csv.DictWriter(s, fieldnames=entries[0].keys(), lineterminator="\n")
            w.writeheader()
            w.writerows(entries)
    else:
        result = load()
    print(json.dumps(result, sort_keys=True, allow_nan=False, indent=2))
