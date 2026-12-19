"""Build the course's source and task codes from local, fingerprinted training schedules."""

import argparse
import hashlib
import json
from pathlib import Path

import course_coefficients as coefficients
import course_stream as stream

DOC = Path(__file__).parent
ORIGINS = {
    "native": "N",
    "history": "H",
    "nine-wide": "T",
    "equal-weight": "E",
    "fresh": "G",
    "supplement": "G",
    "rare": "G",
}
TASKS = {"binary": "B", "multiclass": "M", "regression": "R"}


def read(path):
    return json.loads(path.read_bytes())


def checked(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"source digest mismatch in {path.name}")
    return raw


def sources(root, name):
    if name == "10000":
        raw = checked(
            root / "window-inventory.jsonl", read(DOC / "supply.json")["inventory_sha256"]
        )
        return {
            (r["arm"], r["source"]): r["task"]
            for r in map(json.loads, raw.splitlines())
            if r["screen"] is None
        }
    if name == "typed":
        return {}
    publication = read(DOC / "matched-publication.json")
    pins = publication["populations"][name]
    rows = json.loads(checked(root / "selected" / name / "index.json", pins["index_sha256"]))
    mapping = {r["source_sha256"]: r for r in rows}
    if len(mapping) != len(rows) or len(mapping) != 10000:
        raise ValueError("expected 10,000 distinct problems")
    return mapping


def identify(table, name, inventory):
    kind = table["task_type"]
    if name == "10000":
        origin = table["arm"]
        task = inventory[origin, table["source_sha256"]]
        if task != kind and (kind, task) != ("multiclass", "binary"):
            raise ValueError("unexpected effective task")
        return ORIGINS[origin] + TASKS[task]
    if name == "typed":
        return "G" + TASKS[kind]
    item = inventory[table["source_sha256"]]
    if any(item[k] != table[k] for k in ("slot", "identity", "sha256", "task_type")):
        raise ValueError("different source in the publication")
    return ORIGINS[item["origin"]] + TASKS[kind]


def encode(root, run):
    name, letter = run.split("-")
    label = "paper-v2-" + run
    win = read(DOC / f"{label}-windows.json")
    if win["seed"] != {"a": 36701, "b": 36702}[letter] or win["physical"] != 10000:
        raise ValueError("incorrect training population")
    folder = root.parent / label
    paths = sorted(folder.rglob("schedule.json"), key=lambda f: len(f.parts))
    plan = read(paths[0])
    record = stream.extract(plan, win["schedule_sha256"])
    if name == "10000":
        if plan["publications"] != read(DOC / "supply.json")["published"]:
            raise ValueError("different control sources")
    elif plan["publications"]["typed"] != win["index_sha256"]:
        raise ValueError("different corrected training index")
    elif name != "typed":
        published = read(DOC / "matched-publication.json")["populations"][name]
        if win["index_sha256"] != published["index_sha256"]:
            raise ValueError("different matched population")
    index = sources(root, name)
    codes = [identify(t, name, index) for t in record["tables"]]
    visits = [codes[i] for order in record["order"] for i in order]
    lines = ["".join(visits[i : i + 4]) for i in range(0, len(visits), 4)]
    audit = coefficients.audit(lines)
    if audit["updates"] != win["steps_with_task"]:
        raise ValueError("different participation in the objective")
    for task, key in TASKS.items():
        total = sum(v for code, v in audit["views"].items() if code[1] == key)
        if total != win["coverage"][task]:
            raise ValueError("different task exposure")
    return lines


def build(root):
    schedules = [encode(root, run) for run in coefficients.RUNS]
    rows = [",".join(["step", *coefficients.RUNS])]
    for step, codes in enumerate(zip(*schedules, strict=True), 1):
        rows.append(",".join([str(step), *codes]))
    data = ("\n".join(rows) + "\n").encode("ascii")
    coefficients.analyze(data, hashlib.sha256(data).hexdigest())
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = build(args.root)
    with args.out.open("xb") as f:
        f.write(data)
    print(hashlib.sha256(data).hexdigest())
