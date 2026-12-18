"""Freeze one challenger from the synthetic grid and the three fixed comparison draws."""

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import graph_pool
import matched_coverage as coverage
import matched_design as design
import matched_supply as supply
import walkthrough_reference as reference
from mixture367 import blend_schedule as blend
from mixture367 import typed_schedule
from official_reference import no_network

NAMES = (*design.MATCHED, "search")


def compact(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(data):
    return reference.sha(compact(data))


def write_new(path, data):
    with path.open("xb") as f:
        f.write(compact(data))


def shared(triple):
    first = triple[0]
    for a, b in combinations(triple, 2):
        same = a["origin"] == b["origin"]
        if (
            a["role"] != first["role"]
            or a["slot"] != b["slot"]
            or (a["source_sha256"] == b["source_sha256"]) != same
            or (a["sha256"] == b["sha256"]) != same
            or (first["role"] == "common" and not same)
        ):
            raise ValueError("unexpected physical pairing")


def verify_fixed(draws):
    indexes = [draws[name][0] for name in design.MATCHED]
    for triple in zip(*indexes, strict=True):
        shared(triple)
    for (a, b), delta in zip(combinations(indexes, 2), (1000, 2500, 2500), strict=True):
        lhs = {r["source_sha256"] for r in a}
        rhs = {r["source_sha256"] for r in b}
        if len(lhs - rhs) != delta:
            raise ValueError("unexpected physical substitutions")


def replaced(keys, controls):
    if any(len(other) != len(keys) for other in controls.values()):
        raise ValueError("unequal training populations")
    return {k: len(keys - others) for k, others in controls.items()}


def programs():
    files = [Path(m.__file__) for m in (coverage, design, supply, blend, typed_schedule)]
    return {p.name: reference.sha(p.read_bytes()) for p in (Path(__file__), *files)}


def grid(groups, panels, controls, folder):
    options = {}
    meta = {}
    for key, policy in design.policies():
        index, items = design.searched(groups, **policy)
        options[key] = items
        keys = {item.key for item in items}
        meta[key] = dict(
            policy=policy,
            profile=coverage.profile(items),
            replacements=replaced(keys, controls),
            index_sha256=digest(index),
        )
        print(f"candidate={len(options)}/72 id={key}", flush=True)
    if len(options) != 72 or len({r["index_sha256"] for r in meta.values()}) != 72:
        raise ValueError("incomplete or duplicate grid")
    scores = coverage.expected(options, panels)
    report = {}
    file = folder / "grid.jsonl"
    with file.open("xb") as f:
        for key, row in meta.items():
            value = coverage.compare(row["profile"], scores[key], row["replacements"])
            report[key] = dict(
                key=key, policy=row["policy"], index_sha256=row["index_sha256"], **value
            )
            f.write(compact(report[key]) + b"\n")
    best = coverage.choose(report)
    index, items = design.searched(groups, **report[best]["policy"])
    if digest(index) != meta[best]["index_sha256"]:
        raise ValueError("could not reproduce the selected draw")
    info = dict(
        evaluated=len(report),
        eligible=sum(not r["violations"] for r in report.values()),
        grid_sha256=reference.sha(file.read_bytes()),
        selected=report[best],
    )
    return info, (index, items)


def records(items):
    return [
        dict(
            arm=r.arm,
            original=r.original,
            corruption=r.corruption,
            kept=r.kept,
            obs=r.obs,
            primary=r.quality,
        )
        for r in items
    ]


def order(rows, index, version, seed, reserved):
    draw = typed_schedule.training(rows, index, seed, exclude=reserved, version=version)
    return digest([(r["slot"], r["task_type"], r.get("class_order"), r["window"]) for r in draw])


def freeze(root, pool, bank, out):
    out.mkdir(exist_ok=False)
    _, compare = reference.load_pairs(bank)
    panels, exclude = coverage.discovery(bank, compare)
    graph = root / "typed-10000"
    receipt, original = graph_pool.published(graph)
    held = typed_schedule.monitors(json.loads((graph / "monitors.json").read_bytes()))
    reserved = {r[k] for rows in held.values() for r in rows for k in typed_schedule.KEYS}
    proof, supply_rows = supply.collect(root, pool, exclude | reserved)
    groups = design.split_sources(supply_rows)
    selected = design.fixed(groups)
    verify_fixed(selected)
    controls = {k: {r.key for r in items} for k, (_, items) in selected.items()}
    controls["typed"] = {r["source_sha256"] for r in original}
    choice, selected["search"] = grid(groups, panels, controls, out)
    seeds = (36701, 36702)
    target = {
        str(s): order(original, receipt["index_sha256"], typed_schedule.VERSION, s, reserved)
        for s in seeds
    }
    results = {}
    for k, (index, items) in selected.items():
        version = blend.VERSIONS[k]
        pin = digest(index)
        actual = {str(s): order(index, pin, version, s, reserved) for s in seeds}
        if actual != target:
            raise ValueError("changed task, class, output or window order")
        inputs = records(items)
        write_new(out / f"{k}-index.json", index)
        write_new(out / f"{k}-observations.json", inputs)
        results[k] = dict(
            index_sha256=pin,
            observations_sha256=digest(inputs),
            version=version,
            profile=coverage.profile(items),
        )
    decision = dict(
        diagnostic_only=True,
        programs=programs(),
        discovery=coverage.BANK,
        comparison=reference.BANK,
        original_index=receipt["index_sha256"],
        validation_sha256=typed_schedule.MONITORS,
        task_order_sha256=target,
        inputs=proof,
        search=choice,
        populations=results,
    )
    write_new(out / "sealed.json", decision)
    print("sealed", digest(decision), choice["selected"]["key"], flush=True)
    return decision


def read_seal(folder, key):
    raw = (folder / "sealed.json").read_bytes()
    if reference.sha(raw) != key:
        raise ValueError("unexpected frozen study")
    decision = json.loads(raw)
    if (
        decision["programs"] != programs()
        or decision["discovery"] != coverage.BANK
        or decision["comparison"] != reference.BANK
        or set(decision["populations"]) != set(NAMES)
        or decision["validation_sha256"] != typed_schedule.MONITORS
    ):
        raise ValueError("incompatible frozen study")
    lines = (folder / "grid.jsonl").read_bytes()
    if reference.sha(lines) != decision["search"]["grid_sha256"]:
        raise ValueError("changed synthetic search")
    grid = {r["key"]: r for r in map(json.loads, lines.splitlines())}
    chosen = grid[coverage.choose(grid)]
    if (
        len(grid) != 72
        or decision["search"]["selected"] != chosen
        or chosen["index_sha256"] != decision["populations"]["search"]["index_sha256"]
    ):
        raise ValueError("inconsistent challenger")
    return decision


def read_draw(folder, decision, name):
    metadata = decision["populations"][name]
    index = (folder / f"{name}-index.json").read_bytes()
    observations = (folder / f"{name}-observations.json").read_bytes()
    if (
        reference.sha(index) != metadata["index_sha256"]
        or reference.sha(observations) != metadata["observations_sha256"]
        or metadata["version"] != blend.VERSIONS[name]
    ):
        raise ValueError("changed selected inputs")
    rows = json.loads(index)
    inputs = json.loads(observations)
    blend.check(rows, metadata["version"], set())
    for item, row in zip(inputs, rows, strict=True):
        arm = "supplement" if item["arm"] == "wide" else item["arm"]
        if (
            row["origin"] != arm
            or any(item["obs"][k] != row[k] for k in typed_schedule.KEYS)
            or row["active"] != item["obs"]["features"]["width"]
            or row["classes"] != item["obs"]["classes"]
            or row["task_type"] != item["obs"]["effective"]
        ):
            raise ValueError("different selected observation")
    return rows, inputs


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--bank", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    sys.addaudithook(no_network)
    freeze(args.root, args.pool, args.bank, args.out)
