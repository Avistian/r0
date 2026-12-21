"""Operator-only replay of the fast safety rule. No score enters the training packet."""

import argparse
import csv
import json
from pathlib import Path

from graph_supply import review_rules as rules

from . import continuation as follow

PARENT = Path(__file__).resolve().parents[2] / "docs" / "verification" / "issue35" / "medium"
HISTORY = "ade76d821079a0dff742ce68b802b7b31d0acb5855383241a87043a8d2283cd0"
STEPS = (0, 5000, follow.PARENT_STEPS)
END = follow.PARENT_STEPS + follow.STEPS


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False, separators=(",", ":"))
        stream.write("\n")


def measure(folder, tables, out, *, arm, seed, step):
    """Measure a saved state, independently of the training run and the ranking split."""
    import torch
    from graph_supply import dev_panel

    from r0.modules import model

    from . import evaluate, train

    if (arm, seed) not in follow.PARENTS or step not in (*STEPS, END):
        raise ValueError("unapproved fast review checkpoint")
    torch.set_num_threads(1)
    extend = step == END
    recipe = train.Recipe(
        arm, seed, "medium", follow.STEPS if extend else follow.PARENT_STEPS, "muon", extend=extend
    )
    at = follow.STEPS if extend else step
    net = evaluate.load(recipe, folder, at)
    state = model.weight_fingerprint(net)
    result = dev_panel.evaluate(tables, {True: net.classification, False: net.regression}, "fast")
    if model.weight_fingerprint(net) != state:
        raise ValueError("development check changed the snapshot")
    result.update(step=step, arm=arm, seed=seed, fingerprint=state)
    out.mkdir(exist_ok=True, parents=True)
    write(out / f"{arm}-{seed}-{step}.json", result)
    print(
        f"stage=fast {arm} {seed} {step} loss={result['loss']:.6f} seconds={result['seconds']:.3f}"
    )


def identities(folder, step):
    at = follow.STEPS if step == END else step
    with (folder / "identities.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if int(r["step"]) == at]
    weights = {(r["arm"], int(r["seed"])): r["fingerprint"] for r in rows}
    if len(rows) != len(follow.PARENTS) or weights.keys() != follow.PARENTS.keys():
        raise ValueError("incomplete fast review weight grid")
    if step == follow.PARENT_STEPS and weights != {k: v[1] for k, v in follow.PARENTS.items()}:
        raise ValueError("different 10k parent weights")
    return weights


def validate(records, folder, step):
    weights = identities(folder, step)
    fields = {"arm", "seed", "step", "fingerprint", "splits_sha256", "fast"}
    if [(r["arm"], r["seed"]) for r in records] != list(follow.PARENTS):
        raise ValueError("incomplete or repeated fast review")
    for record in records:
        cell = record["arm"], record["seed"]
        if (
            set(record) != fields
            or record["step"] != step
            or record["fingerprint"] != weights[cell]
            or len(record["splits_sha256"]) != 64
            or not set(record["splits_sha256"]) <= set("0123456789abcdef")
        ):
            raise ValueError("unmatched fast review step or weights")
        rules.validate(record["fast"], "fast")


def collect(raw, folder, step):
    """Rebuild each aggregate from 18 local scores, publishing no individual predictions."""
    from graph_supply import dev_panel

    records = []
    for arm, seed in follow.PARENTS:
        data = read(raw / f"{arm}-{seed}-{step}.json")
        name = {k: data.pop(k) for k in ("arm", "seed", "step", "fingerprint")}
        splits = data.pop("rows")
        summary = dev_panel.summarize(splits, "fast")
        if data != dict(summary, seconds=data["seconds"]):
            raise ValueError("changed fast aggregate")
        records.append(dict(**name, splits_sha256=rules.digest(splits), fast=data))
    validate(records, folder, step)
    return records


def preflight(parent=PARENT, *, endpoint=None):
    """Fail closed for missing evidence or a safety stop. Never replace the ranked endpoint."""
    data = []
    for step in STEPS:
        rows = read(parent / f"fast-{step}.json")
        validate(rows, parent, step)
        data.append(rows)
    if rules.digest(data) != HISTORY:
        raise ValueError("changed historical fast evidence")
    if endpoint is not None:
        rows = read(endpoint / f"fast-{END}.json")
        validate(rows, endpoint, END)
        data.append(rows)
    decisions = []
    for history in zip(*data, strict=True):
        gate = rules.trajectory(history)
        if gate["stop"]:
            raise ValueError("two consecutive increases in development loss")
        decisions.append(dict(arm=history[0]["arm"], seed=history[0]["seed"], **gate))
    return decisions


def release(raw, folder, *, extend=False):
    steps = (END,) if extend else STEPS
    data = [collect(raw, folder, step) for step in steps]
    for step, rows in zip(steps, data, strict=True):
        write(folder / f"fast-{step}.json", rows)
    return rules.digest(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    measure_args = commands.add_parser("measure")
    for key in ("folder", "tables", "out"):
        measure_args.add_argument("--" + key, required=True, type=Path)
    measure_args.add_argument("--arm", required=True)
    measure_args.add_argument("--seed", required=True, type=int)
    measure_args.add_argument("--step", required=True, type=int, choices=(*STEPS, END))
    prepare = commands.add_parser("release")
    prepare.add_argument("--raw", type=Path, required=True)
    prepare.add_argument("--folder", type=Path, required=True)
    prepare.add_argument("--extend", action="store_true")
    check = commands.add_parser("verify")
    check.add_argument("--endpoint", type=Path)
    args = vars(parser.parse_args())
    command = args.pop("command")
    if command == "measure":
        measure(**args)
    elif command == "release":
        print(release(**args))
    else:
        print(json.dumps(preflight(**args), indent=2))


if __name__ == "__main__":
    main()
