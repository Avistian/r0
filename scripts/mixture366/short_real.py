"""Audit the same local real tables after freezing each context panel."""

import argparse
import json
from pathlib import Path

from confirm import digest
from extra_real import compare, contexts
from report import TASKS
from short_panel import load_panel


def audit(root, folder, cache, openml):
    receipt = json.loads((root / "panel.json").read_bytes())
    context = receipt["context"]
    if receipt["recipe"] != digest(folder / "best.json") or any(
        digest(root / p) != sha for p, sha in receipt["ledgers"].items()
    ):
        raise ValueError("changed synthetic evidence")
    panel, anchor = load_panel(root, folder, context, receipt["seed"], receipt["offset"])
    tables = {task: {} for task in TASKS}
    for task, name, draws in contexts(cache, openml, context):
        tables[task][name] = draws
    if [len(tables[k]) for k in TASKS] != [14, 3]:
        raise ValueError("incomplete real table panel")
    results = {}
    for name in ("incumbent", "plus6", "balanced6"):
        profiles = dict(best=panel[name], baseline=panel["native"], anchor=anchor)
        results[name] = {}
        for task in TASKS:
            result = compare(profiles, task, tables[task])
            result.pop("by_table")
            results[name][task] = result
    return dict(context=context, panel_sha256=digest(root / "panel.json"), profiles=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "folder", "cache", "openml"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.root, args.folder, args.cache, args.openml), indent=1))
