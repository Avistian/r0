"""Decide on the fourth synthetic panel before running external checks."""

import argparse
import json
import multiprocessing as mp
import warnings
from pathlib import Path

import torch
from confirm import digest
from extra_real import compare, contexts
from open_profiles import metadata, review
from report import TASKS, breadth, groups
from response import FAMILIES
from robust_replay import replay
from robust_report import robust_row, save
from robust_search import LAWS, rank
from robust_tasks import TEST, test_panel


def choose(records, old):
    def score(key):
        entry = records[key]
        return rank([robust_row(entry)])[0], entry["after"][TASKS[0]]["coverage"]

    return "split" if all(x > y for x, y in zip(score("split"), score(old), strict=True)) else old


def decide(root):
    folder = root / "review"
    tasks = json.loads((root / "tasks.json").read_bytes())
    proof = json.loads((folder / "tasks-test.json").read_bytes())
    if proof["selection"] != digest(root / "tasks.json") or any(
        digest(root / "next" / str(TEST) / p) != sha for p, sha in proof["hashes"].items()
    ):
        raise ValueError("unverified fourth panel")
    name = choose(proof["results"], tasks["previous"])
    plans = {
        task: tasks["picks"][key]["recipe"] if name == "split" else name
        for key, task in zip(("clf", "reg"), TASKS, strict=True)
    }
    laws = {
        task: dict(zip(FAMILIES, [LAWS[int(i)] for i in recipe.split("/")[1]], strict=True))
        for task, recipe in plans.items()
    }
    _, panel = test_panel(root)
    rows = panel[name]
    torch.set_num_threads(1)
    with mp.get_context("fork").Pool(7) as workers:
        jobs = ((root / "next", TEST, laws[r["task"]], r) for r in rows)
        ids = [i for i in workers.imap(replay, jobs, chunksize=8) if i is not None]
        if len(set(ids)) != len(ids) or len(ids) != proof["results"][name]["counts"]["scored"]:
            raise ValueError("replay mismatch")
    groups({name: rows}, folder / "families-36740.csv", ["family", "task"])
    groups({name: rows}, folder / "shapes-36740.csv", ["task", "width"])
    save(
        folder / "decision.json",
        dict(
            status="HOLD",
            fallback=name,
            recipes=plans,
            laws=laws,
            proof=digest(folder / "tasks-test.json"),
            selection=digest(root / "tasks.json"),
            prior=digest(folder / "best.json"),
            distinct_replayed=len(ids),
            breadth=breadth([r for r in rows if r["accepted"]]),
        ),
    )


def external(root, cache, openml, *paths):
    folder = root / "review"
    decision = json.loads((folder / "decision.json").read_bytes())
    if decision["proof"] != digest(folder / "tasks-test.json"):
        raise ValueError("changed proof")
    anchor, panel = test_panel(root)
    tables = {task: {} for task in TASKS}
    for task, name, draws in contexts(cache, openml):
        tables[task][name] = draws
    if [len(tables[t]) for t in TASKS] != [14, 3]:
        raise ValueError("incomplete audit")
    results = {}
    for name, rows in panel.items():
        if name == "native":
            continue
        results[name] = {}
        for task in TASKS:
            result = compare(
                dict(best=rows, baseline=panel["native"], anchor=anchor), task, tables[task]
            )
            if name != decision["fallback"]:
                result.pop("by_table")
            results[name][task] = result
    save(folder / "real-36740.json", results)
    save(
        folder / "open-split.json",
        dict(sha256={p.name: digest(p) for p in paths}, panels=review(metadata(paths), panel)),
    )


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--external", type=Path, nargs=5)
    args = parser.parse_args()
    if args.external:
        external(args.root, *args.external)
    else:
        decide(args.root)
