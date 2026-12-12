"""Confirm the synthetic shortlist before reporting any real-data diagnostics."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from behavior import compare
from confirm import digest
from extra_real import compare as compare_real
from extra_real import contexts
from open_profiles import metadata, review
from report import TASKS, breadth, gates, groups, summary, support
from robust_control import PANELS, SOURCE
from robust_search import CENSUS, DEFAULT, FRESH, REPEATS, SCREENS, compose, load, rank

OLD = "balanced6/" + DEFAULT


def save(path, data):
    with path.open("x") as f:
        print(json.dumps(data, indent=1, allow_nan=False), file=f)


def shortlist(root):
    frozen = json.loads((root / "frozen.json").read_bytes())
    if (
        frozen["confirmation"] != FRESH
        or frozen["seeds"] != list(SCREENS)
        or frozen["base"] != digest(SOURCE / "incumbent.json")
        or frozen["discovery"] != digest(root / "discovery.csv")
        or any(digest(root / p) != sha for p, sha in frozen["hashes"].items())
    ):
        raise ValueError("frozen input mismatch")
    with (root / "discovery.csv").open() as f:
        names = list(dict.fromkeys(r["recipe"] for r in csv.DictReader(f)))
    expected = {k: next(n for n in names if n.startswith(k + "/")) for k in CENSUS}
    if frozen["leader"] != names[0] or expected != frozen["picks"] or len(names) != 2916:
        raise ValueError("shortlist changed")
    controls = [key + "/" + DEFAULT for key in CENSUS] + ["none/0111110", "none/2222222"]
    return names[0], list(dict.fromkeys([*controls, *expected.values()]))


def finalists(root, seed, names, panels=PANELS):
    anchor, native, variants = load(root, seed, panels)
    panel = {"native": native, **{name: compose(variants, name) for name in names}}
    for rows in panel.values():
        if len(rows) != 1200 or len({r["address"] for r in rows}) != 1200:
            raise ValueError("missing or repeated address")
    return anchor, panel


def metrics(panel, anchor):
    before = support(panel, anchor, {}, False)
    repeats = [support(panel, anchor, {}, True, seed=366 + i) for i in range(REPEATS)]
    after = repeats[0]
    probes = {task: compare({**panel, "narrow/anchor": anchor}, task) for task in TASKS}
    result = {}
    for name, rows in panel.items():
        counts = summary(rows)
        if name != "native" and min(counts["scored"], counts["delivered"]) < 1000:
            raise ValueError("insufficient panel")
        conf = {}
        for task in TASKS:
            values = [rep[name][task]["coverage"] for rep in repeats]
            conf[task] = dict(
                q10=float(np.quantile(values, 0.1)),
                mean=float(np.mean(values)),
                behavior=probes[task][name]["behavior"],
                joint=probes[task][name]["joint"],
            )
        result[name] = dict(
            counts=counts,
            before=before[name],
            after=after[name],
            checks=gates(counts, after[name]),
            sensitivity=conf,
        )
    return result


def robust_row(entry):
    clf, reg = [entry["sensitivity"][task] for task in TASKS]
    s = entry["counts"]
    return dict(
        low_clf=clf["q10"],
        low_reg=reg["q10"],
        mean_clf=clf["mean"],
        et=s["clf_pass"] / s["clf"],
        weak=s["weak"] / s["clf"],
        seconds=s["worker_s"] / s["delivered"],
    )


def confirm(root, out):
    lead, names = shortlist(root)
    out.mkdir()
    stats = {}
    hashes = {}
    for seed in PANELS:
        anchor, panel = finalists(root, seed, names)
        stats[seed] = metrics(panel, anchor)
        save(out / f"{seed}.json", stats[seed])
        hashes.update(
            {
                str(f.relative_to(root)): digest(f)
                for f in sorted((root / str(seed)).glob("*.jsonl"))
            }
        )
    # The third panel is a veto, never an opportunity to re-select another recipe.
    margins = {name: rank([robust_row(stats[FRESH][name])])[0] for name in (lead, OLD)}
    best = lead if margins[lead] >= margins[OLD] else OLD
    for seed in PANELS:
        _, panel = finalists(root, seed, [best])
        groups({best: panel[best]}, out / f"families-{seed}.csv", ["family"])
        groups({best: panel[best]}, out / f"shapes-{seed}.csv", ["task", "width"])
    key, code = best.split("/")
    plan = json.loads((root / "frozen.json").read_bytes())
    assignments = dict(zip(plan["order"], [plan["laws"][int(v)] for v in code], strict=True))
    packet = dict(
        fallback=best,
        screen_leader=lead,
        prior=OLD,
        status="HOLD",
        confirmation_margins=margins,
        base=plan["base"],
        laws=assignments,
        substitutions=None
        if key == "none"
        else json.loads((SOURCE / f"{key}.json").read_bytes())["weights"],
        panels=PANELS,
        slot_seed=36641,
        hashes=hashes,
        freeze=digest(root / "frozen.json"),
        confirmation_breadth=breadth([r for r in panel[best] if r["accepted"]]),
    )
    save(out / "best.json", packet)


def external(root, out, cache, openml, paths):
    packet = json.loads((out / "best.json").read_bytes())
    if packet["freeze"] != digest(root / "frozen.json") or any(
        digest(root / p) != h for p, h in packet["hashes"].items()
    ):
        raise ValueError("changed panel")
    _, names = shortlist(root)
    tables = {task: {} for task in TASKS}
    for task, name, draws in contexts(cache, openml):
        tables[task][name] = draws
    if [len(tables[k]) for k in TASKS] != [14, 3]:
        raise ValueError("wrong number of tables")
    for seed in PANELS:
        anchor, panel = finalists(root, seed, names)
        real = {}
        for name in names:
            real[name] = {}
            for task in TASKS:
                comp = compare_real(
                    dict(best=panel[name], baseline=panel["native"], anchor=anchor),
                    task,
                    tables[task],
                )
                if name != packet["fallback"]:
                    comp.pop("by_table")
                real[name][task] = comp
        save(out / f"real-{seed}.json", real)
        if seed == FRESH:
            save(
                out / "open.json",
                dict(
                    sha256={p.name: digest(p) for p in paths}, panels=review(metadata(paths), panel)
                ),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--external", type=Path, nargs=5)
    args = parser.parse_args()
    if args.external:
        cache, openml, *paths = args.external
        external(args.root, args.out, cache, openml, paths)
    else:
        confirm(args.root, args.out)
