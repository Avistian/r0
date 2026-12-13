"""Summarize paired feature hits and support with the inventory as the sampling unit."""

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np
from allocation_decision import gates
from confirm import digest
from effective import write_csv
from interaction_report import summarize
from joint_validation import partition
from report import TASKS
from robust_report import save

PROFILES = {"primary": "primary", "control": "control", "native": "baseline"}


def read(path):
    return json.loads(path.read_bytes())


def describe(pairs):
    values = np.asarray(pairs, dtype=float)
    if values.ndim != 2 or values.shape[1] != 2 or not np.isfinite(values).all():
        raise ValueError("need paired references")
    delta = values.mean(axis=1)
    return dict(
        mean=float(delta.mean()),
        wins=int((delta > 0).sum()),
        ties=int((delta == 0).sum()),
        losses=int((delta < 0).sum()),
        worst=float(delta.min()),
    )


def report_blocks(development, *, focus, reduced=False):
    from shape_decision import first_reserved

    name = "reduced" if reduced else "concentrated" if focus else "history"
    return range(12) if development else range(first_reserved(name), 48)


def run(
    o, out, development, *, locked_development=False, balanced=False, focus=False, reduced=False
):
    focus = focus or reduced
    balanced = balanced or focus
    development = development or locked_development
    ids = report_blocks(development, focus=focus, reduced=reduced)
    policy = [48, 9, 12, 12, 0, 5] if development else None
    prefix = "history-pilot" if development else "history"
    if not development and not balanced:
        policy = read(o / "history-lock.json")["primary"]
    if locked_development and not balanced:
        policy = read(o / "history-lock.json")["primary"]
        prefix = "history-development"
    if balanced:
        if development and not locked_development:
            raise ValueError("balanced has no pilot")
        prefix = "balanced-development" if development else "balanced-confirm"
        policy = read(o / "balanced-lock.json")["primary"]
    if focus:
        prefix = "concentrated-development" if development else "concentrated"
    if reduced:
        prefix = "reduced-development" if development else "reduced"
        policy = read(o / "reduced-lock.json")["primary"]
    files = {}
    panels = []
    samples = {name: [] for name in PROFILES}
    features = {}
    deliveries = []
    for j in ids:
        folder = o / f"{prefix}{j}"
        if (
            not (folder / "done").exists()
            or read(folder / "choices.json")["policies"]["primary"] != policy
        ):
            raise ValueError("incomplete or different policy")
        stats = read(folder / "stats.json")
        if "primary" not in stats:
            raise ValueError("unavailable policy")
        interaction = read(folder / "interactions.json")
        original = read(o / f"bank{j}/interactions/samples.json")
        samples["primary"].extend(interaction["samples"])
        samples["control"].extend(original["control"])
        for path in [
            folder / "interactions.json",
            folder / "primary-delivery.csv",
            folder / "stats.json",
        ]:
            files[str(path.relative_to(o))] = digest(path)
        reports = []
        for seed in partition(j)[1]:
            samples["native"].extend(original[f"reference-{seed}"])
            real = read(folder / f"{seed}-real20.json")
            meta = read(folder / f"{seed}-refined.json")
            report = read(folder / f"{seed}.json")
            reports.append(report)
            if [len(real[t]) for t in TASKS] != [17, 3]:
                raise ValueError("incorrect local panel")
            row = dict(block=j, seed=seed)
            for name, key in PROFILES.items():
                for task in TASKS:
                    for table, record in real[task].items():
                        features.setdefault((task, table, name), []).append(record["hits"][key])
                    row[name + "_" + task] = sum(x["hits"][key] for x in real[task].values()) / 100
                for field, value in meta[name].items():
                    row[name + "_" + field] = value
            for t in TASKS:
                row[t + "_coverage"] = report["primary"]["after"][t]["coverage"]
                row[t + "_q10"] = report["primary"]["sensitivity"][t]["q10"]
            panels.append(row)
        s = stats["primary"]
        checks = gates(
            [s["counts"]],
            [r["primary"] for r in reports],
            budget=1200 if balanced else 2400,
            shifted=balanced,
        )
        if any(s[k] != v for k, v in checks.items()) or s["shares"] != [504, 96, 408]:
            raise ValueError("different coverage or shares")
        deliveries.append(
            dict(
                block=j,
                **{
                    k: s["counts"][k]
                    for k in ("attempts", "accepted", "delivered", "clf", "clf_pass", "weak")
                },
                **{
                    k: s[k]
                    for k in (
                        "wide",
                        "narrow",
                        "masked",
                        "pairs",
                        "hard",
                        "useful",
                        "native_median_s",
                        "pass",
                    )
                },
            )
        )
    feature_rows = []
    for task, table, profile in features:
        if profile != "primary":
            continue
        scores = {p: np.array(features[task, table, p]).reshape(len(ids), 2) for p in PROFILES}
        feature_rows.append(
            dict(
                task=task,
                table=table,
                **{p: float(v.mean()) for p, v in scores.items()},
                **describe(scores["primary"] - scores["native"]),
            )
        )
    gains = []
    for profile, rows in samples.items():
        for task, n in zip(TASKS, (128, 64), strict=True):
            group = [r for r in rows if r["task"] == task]
            if len(group) != n * len(ids) * (2 if profile == "native" else 1):
                raise ValueError("incomplete interaction audit")
            gains.append(dict(profile=profile, task=task, **summarize(group)))
    out.mkdir()
    for name, rows in [
        ("panels", panels),
        ("features", feature_rows),
        ("deliveries", deliveries),
        ("gains", gains),
    ]:
        write_csv(out / f"{name}.csv", rows)
    save(out / "sources.json", dict(policy=policy, files=files))
    print(
        len(panels),
        policy,
        {k: round(mean(r[k] for r in panels), 4) for k in panels[0] if k.startswith("primary_")},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--development", action="store_true")
    mode.add_argument("--locked-development", action="store_true")
    variant = p.add_mutually_exclusive_group()
    variant.add_argument("--balanced", action="store_true")
    variant.add_argument("--concentrated", action="store_true")
    variant.add_argument("--reduced", action="store_true")
    args = p.parse_args()
    run(
        args.root,
        args.out,
        args.development,
        locked_development=args.locked_development,
        balanced=args.balanced,
        focus=args.concentrated,
        reduced=args.reduced,
    )
