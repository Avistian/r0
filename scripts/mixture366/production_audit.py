"""Reconcile five retained CPU profiles and the separate reconstruction diagnostic."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
from concentrated import load as inventory
from effective import write_csv
from joint_validation import partition
from paired_breadth import decisions, reconcile
from paired_report import csv_rows
from report import PROFILES, TASKS, cost, load, summary, support
from robust_report import save

DOCS = Path(__file__).resolve().parents[2] / "docs/verification/issue366"
PAIRED = DOCS / "search/strata/paired-results"
REVISED = "revised-split"
STAGES = ("scored", "accepted", "delivered")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def groups(rows, *keys):
    parts = defaultdict(list)
    for r in rows:
        parts[tuple(r[k] for k in keys)].append(r)
    for key in sorted(parts):
        yield dict(zip(keys, key, strict=True)), parts[key]


def stages(rows):
    return {
        stage: [r for r in rows if ("scores" in r if stage == "scored" else r[stage])]
        for stage in STAGES
    }


def verify_probabilities(root, name, rows):
    for r in rows:
        if "scores" not in r or r["task"] != TASKS[0]:
            continue
        raw = applied = None
        if r["family"] != "official/graph-scm":
            with np.load(root / name / f"{r['address']:05d}.npz", allow_pickle=False) as data:
                p = np.asarray(data["probs"], dtype=np.float64)
            if p.size:
                if p.shape[0] != 1024 or np.any(p < 0) or not np.allclose(p.sum(axis=1), 1):
                    raise ValueError("invalid probability array")
                raw = mean(max(line) for line in p.tolist())
                applied = raw if name == "control" else 1.0
        for expected, key in ((raw, "raw_ceiling"), (applied, "ceiling")):
            if (
                (r[key] is None) != (expected is None)
                or expected is not None
                and abs(expected - r[key]) > 1e-12
            ):
                raise ValueError("unmatched conditional ceiling")


def originals(root):
    published = read(DOCS / "summary.json")
    result = {}
    for name in (*PROFILES, "i2"):
        rows = load(root, name)
        evidence = published["i2"] if name == "i2" else published["profiles"][name]
        if summary(rows) != evidence["counts"] or any(
            (r["rows"], r["context"]) != (1024, 614) for r in rows
        ):
            raise ValueError(f"{name} profile changed")
        verify_probabilities(root, name, rows)
        result[name] = rows
    cells = [
        dict(profile=name, **key, **summary(part))
        for name in PROFILES
        for key, part in groups(result[name], "family", "task", "width")
    ]
    if len(cells) != 536 or [
        {k: str(v) if v is not None else "" for k, v in x.items()} for x in cells
    ] != csv_rows(root / "report/cells.csv"):
        raise ValueError("original production cells changed")
    return result


def reviewed_block(o, j, book, worker):
    folder = o / f"paired{j}"
    path = folder / "primary-delivery.csv"
    if not (folder / "done").exists() or digest(path) != book["delivery"]:
        raise ValueError("unmatched public ledger")
    rows = decisions([r.copy() for part in inventory(o, j) for r in part], csv_rows(path))
    expected = read(folder / "stats.json")["primary"]["counts"]
    reconcile(rows, expected, csv_rows(folder / "primary-family.csv"))
    # concentrated.load reproduces a single binary response from its retained
    # source. Discard its new elapsed value and recover the original rounded cost.
    if j == 48:
        (target,) = [r for r in rows if r["address"] == 605816]
        if target["requested_classes"] != 2 or target["delivered"] or not target["accepted"]:
            raise ValueError("unmatched wide response")
        target["postprocess_s"] = (
            expected["worker_s"] - sum(cost(r) for r in rows if r is not target) - target["seconds"]
        )
        del target["audit_rss_kib"]
    for key in ("family", "width"):
        reference = {
            (str(r[key]), r["task"]): r
            for r in csv_rows(
                folder / ("primary-family.csv" if key == "family" else "primary-shape.csv")
            )
        }
        for dimensions, part in groups(rows, key, "task"):
            recorded = reference.pop((str(dimensions[key]), dimensions["task"]))
            measured = summary(part)
            for k in (
                "attempts",
                "accepted",
                "delivered",
                "weak",
                "weak_accepted",
                "gbdt",
                "after",
                "worker_s",
                "accepted_s",
            ):
                if abs(float(recorded[k] or 0) - (measured[k] or 0)) > (
                    0.00011 if k.endswith("_s") else 0
                ):
                    raise ValueError(f"{j} {dimensions} {k} changed")
        if reference:
            raise ValueError("unmatched groups")
    totals = summary(rows)
    for key, value in totals.items():
        if j == 48 and key == "accepted_s":
            if abs(value - expected[key]) > 0.00011:
                raise ValueError("inconsistent time residual")
        elif value != expected[key]:
            raise ValueError((j, key, value, expected[key]))
    if (
        totals["worker_s"] != float(worker["worker_s"])
        or totals["accepted"] != int(book["accepted"])
        or totals["delivered"] != int(book["delivered"])
        or any(cost(r) < r["seconds"] for r in rows)
    ):
        raise ValueError("unmatched paired costs")
    return rows


def stage_support(o, j, rows):
    # Hold the paired anchor and sample sizes fixed across stages.
    pool = {k: sorted(v, key=lambda r: r["address"]) for k, v in stages(rows).items()}
    output = []
    for seed in partition(j)[1]:
        d = o / f"bank{j}/{seed}"
        receipt = read(d / "receipt.json")["files"]

        def accepted(name, d=d, receipt=receipt):
            path = d / f"{name}.jsonl"
            if digest(path) != receipt[path.name]:
                raise ValueError("changed reference")
            return [r for r in map(json.loads, path.read_bytes().splitlines()) if r["accepted"]]

        anchor, native = accepted("anchor"), accepted("baseline")
        expected = read(o / f"paired{j}/{seed}.json")
        for t in TASKS:
            n = min(
                sum(r["task"] == t for r in part) for part in (anchor, native, pool["delivered"])
            )
            if expected["primary"]["after"][t]["n"] != n:
                raise ValueError("unmatched sample size")
        panel = dict(native=native, **pool)
        reps = [support(panel, anchor, {}, False, seed=seed_id) for seed_id in range(366, 386)]
        for t in TASKS:
            for stage in STAGES:
                entry = reps[0][stage][t]
                q10 = float(np.quantile([r[stage][t]["coverage"] for r in reps], 0.1))
                if stage == "delivered" and (
                    entry != expected["primary"]["after"][t]
                    or q10 != expected["primary"]["sensitivity"][t]["q10"]
                ):
                    raise ValueError("unmatched synthetic coverage")
                output.append(
                    dict(block=j, seed=seed, task=t, stage=stage, **entry, q10=round(q10, 7))
                )
    return output


def revised(o):
    receipts = csv_rows(PAIRED / "public/paired.csv")
    costs = [r for r in csv_rows(PAIRED / "history/costs.csv") if r["policy"] == "primary"]
    rows = []
    support_rows = []
    for j, book, worker in zip(range(48, 64), receipts, costs, strict=True):
        if j != int(book["block"]) or j != int(worker["block"]):
            raise ValueError("unmatched inventory")
        records = reviewed_block(o, j, book, worker)
        rows.extend(records)
        support_rows.extend(stage_support(o, j, records))
        print(j, "reconciled", flush=True)
    reconcile(
        rows,
        dict(attempts=19200, accepted=19126, delivered=16128),
        csv_rows(PAIRED / "primary-families.csv"),
    )
    return rows, support_rows, costs


def average(values):
    data = list(values)
    return round(mean(data), 6) if data else "NA"


def ceiling(name, family, rows):
    clf = [r for r in rows if r["task"] == TASKS[0]]
    out = dict(profile=name, family=family, attempts=len(clf))
    for stage, part in stages(clf).items():
        available = [r for r in part if r["ceiling"] is not None]
        out.update(
            {
                stage: len(part),
                stage + "_known": len(available),
                stage + "_raw": average(r["raw_ceiling"] for r in available),
                stage + "_applied": average(r["ceiling"] for r in available),
            }
        )
    if not clf:
        law = "regression only"
    elif out["scored_known"] == 0:
        law = "no probabilities"
    elif out["scored_known"] != out["scored"]:
        raise ValueError("partial probability coverage within a family")
    else:
        law = "sampled" if name == "control" else "argmax"
    return dict(out, law=law)


def cell(rows, profile):
    cuts = stages(rows)
    totals = dict(attempts=len(rows), **{k: len(v) for k, v in cuts.items()})
    result = dict(
        totals,
        failed=len(rows) - totals["scored"],
        rejected=totals["scored"] - totals["accepted"],
        unused=totals["accepted"] - totals["delivered"],
    )
    for k in ("attempts", "accepted", "delivered"):
        result[k + "_share"] = round(totals[k] / profile[k], 7)
    for k, part in cuts.items():
        clf = [r for r in part if r["task"] == TASKS[0]]
        reg = [r for r in part if r["task"] == TASKS[1]]
        result[k + "_gbdt"] = average(r["scores"]["gbdt"] for r in part)
        result[k + "_weak"] = sum(r["scores"]["gbdt"] < 0.02 for r in clf)
        result[k + "_hard"] = sum(r["scores"]["gbdt"] < 0.15 for r in reg)
        result[k + "_learnable"] = sum(0.02 <= r["scores"]["gbdt"] <= 0.98 for r in part)
    result.update(
        worker_s=round(sum(map(cost, rows)), 4),
        failed_s=round(sum(cost(r) for r in rows if "scores" not in r), 4),
        rejected_s=round(sum(cost(r) for r in rows if "scores" in r and not r["accepted"]), 4),
        delivered_s=round(sum(cost(r) for r in rows if r["delivered"]), 4),
        unused_s=round(sum(cost(r) for r in rows if r["accepted"] and not r["delivered"]), 4),
    )
    return result


def feature_rows(name, rows):
    for stage, part in stages(rows).items():
        yield dict(
            profile=name,
            stage=stage,
            n=len(part),
            narrow=sum(r["features"]["width"] < 5 for r in part),
            wide=sum(r["features"]["width"] > 64 for r in part),
            missing_tables=sum(r["features"]["missing"] > 0 for r in part),
            **{
                k: average(r["features"][k] for r in part)
                for k in ("rank", "categorical", "missing", "corr", "skew", "tail")
            },
        )


def i2_classifier(folder):
    expected = read(DOCS / "search/weighted/short/i2.json")
    path = folder / "classification.jsonl"
    if digest(path) != expected["ledger"]:
        raise ValueError("unmatched reconstructed classification witness")
    rows = list(map(json.loads, path.read_bytes().splitlines()))
    if (
        summary(rows) != expected["counts"]
        or [r["address"] for r in rows] != list(range(1, 73, 3))
        or any(
            r["task"] != TASKS[0]
            or r["profile"] != "i2"
            or r["delivered"] != r["accepted"]
            or (r["rows"], r["context"]) != (1024, 614)
            for r in rows
        )
    ):
        raise ValueError("unexpected reconstructed classification profile")
    verify_probabilities(folder, "i2", rows)
    return rows


def report(root, o, witness, out):
    data = originals(root)
    data["i2-reg"] = data.pop("i2")
    data["i2-clf"] = i2_classifier(witness)
    data[REVISED], coverage, costs = revised(o)
    totals = []
    families = []
    ceilings = []
    features = []
    cells = []
    shapes = []
    family_features = []
    for name, rows in data.items():
        s = summary(rows)
        if len({r["identity"] for r in rows if "scores" in r}) != s["scored"]:
            raise ValueError("duplicate task")
        counts = cell(rows, s)
        route = sum(float(r["separate_route_s"]) for r in costs) if name == REVISED else 0
        totals.append(
            dict(
                profile=name,
                **counts,
                failure_rate=round(s["failures"] / s["attempts"], 6),
                clf_pass_rate=round(s["clf_pass"] / s["clf"], 6) if s["clf"] else "NA",
                weak_rate=round(s["weak"] / s["clf"], 6) if s["clf"] else "NA",
                clf_attempts=sum(r["task"] == TASKS[0] for r in rows),
                clf_scored=s["clf"],
                clf_pass=s["clf_pass"],
                clf_delivered=sum(r["delivered"] and r["task"] == TASKS[0] for r in rows),
                median_s=s["median_s"],
                peak_kib=s["peak_kib"],
                route_s=round(route, 4),
                deliveries_per_worker_s=round(s["delivered"] / (s["worker_s"] + route), 6),
            )
        )
        for key, part in groups(rows, "family"):
            families.append(dict(profile=name, **key, **cell(part, s)))
            ceilings.append(ceiling(name, key["family"], part))
            for stage, group in stages(part).items():
                family_features.append(
                    dict(
                        profile=name,
                        **key,
                        stage=stage,
                        n=len(group),
                        **{
                            k: average(r["features"][k] for r in group)
                            for k in ("rank", "categorical", "missing", "corr", "skew", "tail")
                        },
                    )
                )
        features.extend(feature_rows(name, rows))
        for key, part in groups(rows, "family", "task", "width"):
            widths = {}
            for stage, selected in stages(part).items():
                widths[stage + "_active_mean"] = average(r["features"]["width"] for r in selected)
            cells.append(dict(profile=name, **key, **cell(part, s), **widths))
        for key, part in groups(rows, "task", "width"):
            shapes.append(dict(profile=name, **key, **cell(part, s)))
    out.mkdir()
    for title, records in (
        ("totals", totals),
        ("families", families),
        ("ceilings", ceilings),
        ("shapes", shapes),
        ("features", features),
        ("support", coverage),
        ("family-features", family_features),
    ):
        write_csv(out / f"{title}.csv", records)
    for name in data:
        subset = [r for r in cells if r["profile"] == name]
        for task in TASKS:
            rows = [r for r in subset if r["task"] == task]
            for i in range(0, len(rows), 80):
                suffix = f"-{1 + i // 80}" if len(rows) > 80 else ""
                tag = "i2" if name in ("i2-reg", "i2-clf") else name
                write_csv(out / f"{tag}-{task}{suffix}.csv", rows[i : i + 80])
    files = {f"{k}.jsonl": digest(root / f"{k}.jsonl") for k in (*PROFILES, "i2")}
    files["classification.jsonl"] = digest(witness / "classification.jsonl")
    for j in range(48, 64):
        for suffix in ("stats.json", "primary-delivery.csv"):
            path = f"paired{j}/{suffix}"
            files[path] = digest(o / path)
        for tag in ("balanced", "shape", "classes", "wide"):
            path = f"{tag}{j}/probe.jsonl"
            files[path] = digest(o / path)
        for seed in partition(j)[1]:
            for path in (f"bank{j}/{seed}/receipt.json", f"paired{j}/{seed}.json"):
                files[path] = digest(o / path)
    save(out / "sources.json", files)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("original", "overnight", "witness", "out"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    report(args.original, args.overnight, args.witness, args.out)
