"""Recalculate the architecture lab from checked aggregate evidence."""

import csv
import hashlib
import io
import json
import math
from collections import Counter
from decimal import Decimal
from statistics import fmean

TASKS = {"binary": 29, "multiclass": 7, "regression": 12}
ARMS = ("tabicl", "axial", "latent-row", "induced-icl")
SEEDS = (36701, 36702)
PHASES = {"small": 5000, "medium": 10000}
COMMON = (
    "decision.json",
    "progress.json",
    "training.csv",
    "survey.json",
    "hardware.csv",
    "minority.csv",
    "confirmation.json",
    "cpu-confirmation.json",
    "spread.csv",
)
FILES = [
    "diagnostic/intervention.csv",
    "diagnostic/spread.csv",
    "diagnostic/losses.csv",
    "small/pilot.json",
    "medium/distinct.json",
    "medium/overlap.json",
    "medium/unseen-dev.json",
    "medium/duration.json",
    "medium/thresholds.csv",
    "medium/attempts.csv",
    "medium/posted.json",
    "medium/fast-0.json",
    "medium/fast-5000.json",
    "medium/fast-10000.json",
    "medium/identities.csv",
    "../graph-supply/review-fixture.json",
    "../graph-supply/screen-inventory.csv",
    "../graph-supply/long-screen-cpu-supply.csv",
]
for phase, horizon in PHASES.items():
    FILES.extend(f"{phase}/{name}" for name in (*COMMON, f"errors-{horizon}.csv"))
SEAL = "7e969989ef8cc9c0bf583c3184ddee8929ec660ad3c55c95c4f469cf05b8f3c9"


def inputs(folder, files):
    result = {}
    manifest = hashlib.sha256()
    for name in FILES:
        raw = (folder / name).read_bytes()
        digest = hashlib.sha256(raw)
        manifest.update(name.encode() + b"\x00" + digest.digest())
        label = name[3:] if name.startswith("../") else f"architecture/{name}"
        files[label] = digest.hexdigest()
        result[name] = (
            json.loads(raw)
            if name.endswith(".json")
            else list(csv.DictReader(io.StringIO(raw.decode("utf8"))))
        )
    if manifest.hexdigest() != SEAL:
        raise ValueError("unexpected architecture course inputs")
    return result


def skill(error, baseline):
    x, y = float(error), float(baseline)
    if min(x, y) < 0 or not math.isfinite(x + y):
        raise ValueError("invalid error or baseline")
    return (y - x) / (x + y) if x + y else 0.0


def score(rows, arm, seed):
    values = {t: [] for t in TASKS}
    for r in rows:
        values[r["task"]].append(skill(r[f"{arm}_{seed}"], r["simple"]))
    if {t: len(v) for t, v in values.items()} != TASKS:
        raise ValueError("different evaluation panel")
    return fmean(fmean(v) for v in values.values())


def checked(actual, expected):
    if not math.isclose(actual, expected, rel_tol=0, abs_tol=1e-12):
        raise ValueError("architecture reduction does not match the recorded result")


def collapsed(rows, step, models):
    cases = [row for row in rows if row["task"] == "regression" and int(row["step"]) == step]
    if len(cases) != models or sum(int(r["datasets"]) for r in cases) != 12 * models:
        raise ValueError("incomplete spread check")
    return sum(int(r["below_0_001"]) for r in cases)


def check_phase(rows, decision, arms):
    if Counter(r["task"] for r in rows) != TASKS or set(decision["cells"]) != set(arms):
        raise ValueError("incomplete paired comparison")
    baseline = [score(rows, ARMS[0], s) for s in SEEDS]
    output = {}
    for arm in arms:
        cell = decision["cells"][arm]
        scores = [score(rows, arm, s) for s in SEEDS]
        effect = cell["vs_control"]
        changes = [a - b for a, b in zip(scores, baseline, strict=True)]
        checked(fmean(scores), cell["skill"]["overall"])
        checked(fmean(changes), effect["overall"])
        for a, b in zip(changes, effect["per_seed"], strict=True):
            checked(a, b)
        output[arm] = dict(overall=fmean(scores), effect=effect, gate=cell["decision"])
    return output


def intervention(data):
    trials = {}
    for item in data["small/pilot.json"]["outcomes"]:
        results = []
        for task, m in item["metrics"].items():
            gap, spread = (0.05, 0.10) if task == "regression" else (0.005, 0.02)
            results.append(
                m["baseline"] - m["error"] >= gap
                and m["shuffled"] - m["error"] >= gap
                and m["spread"] >= spread
            )
        if len(results) != 3 or all(results) != item["passed"]:
            raise ValueError("wrong label intervention decision")
        trials[item["method"]] = dict(passed=item["passed"], metrics=item["metrics"])
    if data["small/pilot.json"]["selected"] != "muon" or not trials["muon"]["passed"]:
        raise ValueError("wrong repair")
    return trials


def phase(data, name, steps):
    def read(file):
        return data[f"{name}/{file}"]

    arms = ARMS if name == "small" else ARMS[:3]
    rows = read(f"errors-{steps}.csv")
    decision = read("decision.json")
    results = check_phase(rows, decision, arms)
    counts = Counter()
    for label in ("confirmation.json", "cpu-confirmation.json"):
        for check in read(label):
            if not check["passed"] or check["step"] != steps:
                raise ValueError("missing final health check")
            counts[check["arm"], check["seed"], label] += 1
    if len(counts) != 4 * len(arms) or max(counts.values()) != 1:
        raise ValueError("missing or duplicate checks")
    training = read("training.csv")
    if len(training) != 2 * len(arms):
        raise ValueError("missing training pair")
    for row in training:
        if int(row["steps"]) != steps or int(row["views"]) != 4 * steps:
            raise ValueError("wrong number of updates")
        checked(float(row["mfu"]), 3 * float(row["forward_flops"]) / float(row["train_s"]) / 312e12)
    return dict(
        results=results,
        rows=rows,
        progress=read("progress.json"),
        params=read("survey.json")["parameters"],
        eligible=decision["eligible"],
        collapsed=collapsed(read("spread.csv"), steps, len(arms) * 2),
        hardware=read("hardware.csv"),
        training=training,
        minority=[r for r in read("minority.csv") if int(r["step"]) == steps],
    )


def projection(data):
    supply = data["../graph-supply/long-screen-cpu-supply.csv"]
    stages = data["../graph-supply/screen-inventory.csv"]
    totals = {
        key: sum(int(r[key]) for r in supply)
        for key in ("tables", "equal", "reused", "distinct_graphs", "refused")
    }
    sizes = {r["stage"]: int(r["tables"]) for r in stages}
    measured = totals["tables"]
    if (
        measured != totals["equal"] + totals["reused"] + totals["distinct_graphs"]
        or max(int(r["max_uses"]) for r in supply) > 4
        or 200 * totals["equal"] != 13 * measured
        or set(sizes) != {"A", "B", "C"}
    ):
        raise ValueError("inconsistent table and graph accounting")
    total = sum(sizes.values())
    equal = sizes["A"] * 13 // 200
    reuse = round(sizes["A"] * totals["reused"] / measured)
    return dict(
        observed=totals,
        sizes=sizes,
        total=total,
        equal=equal,
        reuse=reuse,
        fresh=total - equal - reuse,
    )


def costs(data, name):
    rows = data[f"{name}/attempts.csv"]
    posted = data[f"{name}/posted.json"]
    booked = sum(Decimal(r["reserved_usd"]) for r in rows)
    billed = sum(Decimal(v) for v in posted["usd"].values())
    if billed != Decimal(posted["total"]) or not set(posted["usd"]) <= {r["attempt"] for r in rows}:
        raise ValueError("unmatched architecture cost evidence")
    return dict(
        reserved=str(booked),
        posted=str(billed),
        reported=len(posted["usd"]),
        calls=len(rows),
        status=posted["status"],
    )


def monitoring(data):
    scopes = data["../graph-supply/review-fixture.json"]["development"]
    if [r["context_cap"] for r in scopes] != [2048, 4096, 10000, 60000] or sum(
        r["datasets"] * r["splits"] for r in scopes
    ) != 306:
        raise ValueError("incomplete monitoring coverage")
    keys = [(a, s) for a in ARMS[:3] for s in SEEDS]
    checks = []
    for step in (0, 5000, 10000):
        subset = data[f"medium/fast-{step}.json"]
        weights = {
            (r["arm"], int(r["seed"])): r["fingerprint"]
            for r in data["medium/identities.csv"]
            if int(r["step"]) == step
        }
        if [(r["arm"], r["seed"]) for r in subset] != keys:
            raise ValueError("incomplete development trajectory")
        for r in subset:
            result = r["fast"]
            if (
                r["step"] != step
                or weights[r["arm"], r["seed"]] != r["fingerprint"]
                or result["panel"] != scopes[0]["panel"]
                or (result["datasets"], result["splits"], result["queries"]) != (9, 2, 128)
                or result["seconds"] <= 0
            ):
                raise ValueError("unmatched monitored weights or split")
            checked(fmean(result["by_task"][t]["relative_loss"] for t in TASKS), result["loss"])
        checks.append(subset)
    return dict(checks=checks, scopes=scopes)


def load(root, files):
    data = inputs(root, files)
    phases = {k: phase(data, k, n) for k, n in PHASES.items()}
    intervention_rows = [
        r
        for r in data["diagnostic/intervention.csv"]
        if r["task"] == "regression" and r["arm"] in ARMS
    ]
    loss = [
        r for r in data["diagnostic/losses.csv"] if r["arm"] == "tabicl" and r["seed"] == "36701"
    ]
    if len(loss) != 15 or len(intervention_rows) != 8:
        raise ValueError("missing diagnostic intervals")
    return dict(
        phases=phases,
        diagnostic=dict(
            collapsed=collapsed(data["diagnostic/spread.csv"], 7500, 8),
            rmse=intervention_rows,
            losses=loss,
            pilot=intervention(data),
        ),
        overlap=data["medium/overlap.json"],
        distinct=data["medium/distinct.json"],
        unseen=data["medium/unseen-dev.json"],
        thresholds=data["medium/thresholds.csv"],
        reference=data["medium/duration.json"]["reference"],
        projection=projection(data),
        monitoring=monitoring(data),
        costs={"medium": costs(data, "medium")},
    )
