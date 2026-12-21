"""Recalculate the architecture lab from checked aggregate evidence."""

import csv
import hashlib
import io
import json
import math
from collections import Counter
from decimal import Decimal
from statistics import fmean, median

TASKS = {"binary": 29, "multiclass": 7, "regression": 12}
ARMS = ("tabicl", "axial", "latent-row", "induced-icl")
SEEDS = (36701, 36702)
PHASES = {"small": 5000, "medium": 10000, "extended": 5000}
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
    "extended/identities.csv",
    "extended/fast-15000.json",
    "extended/review-timing.json",
    *(f"extended/intervals-{s}.csv" for s in SEEDS),
    "extended/draw.json",
    "extended/history.json",
    "extended/draw-receipts.json",
    "extended/boundaries.json",
    "extended/changes.json",
    "extended/attempts.csv",
    "extended/thresholds.csv",
    "extended/posted.json",
    "extended/errors-0.csv",
    "extended/errors-2500.csv",
    *(f"extended/probes-{a}-{s}.json" for a in ARMS[:3] for s in SEEDS),
    "../graph-supply/review-lengths.json",
    "../graph-supply/screen-inventory.csv",
    "../graph-supply/long-screen-cpu-supply.csv",
]
for phase, horizon in PHASES.items():
    FILES.extend(f"{phase}/{name}" for name in (*COMMON, f"errors-{horizon}.csv"))
SEAL = "10aeed9be80c12ea99d119a53e4a81d42ac9d0b97a070ac0d021e1ac00f6b53c"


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
        output[arm] = dict(
            overall=fmean(scores),
            effect=effect,
            gate=cell["decision"],
            byTask=cell["skill"]["by_task"],
        )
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
    booked_names = {r["attempt"] for r in rows}
    line_items = set(posted["usd"])
    if billed != Decimal(posted["total"]) or not line_items <= booked_names | {"cache"}:
        raise ValueError("unmatched architecture cost evidence")
    return dict(
        reserved=str(booked),
        posted=str(billed),
        reported=len(line_items & booked_names),
        cache="cache" in line_items,
        no_result=sum(r["status"] == "NO_RESULT" for r in rows),
        calls=len(rows),
        status=posted["status"],
    )


def monitoring(data):
    scopes = data["../graph-supply/review-lengths.json"]["development"]
    if [r["context_cap"] for r in scopes] != [2048, 4096, 10000, 60000] or sum(
        r["datasets"] * r["splits"] for r in scopes
    ) != 306:
        raise ValueError("incomplete monitoring coverage")
    keys = [(a, s) for a in ARMS[:3] for s in SEEDS]
    checks = []
    for step in (0, 5000, 10000, 15000):
        folder, local = ("extended", 5000) if step == 15000 else ("medium", step)
        subset = data[f"{folder}/fast-{step}.json"]
        weights = {
            (r["arm"], int(r["seed"])): r["fingerprint"]
            for r in data[f"{folder}/identities.csv"]
            if int(r["step"]) == local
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
    timings = []
    first = checks[-1][0]
    for row, scope in zip(data["extended/review-timing.json"], scopes[1:], strict=True):
        scores = row["scores"]
        if (
            any(row[k] != first[k] for k in ("arm", "seed", "fingerprint", "step"))
            or any(
                scores[k] != scope[k]
                for k in ("scope", "context_cap", "panel", "datasets", "splits", "full_length")
            )
            or not 0 < scores["seconds"] <= row["elapsed"] < math.inf
            or not 1 <= row["threads"] <= 64
        ):
            raise ValueError("unmatched full review timing")
        timings.append(dict(elapsed=row["elapsed"], threads=row["threads"]))
    return dict(checks=checks, scopes=scopes, timings=timings)


def draw_counts(data):
    summary = data["extended/draw.json"]
    archive = data["extended/history.json"]["archives"]
    profile = summary["replacements"]
    original = summary["original_profile"]
    examples = summary["content"]["new"]
    counts = []
    for field, label in (
        ("typed", "Includes a categorical feature"),
        ("missing", "Missing values in support"),
        ("wide", "More than 64 features"),
        ("imbalanced", "Imbalanced binary"),
    ):
        counts.append([label, original["counts"][field], profile["counts"][field]])
    for kind in TASKS:
        values = [p["tasks"][kind]["wide"] for p in (original, profile)]
        counts.append(["More than 64 features · " + kind, *values])
    for kind in TASKS:
        values = [p["tasks"][kind]["useful"] for p in (original, profile)]
        counts.append(["Both probes useful · " + kind, *values])
    attempts = Counter()
    for part in data["extended/draw-receipts.json"]:
        attempts.update(part["counts"])
    if (
        dict(attempts) != summary["attempts"]
        or sum(r[-2] for r in summary["cells"]) != 10000
        or sum(r[-1] for r in summary["cells"]) != summary["selected"]
        or len(summary["cells"]) != 51
        or any(r[-1] != r[-2] for r in summary["cells"])
        or archive["same_source"] != 6654
        or archive["same_source"] - archive["same_payload"] != 695
        or profile["violations"]
        or examples["unique"] != [20000] * 3
        or summary["content"]["parent"]["unique"] != [40000] * 3
        or summary["content"]["fixed_probe"]["unique"] != 256
    ):
        raise ValueError("unmatched classroom draw")
    return dict(
        counts=counts,
        attempts=attempts.total(),
        accepted=attempts["accepted"],
        queries=examples["queries"],
        matches=examples["matches"],
        views=examples["views"],
        sources=summary["selected"],
    )


def probe_series(data, record):
    arm, seed = record["arm"], record["seed"]
    rows = data[f"extended/probes-{arm}-{seed}.json"]
    if [r["step"] for r in rows] != list(range(0, 5001, 1000)):
        raise ValueError("missing scheduled synthetic check")
    for row in rows:
        buckets = row["buckets"]
        if (
            row["arm"] != arm
            or row["seed"] != seed
            or row["panel"] != data["extended/draw.json"]["content"]["fixed_probe"]["panel"]
            or [(r["rows"], r["task"]) for r in buckets]
            != [(n, k) for n in (1024, 4096, 10240, 60000) for k in TASKS]
            or sum(r["count"] for r in buckets) != 256
        ):
            raise ValueError("unmatched synthetic panel")
        for task in TASKS:
            checked(row["scores"][task], fmean(r["skill"] for r in buckets if r["task"] == task))
        if set(row["alerts"]) != {
            task for task in TASKS if row["scores"][task] < rows[0]["scores"][task] - 0.02
        }:
            raise ValueError("different synthetic alarms")
    checked(sum(r["seconds"] for r in rows), record["synthetic_s"])
    return dict(arm=arm, seed=seed, summary=record, events=rows)


def worker_times(data, training):
    src = []
    for seed in SEEDS:
        intervals = data[f"extended/intervals-{seed}.csv"]
        if any(int(r["seed"]) != seed for r in intervals):
            raise ValueError("unmatched timing seed")
        src.extend(intervals)
    result = []
    for run in training:
        pair = run["arm"], run["seed"]
        rows = [r for r in src if (r["arm"], r["seed"]) == pair]
        cursor = 0
        for r in rows:
            cursor += int(r["updates"])
            if cursor != int(r["step"]) or not float(r["seconds"]) > 0:
                raise ValueError("inconsistent worker interval")
        windows = [
            float(r["seconds"]) / 100
            for r in rows
            if int(r["step"]) > 100 and int(r["updates"]) == 100
        ]
        if len(windows) != 49 or cursor != int(run["steps"]):
            raise ValueError("incomplete worker times")
        elapsed = float(run["worker_s"])
        checked(sum(float(r["seconds"]) for r in rows), float(run["train_s"]))
        result.append(
            dict(
                arm=pair[0],
                seed=int(pair[1]),
                median_ms=1000 * median(windows),
                total_rate=int(run["views"]) / elapsed,
                mfu=float(run["mfu"]),
            )
        )
    if len(src) != 6 * 54:
        raise ValueError("additional or missing worker records")
    return result


def continuation(data, phases):
    if data["medium/errors-10000.csv"] != data["extended/errors-0.csv"]:
        raise ValueError("different opening predictions")
    prior = phases["medium"]
    end = phases["extended"]
    changes = data["extended/changes.json"]
    for arm, final in end["results"].items():
        old = prior["results"][arm]
        delta = changes["contrast"][arm]
        for step in (0, 2500, 5000):
            rows = data[f"extended/errors-{step}.csv"]
            checked(fmean(score(rows, arm, s) for s in SEEDS), end["progress"][str(step)][arm])
        checked(final["overall"] - old["overall"], delta["gain"]["overall"])
        for task in ("overall", *TASKS):
            a, b, target = [
                effect[task] if task == "overall" else effect["by_task"][task]
                for effect in (final["effect"], old["effect"], delta["change_in_lead"])
            ]
            checked(a - b, target)
    scopes = data["extended/boundaries.json"]
    if [(r["rows"], r["arm"], r["classification"]) for r in scopes] != [
        (n, a, t) for n in (25000, 60000) for a in ARMS[:3] for t in (True, False)
    ] or any(r["status"] not in {"MEASURED", "NOT_RUN", "OOM"} for r in scopes):
        raise ValueError("incomplete long-context checks")
    probes = []
    for run, r in zip(end["training"], changes["monitoring"], strict=True):
        if (run["arm"], int(run["seed"])) != (r["arm"], r["seed"]):
            raise ValueError("unmatched probe history")
        checked(r["fraction_of_worker"], r["synthetic_s"] / float(run["worker_s"]))
        probes.append(probe_series(data, r))
    return dict(
        probes=probes,
        draw=draw_counts(data),
        contrast=changes["contrast"],
        boundaries=scopes,
        clocks=worker_times(data, end["training"]),
    )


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
        after_cutoffs=data["extended/thresholds.csv"],
        reference=data["medium/duration.json"]["reference"],
        projection=projection(data),
        monitoring=monitoring(data),
        costs={name: costs(data, name) for name in ("medium", "extended")},
        next=continuation(data, phases),
    )
