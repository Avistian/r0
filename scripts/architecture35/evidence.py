"""Anonymous per-dataset reductions and public replay of the locked #35 rule."""

import csv
import json
import math
import re
from collections import Counter
from decimal import Decimal

import numpy as np
from mixture367.mixture_validation import relative_skill

from . import (
    audit,
    budget,
    compute,
    confirm,
    continuation,
    diagnostics,
    frozen,
    monitors,
    rank,
    screen,
    stability,
    train,
)


def keys(profile):
    return tuple((arm, seed) for arm in train.arms(profile) for seed in frozen.SCHEDULES)


KEYS = keys("small")
ATTRIBUTES = ("categorical", "missing", "imbalanced")
DIMS = ("features", "context", "queries")


def write_csv(path, rows):
    with path.open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=tuple(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    path.write_text(json.dumps(data, allow_nan=False, separators=(",", ":"), sort_keys=True) + "\n")


def write_errors(path, reports, *, profile="small"):
    pairs = keys(profile)
    if set(reports) != set(pairs):
        raise ValueError("unpaired error reports")
    rows = []
    for i, original in enumerate(reports[pairs[0]]["rows"]):
        fields = {k: original[k] for k in DIMS}
        flags = {k: int(original.get(k, False)) for k in ATTRIBUTES}
        errors = {f"{a}_{s}": reports[a, s]["rows"][i]["error"] for a, s in pairs}
        rows.append(
            dict(
                number=i + 1,
                task=original["task"],
                **fields,
                **flags,
                simple=original["simple"],
                **errors,
            )
        )
    write_csv(path, rows)


def read_errors(path, *, profile="small"):
    columns = (
        "number",
        "task",
        *DIMS,
        *ATTRIBUTES,
        "simple",
        *(f"{a}_{s}" for a, s in keys(profile)),
    )
    with path.open() as file:
        reader = csv.DictReader(file)
        if tuple(reader.fieldnames or ()) != columns:
            raise ValueError("unmatched architecture columns")
        rows = list(reader)
    if [r["number"] for r in rows] != [str(i + 1) for i in range(48)] or Counter(
        r["task"] for r in rows
    ) != rank.TASKS:
        raise ValueError("wrong development panel order or size")
    for row in rows:
        if None in row or not all(row[k] in ("0", "1") for k in ATTRIBUTES):
            raise ValueError("invalid result or slice")
        for key in ATTRIBUTES:
            row[key] = row[key] == "1"
        for key in DIMS:
            row[key] = int(row[key])
            if row[key] <= 0:
                raise ValueError("invalid episode dimensions")
        row["simple"] = float(row["simple"])
    values = {}
    for arm in train.arms(profile):
        values[arm] = np.asarray(
            [
                [relative_skill(float(r[f"{arm}_{s}"]), r["simple"]) for r in rows]
                for s in frozen.SCHEDULES
            ]
        )
    return rows, values


def flags(mfu, control):
    if not all(0 < x < math.inf for x in (mfu, control)):
        raise ValueError("invalid utilization")
    cutoffs = (("below_control", control), ("below_floor", 0.30), ("below_target", 0.50))
    return [label for label, floor in cutoffs if mfu < floor]


def metrics(arm, reports):
    rows = [r for s in frozen.SCHEDULES for r in reports[arm, s]["rows"]]
    result = {}
    for task in rank.TASKS:
        group = [r for r in rows if r["task"] == task]
        keys = (
            ("nrmse", "coverage90", "width90")
            if task == "regression"
            else ("brier", "accuracy", "log_loss", "ece")
        )
        result[task] = {k: float(np.mean([r[k] for r in group])) for k in keys}
    rare = [r for r in rows if r.get("imbalanced")]
    result["imbalanced_binary"] = dict(
        datasets=len(rare) // len(frozen.SCHEDULES),
        **{k: float(np.mean([r[k] for r in rare])) for k in ("minority_recall", "majority_recall")},
    )
    return result


def hardware(survey):
    entries = survey["capacity"]
    controls = {
        (e["rows"], e["classification"]): e["mfu"]
        for e in entries
        if e["arm"] == rank.CONTROL and e["stage"] == "capacity"
    }
    matrix = []
    for e in entries:
        base = controls.get((e["rows"], e["classification"]))
        checks = flags(e["mfu"], base) if e["stage"] == "capacity" and base else ["unavailable"]
        keys = (
            "training_s",
            "inference_s",
            "peak_gib",
            "reserved_gib",
            "inference_peak_gib",
            "mfu",
            "forward_flops",
        )
        matrix.append(
            dict(
                arm=e["arm"],
                rows=e["rows"],
                task="classification" if e["classification"] else "regression",
                status=e["stage"],
                **{k: e.get(k) for k in keys},
                flags=" ".join(checks),
            )
        )
    return matrix


def check_training(records, steps, *, profile="small"):
    """Use total measured time including cold updates, never a cherry-picked interval."""
    if [(r["arm"], int(r["seed"])) for r in records] != list(keys(profile)):
        raise ValueError("missing or duplicate training row")
    controls = {}
    for r in records:
        seconds = float(r["train_s"])
        worker = float(r["worker_s"])
        devices = r["gpu"].split("|")
        if (
            int(r["steps"]) != steps
            or int(r["views"]) != steps * frozen.BATCH
            or not 0 < seconds <= worker < math.inf
            or not 0 < float(r["peak_gib"]) < math.inf
            or len(devices) != int(r["calls"])
            or not all("A100" in name for name in devices)
            or int(r["forward_flops"]) <= 0
        ):
            raise ValueError("unmatched training exposure or resources")
        mfu = compute.rate(int(r["forward_flops"]), seconds)
        if r["arm"] == rank.CONTROL:
            controls[r["seed"]] = mfu
        if (
            not math.isclose(mfu, float(r["mfu"]))
            or not math.isclose(float(r["tables_s"]), steps * frozen.BATCH / seconds)
            or not math.isclose(float(r["modeled_compute_usd"]), worker * float(budget.COST))
            or r["flags"].split() != flags(mfu, controls[r["seed"]])
        ):
            raise ValueError("inconsistent training rate, flags or cost")


def check_windows(training, windows, steps):
    """Each seed must activate both specialists on the same updates across layouts."""
    period = audit.LOSS_PERIOD
    expected = [(r, end) for r in training for end in range(period, steps + 1, period)]
    exposures = {}
    totals = Counter()
    for (record, end), row in zip(expected, windows, strict=True):
        arm, seed = record["arm"], record["seed"]
        if (row["arm"], row["seed"], int(row["end"])) != (arm, seed, end):
            raise ValueError("unmatched loss window")
        for task, metric in (("classification", "cross_entropy"), ("regression", "pinball")):
            count = int(row[task])
            if (
                not 0 <= count <= period
                or count != exposures.setdefault((seed, end, task), count)
                or (count and not 0 <= float(row[metric]) < math.inf)
                or (not count and row[metric] != "")
            ):
                raise ValueError("different task exposure or invalid loss")
            totals[arm, seed, task] += count
            if end == steps and totals[arm, seed, task] != int(record[task]):
                raise ValueError("inconsistent specialist totals")
        if int(row["classification"]) + int(row["regression"]) < period:
            raise ValueError("missing specialist updates")


def check_snapshots(rows, steps, profile):
    """Require one record per checkpoint even when the opening weights are shared."""
    expected = [(a, s, t) for t in (0, steps // 2, steps) for a, s in keys(profile)]
    fields = ("fingerprint", "queries_sha256", "scores_sha256")
    final = {}
    for row, key in zip(rows, expected, strict=True):
        if (
            (row["arm"], int(row["seed"]), int(row["step"])) != key
            or any(not re.fullmatch("[0-9a-f]{64}", row[k]) for k in fields)
            or not 0 < float(row["prediction_and_score_s"]) < math.inf
        ):
            raise ValueError("unmatched development checkpoint")
        if key[2] == steps:
            final[key[:2]] = row["fingerprint"]
    return final


def verify_method(qualified, pilot):
    extend = qualified.get("extend", False)
    if extend and (qualified["profile"] != "medium" or qualified["data"] != continuation.DATA):
        raise ValueError("unapproved continuation study")
    if qualified["profile"] == "medium":
        if (
            pilot is not None
            or qualified.get("pilot") is not None
            or qualified["method"] != "muon"
            or qualified.get("monitor") != monitors.DATA
            or qualified["steps"] not in ((continuation.STEPS,) if extend else train.LONG_STEPS)
            or screen.medium_horizon(
                qualified["seconds"],
                Decimal(qualified["remaining_usd"]),
                extend=extend,
                probes=qualified.get("probe_seconds"),
            )
            != qualified["steps"]
        ):
            raise ValueError("unmatched medium qualification or budget")
        return
    if pilot is None or qualified["profile"] != "small":
        raise ValueError("missing stability qualification")
    selection = stability.select(pilot["outcomes"])
    if (
        selection is None
        or qualified["method"] != selection
        or pilot["selected"] != selection
        or qualified["pilot"] != pilot["app"]
        or any(qualified[k] != pilot[k] for k in ("tree", "data", "profile"))
        or qualified["steps"] != train.RETRY_STEPS
        or audit.repair_horizon(qualified["seconds"], Decimal(qualified["remaining_usd"]))
        != qualified["steps"]
    ):
        raise ValueError("unmatched stability qualification or budget")


def replay(folder):
    """Check all public training-independent reductions using only the released folder."""
    qualified = audit.read(folder / "survey.json")
    profile = qualified["profile"]
    pilot = folder / "pilot.json"
    verify_method(qualified, audit.read(pilot) if pilot.exists() else None)
    peaks = audit.capacity(qualified["capacity"], qualified["profile"])
    if peaks != qualified["peaks"]:
        raise ValueError("different capacity peaks")
    step = qualified["steps"]
    if step not in train.HORIZONS:
        raise ValueError("no qualified training horizon")
    if profile == "medium":
        interim = audit.read(folder / "interim.json")
        if len(interim) != 2 * len(keys(profile)):
            raise ValueError("missing interim monitor")
        for i, (arm, seed) in enumerate(keys(profile)):
            recipe = train.Recipe.qualified(arm, seed, qualified)
            audit.monitor_history(recipe, interim[2 * i : 2 * i + 2])
            if recipe.extend:
                audit.probe_history(recipe, audit.read(folder / f"probes-{arm}-{seed}.json"))
    with (folder / "training.csv").open() as file:
        training = list(csv.DictReader(file))
        check_training(training, step, profile=profile)
    with (folder / "losses.csv").open() as file:
        check_windows(training, csv.DictReader(file), step)
    with (folder / "hardware.csv").open() as file:
        expected = [
            {k: "" if v is None else str(v) for k, v in row.items()} for row in hardware(qualified)
        ]
        if list(csv.DictReader(file)) != expected:
            raise ValueError("unmatched hardware survey table")
    scores, previous = {}, []
    for i in (0, step // 2, step):
        rows, values = read_errors(folder / f"errors-{i}.csv", profile=profile)
        if scores and any(
            rows[j][k] != previous[j][k]
            for j in range(len(rows))
            for k in ("task", *DIMS, *ATTRIBUTES, "simple")
        ):
            raise ValueError("changing episodes or context-only baseline")
        previous = rows
        tasks = [r["task"] for r in rows]
        scores[str(i)] = {
            a: rank.estimate(tasks, values[a], profile=profile)["overall"]
            for a in train.arms(profile)
        }
    checks = audit.read(folder / "confirmation.json")
    local = audit.read(folder / "cpu-confirmation.json")
    with (folder / "identities.csv").open() as file:
        snapshots = list(csv.DictReader(file))
        identities = check_snapshots(snapshots, step, profile)
    if qualified.get("extend"):
        from . import boundaries, continuity, draw, watch

        if (
            boundaries.validate(audit.read(folder / "boundaries.json"))
            != qualified["boundaries_sha256"]
        ):
            raise ValueError("different long-context measurements")
        draw.replay(folder)
        continuity.verify(folder)
        watch.preflight(endpoint=folder)
        opening = {
            (r["arm"], int(r["seed"])): r["fingerprint"] for r in snapshots if r["step"] == "0"
        }
        if opening != {k: v[1] for k, v in continuation.PARENTS.items()}:
            raise ValueError("wrong continuation opening fingerprints")
    for gpu, cpu in zip(checks, local, strict=True):
        confirm.check(
            gpu, cpu, identities[gpu["arm"], gpu["seed"]], qualified["data"], profile=profile
        )
    decision = rank.summarize(
        rows,
        values,
        peaks,
        method=qualified["method"],
        profile=profile,
        steps=step,
        checks=checks,
        extend=qualified.get("extend", False),
    )
    diagnostics.check_traces(rows, values, decision["order"], audit.read(folder / "traces.json"))
    if scores != audit.read(folder / "progress.json") or decision != audit.read(
        folder / "decision.json"
    ):
        raise ValueError("published scores disagree with paired errors")
    return scores, decision
