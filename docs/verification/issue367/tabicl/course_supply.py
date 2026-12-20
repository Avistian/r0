"""Recompute the course's throughput examples from the retained step records."""

import csv
import hashlib
import io
import math

SEALS = {
    "gate-live.csv": "f5e6f0ae3f7f528037996e0e911431c48487a668b59f4f67ae1ca548d75036f9",
    "gate-steps.csv": "831a56fda68067e48559f7ef2af9f72487043f47b1d5bb533287a805026253f3",
    "gate-synthetic.csv": "03e8871216e7682e90be6eb799a90ffe5df242b59d5344351674a9db51bf53b5",
    "gate-summary.csv": "97f680c7c4b2a9c0bb794811b69c60a16c12394ff256cb093d64bc6ea395783b",
    "mechanisms.csv": "e8ce971a3dff831fc0328ec82a8e9554efc737ff6fd8675f567af6969d7da08c",
    "linked-summary.csv": "2d01eb09fb5e4e9c9c63d5d5fab0abecfe4624d205c16b2ca2d2321a49ab6fd4",
    "local-parity.csv": "5a61d197643395a0188b1eef5894b4dab904c9b27f5624bd0788425fb9a1f84f",
    "campaign-parity.csv": "adf1ba38f9fc2070d35b133dde9eaf03661a06182495b392f785dc5f26b4335a",
}


def records(directory, name):
    payload = (directory / name).read_bytes()
    if hashlib.sha256(payload).hexdigest() != SEALS[name]:
        raise ValueError(f"unmatched measurement file {name}")
    return list(csv.DictReader(io.StringIO(payload.decode("utf-8"))))


def check(value, expected):
    if not math.isclose(value, float(expected), rel_tol=1e-7, abs_tol=1e-9):
        raise ValueError("the aggregate disagrees with the timed intervals")


def timed(rows, summary, count):
    seconds = sum(float(r["seconds"]) for r in rows)
    tables = sum(int(r[count]) for r in rows)
    mfu = sum(float(r["seconds"]) * float(r["mfu_pct"]) for r in rows) / seconds
    check(seconds, summary["seconds"])
    check(tables, summary["tables"])
    check(mfu, summary["mfu_pct"])
    return dict(seconds=seconds, tables=tables, mfu=mfu)


def live_gate(rows, summary):
    result = timed(rows, summary, "tables")
    wait = sum(float(r["input_s"]) + float(r["transfer_s"]) for r in rows)
    check(wait, summary["wait_s"])
    check(100 * wait / result["seconds"], summary["wait_pct"])
    check(float(summary["flops"]) / 312e12 / result["seconds"] * 100, result["mfu"])
    stages = [
        dict(
            stage=r["stage"],
            rows=int(r["rows"]),
            tables=int(r["tables"]),
            seconds=float(r["seconds"]),
            peak=float(r["peak_gib"]),
            wait=float(r["wait_pct"]),
            mfu=float(r["mfu_pct"]),
        )
        for r in rows
    ]
    return dict(result, wait=100 * wait / result["seconds"], waitSeconds=wait, stages=stages)


def last_steps(steps):
    last = {}
    for step in steps:
        key = (int(step["rows"]), int(step["width"]))
        last[key] = dict(
            rows=key[0],
            width=key[1],
            batch=int(step["batch"]),
            peak=float(step["peak_gib"]),
            mfu=float(step["mfu_pct"]),
            tiled=step["recompute"] == "True",
            first=step["checkpoint_first"] == "True",
        )
    return list(last.values())


def sample(row):
    return dict(
        kind=row["kind"],
        name=row["mechanism"],
        rows=int(row["rows"]),
        median=float(row["median_wall_s"]),
        peak=int(row["peak_kib"]) / 1024,
        trials=int(row["attempts"]),
        refused=int(row["refused"]),
        fit=int(row["fit_rows"] or 0),
    )


def load(directory, files):
    rows = {name: records(directory, name) for name in SEALS}
    (summary,) = rows["gate-summary.csv"]
    (resident,) = rows["gate-synthetic.csv"]
    (linked,) = rows["linked-summary.csv"]
    steps = rows["gate-steps.csv"]
    pairs = rows["local-parity.csv"] + rows["campaign-parity.csv"]
    parity = {
        key: sum(int(r[key]) for r in pairs)
        for key in (
            "attempts",
            "comparable",
            "both_refused",
            "identical",
            "flips",
            "failed",
            "incomplete",
        )
    }
    parity["max_ks"] = max(float(r["max_ks"]) for r in pairs)
    parity["max_gap"] = max(float(r["max_class_gap"]) for r in pairs)
    graphs, siblings, equal = (int(linked[k]) for k in ("distinct_graphs", "reused", "equal"))
    tables = int(linked["tables"])
    check(graphs + siblings + equal, tables)
    check(tables / float(linked["seconds"]), linked["tables_s"])
    check(len(steps), resident["steps"])
    result = dict(
        parity=parity,
        mechanisms=[sample(r) for r in rows["mechanisms.csv"]],
        sizes=last_steps(steps),
        live=live_gate(rows["gate-live.csv"], summary),
        resident=timed(steps, resident, "batch"),
        linked=dict(
            graphs=graphs,
            siblings=siblings,
            equal=equal,
            tables=tables,
            seconds=float(linked["seconds"]),
            prefill=float(linked["cold_s"]),
            rate=float(linked["tables_s"]),
            mfu=float(linked["mfu_pct"]),
        ),
    )
    files.update({f"graph-supply/{name}": seal for name, seal in SEALS.items()})
    return result
