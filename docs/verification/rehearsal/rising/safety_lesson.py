"""Replay the three halted A regression schedules without importing the learner or weights."""

import argparse
import hashlib
import json
import math
import re
from decimal import Decimal
from pathlib import Path

from comparison_lesson import charges

HERE = Path(__file__).resolve().parent
LIMITS = ("loss", "norm")
STOP = "Stop repeated regression loss or gradient spikes"
RESULTS = (
    (
        "2bd7118a75dcbbc6dc82a4c8b3704d56aeacd560ef3d2083f0afa8e6e02a9f27",
        "b1b3403f04e9faf66e1dbab380cd9f5ac529a4eb6564888e7f0bc12ec822ef2e",
    ),
    (
        "aeb0d5dcc568e610f6410d871a0fb8dfea215975a9f2196559fc2e81899f16c2",
        "968eccee86b5445a1023acb786ce8a88817f9b77cb19cff1ecfccbd566586577",
    ),
    (
        "0e9c2bb20b6150265448095d3ec98f030023987e82760bbb50a7a5b214e58181",
        "28f134d43a8b68baab6c34628e9f53cf30447ed166804cbd80c2dc294c7ee7d0",
    ),
)
LEDGERS = (
    "c867c2adae44b35ed2c7eaf70e46df5b40f26c1df73e7226ce76e87b64218fe8",
    "1f65648d8908d37a170e6f7995f0c2ea0c170494332a64964979b4fe9d697365",
    "798c2f937ffa6e7f3efaf3cb5810cf8438624b3f337a3491b30ac59a30c226fe",
)


def allowances(values):
    return [2 * max(values[0], 1e-8), 5 * max(values[1], 1e-8)]


def replay(events, *, buffered=0):
    """Use table weights within an update, then one observation per update in the EMA."""
    means = [0.0, 0.0]
    pending = applied = 0
    total = 0.0
    rows = []
    for event in events:
        if event["section"] != "update" or event["classification"]:
            continue
        count = event["count"]
        pending += count
        total += count * event["loss"]
        if not (count > 0 and pending == event["window"] and 0 <= total < math.inf):
            raise ValueError("invalid accumulation")
        if not event["stepped"]:
            continue
        applied += pending
        i = len(rows) + 1
        values = [total / pending, event["grad_norm"]]
        limits = allowances(means)
        flags = [i > 20 and x > y for x, y in zip(values, limits, strict=True)]
        if (
            event["reg_step"] != i
            or not 0 < event["lr"] < math.inf
            or not 0 <= values[1] < math.inf
            or flags != [event["loss_spike"], event["gradient_spike"]]
            or sum(r["alert"] for r in rows[-4:]) + int(any(flags)) >= 3
        ):
            raise ValueError("inconsistent regression step")
        if not any(flags):
            weight = 1 / i if i <= 20 else 2 / 101
            means = [m + weight * (v - m) for m, v in zip(means, values, strict=True)]
        rows.append(
            dict(
                step=i,
                batch=pending,
                tables=applied,
                lr=event["lr"],
                alert=any(flags),
                loss=values[0],
                norm=values[1],
                loss_limit=limits[0] if i > 20 else None,
                norm_limit=limits[1] if i > 20 else None,
            )
        )
        pending = 0
        total = 0.0
    if not rows or pending != buffered:
        raise ValueError("incomplete regression window")
    return rows


def blocked(rows, reason, pending):
    """Keep the original stop visible even when the last measurements were never saved."""
    step = len(rows) + 1
    if pending < 1 or sum(r["alert"] for r in rows[-4:]) != 2:
        raise ValueError("unconfirmed stop")
    end = dict(
        step=step,
        batch=pending,
        tables=rows[-1]["tables"],
        lr=None,
        alert=True,
        loss=None,
        loss_limit=None,
        norm=None,
        norm_limit=None,
    )
    if reason == STOP:
        return end
    match = re.fullmatch(
        STOP + r" step=(\d+) loss=(\S+) loss_limit=(\S+) norm=(\S+) norm_limit=(\S+)", reason
    )
    if not match or int(match[1]) != step:
        raise ValueError("changed stop")
    tripped = False
    for i, metric in enumerate(LIMITS):
        value, limit = float(match[2 * i + 2]), float(match[2 * i + 3])
        key = metric + "_limit"
        prev = rows[-1][key]
        if not rows[-1]["alert"]:
            prev += (2 / 101) * ((2, 5)[i] * rows[-1][metric] - prev)
        if not 0 <= value < math.inf or not math.isclose(limit, prev, rel_tol=1e-7):
            raise ValueError("unverified stop threshold")
        end.update({metric: value, key: limit})
        tripped |= value > limit
    if not tripped:
        raise ValueError("missing alarm at the blocked step")
    return end


def verify(path, expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"unverified {path.name}")


def stopped(root, ledger, bill, version):
    """Use only the original receipts and the operator's posted item totals."""
    verify(ledger, LEDGERS[version - 1])
    reservations = [json.loads(line) for line in ledger.read_bytes().splitlines()]
    jobs = []
    book = cost = Decimal(0)
    for i, (receipt, expected) in enumerate(zip(reservations, RESULTS[version - 1], strict=True)):
        name = receipt["packet"]["job"]
        folder = root / name
        if receipt != json.loads((folder / "reservation.json").read_bytes()):
            raise ValueError("unmatched booking")
        verify(folder / "result.json", expected)
        result = json.loads((folder / "result.json").read_bytes())
        if result["exit_code"] != i:
            raise ValueError("incorrect pilot order")
        for path, sha in result["files"].items():
            if path.startswith(name + "/"):
                verify(root / path, sha)
        modeled = Decimal(str(result["seconds"])) * Decimal("0.00169196")
        jobs.append(
            dict(
                job=name,
                utc=receipt["utc"],
                worker_seconds=result["seconds"],
                worker_modeled_usd=modeled,
                exit_code=i,
            )
        )
        cost += modeled
        book += Decimal(receipt["usd"])
        if Decimal(receipt["reserved_usd"]) != book:
            raise ValueError("changed reservation")
    events = [json.loads(line) for line in (folder / "events.jsonl").read_bytes().splitlines()]
    last = events[-1]
    saved = max(e["cursor"] for e in events if e["section"] == "saved")
    stop = json.loads((folder / "stopped.json").read_bytes())
    applied = sum(stop["applied"].values())
    buffered = last["cursor"] - applied
    if not 0 <= buffered < stop["pending"]["regression"]:
        raise ValueError("unaccounted pending inputs")
    rows = replay(events, buffered=buffered)
    logged = sum(e["count"] for e in events if e["section"] == "update")
    if (
        last["section"] != "halt"
        or last["reg_step"] != len(rows)
        or last["reg_step"] + last["class_step"] != stop["step"]
        or logged != last["cursor"]
        or last["cursor"] != stop["cursor"]
        or stop["applied"]["regression"] != rows[-1]["tables"]
        or stop["pending"]["classification"]
        or stop["stage"] != "A"
        or applied <= saved
    ):
        raise ValueError("inconsistent stop count")
    rows.append(blocked(rows, last["reason"], stop["pending"]["regression"]))
    data = json.loads(bill.read_bytes())
    amounts = charges(jobs, data)
    if Decimal(data["reserved_usd"]) != book or amounts["extra"]:
        raise ValueError("unrelated bill")
    return dict(
        rows=rows,
        applied=applied,
        buffered=buffered,
        saved=saved,
        steps=stop["step"],
        modeled=float(cost),
        reserved=float(book),
        charges=amounts,
    )


def render(data):
    raw = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return (
        (HERE / "safety.html.in")
        .read_text()
        .replace("__STYLES__", (HERE.parent / "lesson.css").read_text())
        .replace("__SCRIPT__", (HERE / "safety.js").read_text())
        .replace("__DATA__", raw.replace("<", "\\u003c"))
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("first", "second", "third", "ledgers", "bill1", "bill2", "bill3", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    a = parser.parse_args()
    data = [
        stopped(a.first, a.ledgers / "rehearsal-rising-reservations.jsonl", a.bill1, 1),
        stopped(a.second, a.ledgers / "rehearsal-rising-v2-reservations.jsonl", a.bill2, 2),
        stopped(a.third, a.ledgers / "rehearsal-rising-v3-reservations.jsonl", a.bill3, 3),
    ]
    with a.out.open("x", encoding="utf-8") as out:
        out.write(render(data))


if __name__ == "__main__":
    main()
