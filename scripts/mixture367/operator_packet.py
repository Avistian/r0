"""Link measured costs, physical records and evaluation for the offline #367 decision."""

import argparse
import csv
import hashlib
import json
from datetime import datetime
from decimal import Decimal
from pathlib import Path

from decide import DRAWS, SEEDS
from evidence367 import name, parse, require
from pilot_costs import CATEGORIES, reconcile, usd
from substitute import fingerprint


def write(path, doc):
    with path.open("x") as stream:
        print(json.dumps(doc, sort_keys=True, allow_nan=False), file=stream)


def link(root, key, path):
    return {
        key: str(path.relative_to(root)),
        key + "_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def billing(folder, m, cost):
    source = name(input("Non-secret provider usage reference: "))
    stamp = input("Observation time in UTC (ISO, ending Z): ")
    require(stamp.endswith("Z") and datetime.fromisoformat(stamp), "need UTC timestamp")
    protocol = dict(issue=367, arm=m["arm"], probe=m["probe"], seed=m["seed"])
    records = []
    total = Decimal(0)
    attempts = m["attempts"]
    require(attempts and len(attempts) == len(set(attempts)), "invalid attempts")
    for attempt in attempts:
        require(Path(name(attempt)).name == attempt and attempt != "..", "invalid attempt")
        with (folder / "training/attempts" / attempt / "trace.jsonl").open() as stream:
            config = parse(stream.readline())["config"]
        fields = input(f"MEASURED USD for {attempt} in order {' '.join(CATEGORIES)}: ").split()
        charges = dict(zip(CATEGORIES, fields, strict=True))
        total += sum(usd(v) for v in charges.values())
        usage = dict.fromkeys(
            (
                "runtime_seconds",
                "cpu_seconds",
                "gpu_seconds",
                "storage_byte_seconds",
                "estimate_usd",
                "reserved_usd",
                "settled_usd",
            ),
            "UNKNOWN",
        )
        usage.update(source=source, timestamp_utc=stamp, device="A100-80GB")
        final = attempt == attempts[-1]
        row = dict(
            kind="experiment",
            attempt_id=attempt,
            run_id=m["run_id"],
            status="completed" if final else "interrupted",
        )
        evidence = dict(
            **row,
            protocol=protocol,
            config=config,
            seeds=dict(training=m["seed"]),
            usage=dict(**usage, charges_usd=charges),
        )
        if final:
            evidence["checkpoint"] = dict(sha256=m["checkpoints"][-1]["manifest_sha256"])
        record = dict(version=1, protocol_sha256=fingerprint(protocol), evidence=evidence)
        row.update(usage, protocol_sha256=record["protocol_sha256"])
        row.update({k + "_usd": v for k, v in charges.items()})
        records.append((row, record))
    require(total == Decimal(str(cost["observed_usd"])), "charges must sum to receipt")
    ledger = folder / "results/budget-ledger.csv"
    (folder / "results/runs").mkdir(parents=True)
    for i, (row, record) in enumerate(records):
        path = folder / f"results/runs/cost-{i}.json"
        write(path, record)
        row.update(link(folder, "record", path))
    with ledger.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0][0]))
        writer.writeheader()
        writer.writerows(row for row, _ in records)
    return ledger, config


def entry(root, phase, arm, pools):
    probe = phase == "probe"
    folder = root / "probe" if probe else root / phase / arm
    m = parse((folder / "measurement.json").read_bytes())
    cost = parse((folder / "receipt.json").read_bytes())
    require(
        m["run_id"] == cost["run_id"]
        and m["arm"] == cost["arm"] == arm
        and m["probe"] is probe
        and m["seed"] == SEEDS.get(phase, 36701)
        and (not probe or arm == "native"),
        "wrong measurement or receipt",
    )
    ledger, config = billing(folder, m, cost)
    proof = dict(
        kind="experiment",
        **link(root, "budget_ledger", ledger),
        **link(root, "measurement", folder / "measurement.json"),
    )
    reconcile(root, proof, cost, m, config)
    inputs = folder / "inputs"
    (inputs / "pool/ready").mkdir(parents=True)
    (inputs / "audit").mkdir()
    for filename in (
        "pool/published.json",
        "pool/selection.jsonl",
        "pool/ready/schedule.json",
        "audit/result.json",
    ):
        (inputs / filename).write_bytes((pools / arm / filename).read_bytes())
    proof.update(link(root, "published", inputs / "pool/published.json"))
    proof.update(link(root, "audit", inputs / "audit/result.json"))
    write(folder / "proof.json", proof)
    result = link(root, "proof", folder / "proof.json")
    result.update(link(root, "receipt", folder / "receipt.json"))
    if not probe:
        result.update(link(root, "evaluation", folder / "score-2500.json"))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--pools", type=Path, required=True)
    parser.add_argument("--phase", choices=["probe", "S1", "S2"], required=True)
    parser.add_argument("--arm", choices=DRAWS, required=True)
    args = parser.parse_args()
    root, phase, arm = args.root, args.phase, args.arm
    try:
        if phase == "probe":
            packet = dict(draws=DRAWS, probe=entry(root, phase, arm, args.pools))
        else:
            previous = "probe" if phase == "S1" else "S1"
            packet = parse((root / f"{previous}.json").read_bytes())
            arms = list(DRAWS)
            if phase == "S2":
                screen = parse((root / "S1-result.json").read_bytes())
                approval = parse((root / "approval.json").read_bytes())
                require(
                    screen["reason"] == "S2_NEEDS_SECOND_OK"
                    and approval["screen_sha256"] == screen["screen_sha256"],
                    "wrong S2 approval",
                )
                packet["s2_approval"] = approval
                arms = screen["s2_required"]
            require(arm in arms, "unexpected arm")
            write(root / phase / arm / "entry.json", entry(root, phase, arm, args.pools))
            paths = {a: root / phase / a / "entry.json" for a in arms}
            if not all(p.is_file() for p in paths.values()):
                print("Waiting for other arms")
                return
            packet[phase] = {a: parse(p.read_bytes()) for a, p in paths.items()}
        write(root / f"{phase}.json", packet)
    except (OSError, ValueError, TypeError, KeyError, EOFError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
