"""Separate gross authorizations, elapsed worker estimates and posted screen charges."""

import argparse
import json
import re
from collections import defaultdict
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

from . import audit, budget, evidence, initial, launch


def app_id(root, folder):
    name = folder / "app.json"
    if name.is_file():
        return audit.read(name)["id"]
    # A client can lose connectivity before entering the app.run context.
    log = root / f"{folder.name}.log"
    if log.is_file():
        found = set(re.findall(r"/r0-367/(ap-[A-Za-z0-9]+)", log.read_text()))
        if len(found) == 1:
            return found.pop()
    return None


def entries(root, ledger, *, extend=False):
    """Audit the shared ledger in full and associate files only for the selected phase."""
    by_time = {}
    for path in (root / "cloud").glob("*/reservation.json"):
        reservation = audit.read(path)
        key = reservation["utc"]
        if key in by_time or reservation not in ledger:
            raise ValueError("unmatched ledger and local reservation")
        by_time[key] = path.parent
    if not by_time or sum(r["packet"].get("extend", False) == extend for r in ledger) != len(
        by_time
    ):
        raise ValueError("missing local reservation for ledger")
    rows = []
    for i, record in enumerate(ledger):
        packet = record["packet"]
        expected = budget.next_record(ledger[:i], record["phase"], packet)
        if record != dict(expected, utc=record["utc"]):
            raise ValueError("different ledger reservation")
        if packet.get("extend", False) != extend:
            continue
        folder = by_time[record["utc"]]
        identity = app_id(root, folder)
        cpu = packet.get("purpose") == "reconstruct-start"
        if cpu and packet["request"] != initial.resources():
            raise ValueError("unexpected initialization request")
        result = {}
        if (folder / "result.json").is_file():
            result = audit.read(folder / "result.json")
            if (
                result["app"] != identity
                or result["call"] != audit.read(folder / "call.json")["id"]
            ):
                raise ValueError("different billing identity")
        files = result.get("files", {})
        status = "NO_RESULT" if not result else ("FAILED" if result["exit_code"] else "RETURNED")
        rate = budget.COST if not cpu else Decimal("0.0000131") * 2 + Decimal("0.00000222") * 8
        estimated = None if not result else Decimal(str(result["seconds"])) * rate
        rows.append(
            dict(
                attempt=folder.name,
                phase="initial_cpu" if cpu else record["phase"],
                app=identity,
                call=result.get("call"),
                status=status,
                utc=record["utc"],
                revision=packet["revision"],
                tree=packet["tree"],
                source=packet["source"],
                start=packet.get("start"),
                end=result.get("step"),
                events_sha256=files.get("events.jsonl"),
                state_sha256=files.get("state.pt"),
                midpoint_sha256=files.get("midpoint.pt"),
                worker_seconds=result.get("seconds"),
                modeled_usd=None
                if estimated is None
                else str(estimated.quantize(Decimal("0.000001"))),
                reserved_usd=record["usd"],
                screen_usd=record["screen_usd"],
                gross_usd=record["gross_usd"],
            )
        )
    return rows


def posted(rows, staged):
    """Retain matching app and staging volume rows only. Exclude the incomplete hour."""
    from mixture367.modal_reference import personal_account

    personal_account("pszar92")
    import modal

    ids = {r["app"]: r["attempt"] for r in rows if r["app"]}
    if staged:
        volume = audit.read(staged)
        ids[volume["volume"]] = "cache"
    start = datetime.fromisoformat(rows[0]["utc"]).replace(minute=0, second=0, microsecond=0)
    end = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
    if start >= end:
        raise ValueError("no completed reporting intervals")
    environment = modal.Environment.from_name(launch.ENVIRONMENT)
    charges = defaultdict(Decimal)
    for item in environment.billing.report(start=start, end=end, resolution="h"):
        if item.object_id in ids:
            charges[ids[item.object_id]] += item.cost
    return dict(
        start=start.isoformat(),
        end_exclusive=end.isoformat(),
        status="NOT_SETTLED",
        usd={name: str(value) for name, value in charges.items()},
        total=str(sum(charges.values())),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--ledgers", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--staged", type=Path)
    parser.add_argument("--profile", choices=("small", "medium"), default="small")
    parser.add_argument("--extend", action="store_true")
    parser.add_argument(
        "--posted", action="store_true", help="read only the authorized account usage"
    )
    args = parser.parse_args()
    path = args.ledgers / budget.ledger(args.profile)
    ledger = [json.loads(row) for row in path.read_text().splitlines()]
    rows = entries(args.root, ledger, extend=args.extend)
    args.out.mkdir(exist_ok=False, parents=True)
    evidence.write_csv(args.out / "attempts.csv", rows)
    print(f"reserved={rows[-1]['screen_usd']} gross={rows[-1]['gross_usd']} attempts={len(rows)}")
    if args.posted:
        received = posted(rows, args.staged)
        evidence.write_json(args.out / "posted.json", received)
        print(json.dumps(received))


if __name__ == "__main__":
    main()
