"""Preserve open-catalog leaders as separate exploratory arms with all original gates."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

from confirm import digest
from effective import write_csv
from matched_widths import TRIALS, frontier, read
from paired_report import csv_rows
from robust_report import save

ROOT = Path(__file__).resolve().parents[2] / "docs/verification/issue366/search/strata/confirmation"
ARCHIVE = "5793677bd93fd620bbd71eb1d40dd5094f4258909380d13802708afea3e0f2ec"


def leaders(rows, fields):
    if any(r["panels"] != 32 for r in rows):
        raise ValueError("incomplete matched comparison")
    return frontier(rows, fields) | frontier([r for r in rows if r["attempts"] == 1200], fields)


def freeze(o, out):
    archive = o / "all-widths-48.zip"
    if digest(archive) != ARCHIVE:
        raise ValueError("changed historical comparison")
    with zipfile.ZipFile(archive) as bank:
        hashes = json.loads(bank.read("SHA256.json"))
    for name in ("decisions.csv", "matched.csv", "frontier.json"):
        if hashes["comparison/" + name] != digest(ROOT / name):
            raise ValueError("changed matched scores")
    rules = read(ROOT / "frontier.json")
    fields = rules["fields"]
    scores = []
    for row in csv_rows(ROOT / "matched.csv"):
        if row["name"] != "native":
            scores.append(
                dict(
                    name=row["name"],
                    panels=int(row["panels"]),
                    attempts=int(row["attempts"]),
                    **{k: float(row[k]) for k in fields},
                )
            )
    keep = leaders(scores, fields)
    if keep != set(rules["profiles"] + rules["within_1200"]):
        raise ValueError("changed challenger set")
    outcomes = {r["name"]: r for r in csv_rows(ROOT / "decisions.csv")}
    out.mkdir()
    arms = {}
    records = []
    for name in sorted(keep):
        tag = TRIALS[name][0]
        decision = outcomes[name]
        if digest(o / decision["source"]) != decision["sha256"]:
            raise ValueError("changed decision")
        folder = out / name
        folder.mkdir()
        policy = None
        seen = set()
        for j in range(32, 48):
            source = o / f"{tag}{j}"
            for filename in ("choices.json", "primary-delivery.csv"):
                if digest(source / filename) != hashes[f"{tag}{j}/{filename}"]:
                    raise ValueError("changed policy or proposal ledger")
            current = read(source / "choices.json")["policies"]["primary"]
            if policy is not None and current != policy:
                raise ValueError("changed policy across inventories")
            policy = current
            rows = csv_rows(source / "primary-delivery.csv")
            items = [r for r in rows if r["delivered"] == "1"]
            ids = {r["identity"] for r in items}
            if (
                len(rows) != next(r["attempts"] for r in scores if r["name"] == name)
                or len(items) != 1008
                or len(ids) != 1008
                or seen.intersection(ids)
                or any(r["accepted"] != "1" for r in items)
            ):
                raise ValueError("changed delivery")
            seen.update(ids)
            write_csv(folder / f"{j}.csv", rows)
            records.append(
                dict(
                    name=name,
                    block=j,
                    attempts=len(rows),
                    delivered=len(ids),
                    ledger=digest(folder / f"{j}.csv"),
                    ordered_ids=hashlib.sha256(
                        json.dumps([r["identity"] for r in items]).encode()
                    ).hexdigest(),
                )
            )
        arms[name] = dict(
            tag=tag,
            policy=policy,
            decision=decision,
            identities=len(seen),
            status="EXPLORATORY_ONLY",
        )
    write_csv(out / "ledgers.csv", records)
    write_csv(out / "scores.csv", [r for r in scores if r["name"] in keep])
    save(
        out / "arms.json",
        dict(
            archive=ARCHIVE,
            arms=arms,
            ledgers=digest(out / "ledgers.csv"),
            scores=digest(out / "scores.csv"),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    freeze(args.root, args.out)
